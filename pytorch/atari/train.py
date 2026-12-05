# PyTorch counterpart of ../../tensorflow_original/a3c.py. Builds one global model + one shared
# optimizer, spawns PARALLEL_SIZE worker *processes* (see worker.py) that
# all read/write those shared objects concurrently, and checkpoints the
# result. Run this file directly to train.
#
# Unlike a3c.py, the process-spawning code below has to live inside
# main() behind the `if __name__ == "__main__":` guard. On Windows there's
# no fork(): torch.multiprocessing uses the "spawn" start method, which
# re-imports this file fresh in every child process. Without the guard,
# each child would re-execute the top-level spawn code itself and spawn
# its own children recursively.
import glob
import math
import os
import re
import signal
import time
import traceback

import torch
import torch.multiprocessing as mp

from model import GameACFFNetwork, GameACLSTMNetwork
from record_clip import record_clip
from shared_optim import SharedRMSprop
from worker import worker

from constants import (ACTION_SIZE, PARALLEL_SIZE, INITIAL_ALPHA_LOW,
                        INITIAL_ALPHA_HIGH, INITIAL_ALPHA_LOG_RATE,
                        MAX_TIME_STEP, CHECKPOINT_DIR, CLIP_DIR, RMSP_EPSILON,
                        RMSP_ALPHA, GRAD_NORM_CLIP, USE_LSTM,
                        SAVE_INTERVAL_SEC)


def log_uniform(lo, hi, rate):
  # samples a value log-uniformly between lo and hi; rate=0 -> lo, rate=1 -> hi.
  # Used once below to pick a random learning rate per run, per the A3C paper.
  log_lo = math.log(lo)
  log_hi = math.log(hi)
  v = log_lo * (1 - rate) + log_hi * rate
  return math.exp(v)


def _checkpoint_path(global_t):
  return os.path.join(CHECKPOINT_DIR, "checkpoint-{}.pt".format(global_t))


def _find_latest_checkpoint():
  # plain torch.save files instead of TF's Saver + checkpoint-index file;
  # "latest" is just whichever checkpoint-<global_t>.pt has the highest
  # global_t embedded in its filename
  if not os.path.isdir(CHECKPOINT_DIR):
    return None
  candidates = glob.glob(os.path.join(CHECKPOINT_DIR, "checkpoint-*.pt"))
  if not candidates:
    return None
  def step_of(path):
    m = re.search(r"checkpoint-(\d+)\.pt$", path)
    return int(m.group(1)) if m else -1
  return max(candidates, key=step_of)


def _clip_path(global_t, elapsed_sec):
  h, rem = divmod(int(elapsed_sec), 3600)
  m = rem // 60
  return os.path.join(CLIP_DIR, "clip_{:02d}h{:02d}m_step{}.mp4".format(h, m, global_t))


def _save_checkpoint_and_clip(global_model, optimizer, global_t, wall_t, use_lstm):
  if not os.path.exists(CHECKPOINT_DIR):
    os.makedirs(CHECKPOINT_DIR)
  torch.save({
    "model": global_model.state_dict(),
    "optimizer": optimizer.state_dict(),
    "global_t": global_t,
    "wall_t": wall_t,
  }, _checkpoint_path(global_t))
  print("checkpoint saved at global_t={}".format(global_t))

  # a broken clip recorder must never take the checkpoint save -- or the
  # caller's poll loop -- down with it; the checkpoint above is what
  # actually protects training progress, the clip is a bonus
  try:
    clip_model = (GameACLSTMNetwork if use_lstm else GameACFFNetwork)(ACTION_SIZE)
    clip_model.load_state_dict(global_model.state_dict())
    clip_model.eval()
    clip_path = _clip_path(global_t, wall_t)
    record_clip(clip_model, clip_path, use_lstm)
    print("clip saved to {}".format(clip_path))
  except Exception:
    print("clip recording failed at global_t={}, continuing without it".format(global_t))
    traceback.print_exc()


def _maybe_record_baseline(checkpoint_path, global_model, optimizer, use_lstm):
  # only the untouched random init, right after a fresh start, counts as
  # the "before training" baseline -- never re-recorded on resume
  if checkpoint_path:
    return
  _save_checkpoint_and_clip(global_model, optimizer, 0, 0.0, use_lstm)


def main():
  initial_learning_rate = log_uniform(INITIAL_ALPHA_LOW, INITIAL_ALPHA_HIGH,
                                      INITIAL_ALPHA_LOG_RATE)

  if USE_LSTM:
    global_model = GameACLSTMNetwork(ACTION_SIZE)
  else:
    global_model = GameACFFNetwork(ACTION_SIZE)
  global_model.share_memory() # backs every parameter's storage with shared memory

  optimizer = SharedRMSprop(global_model.parameters(),
                            lr=initial_learning_rate,
                            decay=RMSP_ALPHA,
                            momentum=0.0,
                            epsilon=RMSP_EPSILON,
                            clip_norm=GRAD_NORM_CLIP)

  checkpoint_path = _find_latest_checkpoint()
  if checkpoint_path:
    ckpt = torch.load(checkpoint_path, map_location="cpu")
    global_model.load_state_dict(ckpt["model"])
    optimizer.load_state_dict(ckpt["optimizer"])
    optimizer.share_memory() # re-share the tensors just loaded from disk
    global_t = ckpt["global_t"]
    wall_t = ckpt["wall_t"]
    print("checkpoint loaded:", checkpoint_path)
    print(">>> global step set:", global_t)
  else:
    print("Could not find old checkpoint")
    global_t = 0
    wall_t = 0.0

  _maybe_record_baseline(checkpoint_path, global_model, optimizer, USE_LSTM)

  # shared across worker processes: a step counter (protected by a lock,
  # since real OS processes -- unlike the TF version's Python threads --
  # have no GIL to make a lock-free += even approximately safe), and a
  # stop flag Ctrl+C can set to request a graceful shutdown
  counter = mp.Value('l', global_t)
  counter_lock = mp.Lock()
  stop_flag = mp.Value('b', False)

  start_time = time.time() - wall_t

  processes = []
  for rank in range(PARALLEL_SIZE):
    p = mp.Process(target=worker, args=(rank, global_model, optimizer,
                                        counter, counter_lock, stop_flag,
                                        initial_learning_rate, MAX_TIME_STEP,
                                        start_time))
    p.start()
    processes.append(p)

  def signal_handler(signum, frame):
    # Ctrl+C requests a graceful stop instead of killing processes outright,
    # so the checkpoint-save code below still gets to run
    print('You pressed Ctrl+C!')
    stop_flag.value = True

  signal.signal(signal.SIGINT, signal_handler)

  print('Press Ctrl+C to stop')
  # poll instead of a blocking join() so a checkpoint can be written
  # periodically *while the workers keep running*, not only after they
  # all exit -- otherwise a process getting killed outright (no chance
  # for the SIGINT handler above to fire) loses all training progress
  last_save = time.time()
  while any(p.is_alive() for p in processes):
    time.sleep(5)
    if time.time() - last_save >= SAVE_INTERVAL_SEC:
      _save_checkpoint_and_clip(global_model, optimizer, counter.value,
                                time.time() - start_time, USE_LSTM)
      last_save = time.time()

  print('Now saving data. Please wait')
  _save_checkpoint_and_clip(global_model, optimizer, counter.value,
                            time.time() - start_time, USE_LSTM)


if __name__ == "__main__":
  main()
