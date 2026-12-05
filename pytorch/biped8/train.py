# Continuous-control counterpart of ../atari/train.py. Same global model +
# shared optimizer + PARALLEL_SIZE worker-process setup; see ../atari/train.py
# for why the spawn code below has to live behind the __main__ guard on
# Windows. Run this file directly to train.
import glob
import math
import os
import re
import signal
import time

import torch
import torch.multiprocessing as mp

from model import GaussianACNetwork
from shared_optim import SharedRMSprop
from worker import worker

from constants import (OBS_SIZE, ACTION_SIZE, HIDDEN_SIZE, PARALLEL_SIZE,
                        INITIAL_ALPHA_LOW, INITIAL_ALPHA_HIGH,
                        INITIAL_ALPHA_LOG_RATE, MAX_TIME_STEP, CHECKPOINT_DIR,
                        RMSP_EPSILON, RMSP_ALPHA, GRAD_NORM_CLIP,
                        SAVE_INTERVAL_SEC, VIEW_MODE, GRID_TILE_SIZE,
                        GRID_COLS, GRID_FPS)
import cctv


def log_uniform(lo, hi, rate):
  # samples a value log-uniformly between lo and hi; rate=0 -> lo, rate=1 -> hi
  log_lo = math.log(lo)
  log_hi = math.log(hi)
  v = log_lo * (1 - rate) + log_hi * rate
  return math.exp(v)


def _checkpoint_path(global_t):
  return os.path.join(CHECKPOINT_DIR, "checkpoint-{}.pt".format(global_t))


def _find_latest_checkpoint():
  if not os.path.isdir(CHECKPOINT_DIR):
    return None
  candidates = glob.glob(os.path.join(CHECKPOINT_DIR, "checkpoint-*.pt"))
  if not candidates:
    return None
  def step_of(path):
    m = re.search(r"checkpoint-(\d+)\.pt$", path)
    return int(m.group(1)) if m else -1
  return max(candidates, key=step_of)


def main():
  initial_learning_rate = log_uniform(INITIAL_ALPHA_LOW, INITIAL_ALPHA_HIGH,
                                      INITIAL_ALPHA_LOG_RATE)

  global_model = GaussianACNetwork(OBS_SIZE, ACTION_SIZE, HIDDEN_SIZE)
  global_model.share_memory()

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
    optimizer.share_memory()
    global_t = ckpt["global_t"]
    wall_t = ckpt["wall_t"]
    print("checkpoint loaded:", checkpoint_path)
    print(">>> global step set:", global_t)
  else:
    print("Could not find old checkpoint")
    global_t = 0
    wall_t = 0.0

  counter = mp.Value('l', global_t)
  counter_lock = mp.Lock()
  stop_flag = mp.Value('b', False)

  start_time = time.time() - wall_t

  wall = None
  if VIEW_MODE == "grid":
    tile_h, tile_w = GRID_TILE_SIZE
    wall = cctv.FrameWall(PARALLEL_SIZE, tile_h, tile_w)
    # not added to `processes`: closing the grid window must not count as
    # training having finished
    mp.Process(target=cctv.viewer, daemon=True,
               args=(wall, counter, stop_flag, GRID_COLS, GRID_FPS)).start()

  processes = []
  for rank in range(PARALLEL_SIZE):
    p = mp.Process(target=worker, args=(rank, global_model, optimizer,
                                        counter, counter_lock, stop_flag,
                                        initial_learning_rate, MAX_TIME_STEP,
                                        start_time, wall))
    p.start()
    processes.append(p)

  def signal_handler(signum, frame):
    print('You pressed Ctrl+C!')
    stop_flag.value = True

  signal.signal(signal.SIGINT, signal_handler)

  def save_checkpoint():
    if not os.path.exists(CHECKPOINT_DIR):
      os.makedirs(CHECKPOINT_DIR)
    t = counter.value
    torch.save({
      "model": global_model.state_dict(),
      "optimizer": optimizer.state_dict(),
      "global_t": t,
      "wall_t": time.time() - start_time,
    }, _checkpoint_path(t))
    print("checkpoint saved at global_t={}".format(t))

  print('Press Ctrl+C to stop')
  # poll instead of a blocking join() so a checkpoint can be written
  # periodically *while the workers keep running*, not only after they
  # all exit -- otherwise a process getting killed outright (no chance
  # for the SIGINT handler above to fire) loses all training progress
  last_save = time.time()
  while any(p.is_alive() for p in processes):
    time.sleep(5)
    if time.time() - last_save >= SAVE_INTERVAL_SEC:
      save_checkpoint()
      last_save = time.time()

  print('Now saving data. Please wait')
  save_checkpoint()


if __name__ == "__main__":
  main()
