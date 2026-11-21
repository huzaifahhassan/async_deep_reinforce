# Plays a model through a fixed slice of real Pong time and writes the raw
# ALE screen to an mp4 -- a visual snapshot of what a given checkpoint's
# policy actually does, for later side-by-side comparison across training.
import os

import cv2
import numpy as np
import torch

from constants import CLIP_FPS, CLIP_SCALE, CLIP_SECONDS
from game_state import GameState


def choose_action(pi_values):
  # sample from the policy distribution, same as display.py
  return np.random.choice(len(pi_values), p=pi_values)


def record_clip(model, out_path, use_lstm, rand_seed=0):
  """Plays `model` through CLIP_SECONDS of Pong and writes the result to
  out_path. `model` must already hold the weights to show."""
  out_dir = os.path.dirname(out_path)
  if out_dir and not os.path.exists(out_dir):
    os.makedirs(out_dir)

  game_state = GameState(rand_seed, display=False)
  if use_lstm:
    model.reset_state()

  writer = None
  num_steps = CLIP_SECONDS * CLIP_FPS

  try:
    for _ in range(num_steps):
      s_t = torch.from_numpy(game_state.s_t).permute(2, 0, 1)
      pi = model.run_policy(s_t).numpy()
      action = choose_action(pi)
      game_state.process(action)

      # capture the frame *after* the action lands, so it matches s_t1 (the
      # same consequence-of-the-action the network will see next)
      frame = game_state.ale.getScreenRGB()
      frame = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
      if CLIP_SCALE != 1:
        frame = cv2.resize(frame, (frame.shape[1] * CLIP_SCALE, frame.shape[0] * CLIP_SCALE),
                            interpolation=cv2.INTER_NEAREST)

      if writer is None:
        h, w = frame.shape[:2]
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(out_path, fourcc, CLIP_FPS, (w, h))
        if not writer.isOpened():
          raise RuntimeError("could not open video writer for {}".format(out_path))
      writer.write(frame)

      if game_state.terminal:
        game_state.reset()
        if use_lstm:
          model.reset_state()
      else:
        game_state.update()
  finally:
    if writer is not None:
      writer.release()
