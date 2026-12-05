# Loads the latest checkpoint (if any) and renders the policy greedily
# (mean action, no sampling) for a few episodes -- a quick visual/numeric
# check of the custom biped, not part of the training loop itself. With no
# checkpoint yet (training hasn't run), falls back to a freshly initialized
# network so the physical model/sim can still be viewed.
import argparse
import glob
import os
import re

import numpy as np
import torch
import gymnasium as gym

import biped_env  # noqa: F401 -- registers ENV_ID as an import side effect
from model import GaussianACNetwork
from constants import OBS_SIZE, ACTION_SIZE, HIDDEN_SIZE, ENV_ID, CHECKPOINT_DIR


def _find_latest_checkpoint():
  candidates = glob.glob(os.path.join(CHECKPOINT_DIR, "checkpoint-*.pt"))
  if not candidates:
    return None
  def step_of(path):
    m = re.search(r"checkpoint-(\d+)\.pt$", path)
    return int(m.group(1)) if m else -1
  return max(candidates, key=step_of)


def main():
  parser = argparse.ArgumentParser()
  parser.add_argument("--episodes", type=int, default=3)
  parser.add_argument("--checkpoint", type=str, default=None)
  parser.add_argument("--render", action="store_true", default=True)
  parser.add_argument("--no-render", dest="render", action="store_false")
  args = parser.parse_args()

  model = GaussianACNetwork(OBS_SIZE, ACTION_SIZE, HIDDEN_SIZE)

  checkpoint_path = args.checkpoint or _find_latest_checkpoint()
  if checkpoint_path:
    ckpt = torch.load(checkpoint_path, map_location="cpu")
    model.load_state_dict(ckpt["model"])
    print("loaded", checkpoint_path, "(global_t={})".format(ckpt["global_t"]))
  else:
    print("no checkpoint found in {} -- training hasn't run yet;"
          " showing a freshly initialized (untrained) network instead".format(CHECKPOINT_DIR))
  model.eval()

  env = gym.make(ENV_ID, render_mode="human" if args.render else None)
  action_low = env.action_space.low
  action_high = env.action_space.high

  for ep in range(args.episodes):
    obs, _ = env.reset()
    total_reward = 0.0
    steps = 0
    terminal = False
    while not terminal:
      obs_t = torch.from_numpy(obs).float().unsqueeze(0)
      with torch.no_grad():
        mean, _, _ = model(obs_t)
      action = np.clip(mean[0].numpy(), action_low, action_high)
      obs, reward, terminated, truncated, info = env.step(action)
      if args.render:
        env.render()
      total_reward += reward
      steps += 1
      terminal = terminated or truncated
    print("episode {}: reward={:.2f} steps={}".format(ep, total_reward, steps))

  env.close()


if __name__ == "__main__":
  main()
