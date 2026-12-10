# Replays a trained ppo_continuous_action.py policy on the 8-joint biped.
#
#   python ppo_replay.py                         # latest PPO run, MuJoCo's full-quality
#                                                # interactive viewer, real time
#   python ppo_replay.py --video replay.mp4      # also/instead write an HD video (1920x1080)
#   python ppo_replay.py --checkpoint runs/<run>/checkpoints/checkpoint-999424.pt
#
# The policy acts greedily (the Gaussian's mean, no sampling), and its
# observations are normalised with the running mean/var saved in the
# checkpoint -- the network never saw raw observations during training, so
# replaying without them would feed it numbers on the wrong scale.
import argparse
import glob
import os
import re
import time
import types

import cv2
import gymnasium as gym
import numpy as np
import torch

import biped_env  # noqa: F401 -- registers ENV_ID as an import side effect
from constants import ENV_ID, MAX_EPISODE_STEPS
from ppo_continuous_action import PPOGaussianACNetwork

# starting camera angle; follow_robot() then keeps it centred on the Base
FOLLOW_CAMERA = {"distance": 0.9, "elevation": -15.0, "azimuth": 120.0}


def follow_robot(env, render_mode):
    # Gymnasium forces the viewer camera back to "free" on every render, so
    # its trackbodyid setting is ignored -- instead move the point the
    # camera looks at onto the robot each step. Mouse rotate/zoom still work.
    viewer = env.unwrapped.mujoco_renderer._get_viewer(render_mode)
    viewer.cam.lookat[:] = env.unwrapped.data.body("Base").xpos


def find_latest_checkpoint():
    paths = glob.glob(f"runs/{ENV_ID}__*/checkpoints/checkpoint-*.pt")
    if not paths:
        raise SystemExit(f"no PPO checkpoints under runs/{ENV_ID}__*/ -- train first")
    run_dir = max({p.split("checkpoints")[0] for p in paths}, key=os.path.getmtime)
    in_run = [p for p in paths if p.startswith(run_dir)]
    return max(in_run, key=lambda p: int(re.search(r"checkpoint-(\d+)\.pt$", p).group(1)))


def load_policy(path, env):
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    # PPOGaussianACNetwork reads the sizes off a vector env; give it just those two fields
    spaces = types.SimpleNamespace(single_observation_space=env.observation_space,
                                   single_action_space=env.action_space)
    model = PPOGaussianACNetwork(spaces)
    model.load_state_dict(checkpoint["model"])
    model.eval()
    obs_std = np.sqrt(checkpoint["obs_var"] + checkpoint["obs_epsilon"])
    print(f"loaded {path}  (global_t={checkpoint['global_t']})")
    return model, checkpoint["obs_mean"], obs_std


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", default=None, help="default: newest checkpoint of newest run")
    parser.add_argument("--episodes", type=int, default=5)
    parser.add_argument("--max-steps", type=int, default=MAX_EPISODE_STEPS, help="episode length (default: training's)")
    parser.add_argument("--video", default=None, help="write an mp4 here instead of opening the viewer")
    parser.add_argument("--width", type=int, default=1920)
    parser.add_argument("--height", type=int, default=1080)
    parser.add_argument("--speed", type=float, default=1.0, help="viewer playback speed, 1.0 = real time")
    parser.add_argument("--xml-file", default=None,
                        help="scene XML (e.g. 8dof_biped_stable_fusion_360_stairs.xml); default flat floor")
    args = parser.parse_args()
    scene = {"xml_file": args.xml_file} if args.xml_file else {}

    if args.video:
        env = gym.make(ENV_ID, render_mode="rgb_array", width=args.width, height=args.height,
                       default_camera_config=FOLLOW_CAMERA, max_episode_steps=args.max_steps, **scene)
        model_vis = env.unwrapped.model.vis
        model_vis.global_.offwidth = max(model_vis.global_.offwidth, args.width)  # off-screen buffer
        model_vis.global_.offheight = max(model_vis.global_.offheight, args.height)
        model_vis.quality.offsamples = 8  # anti-aliasing
        fps = round(1.0 / env.unwrapped.dt)
        writer = cv2.VideoWriter(args.video, cv2.VideoWriter_fourcc(*"mp4v"), fps,
                                 (args.width, args.height))
    else:
        env = gym.make(ENV_ID, render_mode="human", default_camera_config=FOLLOW_CAMERA,
                       max_episode_steps=args.max_steps, **scene)
        writer = None

    model, obs_mean, obs_std = load_policy(args.checkpoint or find_latest_checkpoint(), env)
    frame_time = env.unwrapped.dt / args.speed

    for episode in range(args.episodes):
        obs, _ = env.reset(seed=episode)
        episode_reward, steps, terminal = 0.0, 0, False
        while not terminal:
            started = time.perf_counter()
            normalised = np.clip((obs - obs_mean) / obs_std, -10, 10)
            with torch.no_grad():
                mean = model.mean_net(torch.as_tensor(normalised, dtype=torch.float32)[None])
            action = np.clip(mean[0].numpy(), env.action_space.low, env.action_space.high)
            obs, reward, terminated, truncated, _ = env.step(action)
            episode_reward += reward
            steps += 1
            terminal = terminated or truncated
            if writer:
                follow_robot(env, "rgb_array")
                writer.write(cv2.cvtColor(env.render(), cv2.COLOR_RGB2BGR))
            else:
                follow_robot(env, "human")
                env.render()
                time.sleep(max(0.0, frame_time - (time.perf_counter() - started)))
        end = "fell" if terminated else "time limit"
        print(f"episode {episode}: reward={episode_reward:.1f}  steps={steps}  ({end})")

    if writer:
        writer.release()
        print("video written to", os.path.abspath(args.video))
    env.close()


if __name__ == "__main__":
    main()
