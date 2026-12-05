# Continuous-control counterpart of ../walker2d/worker.py, driving the custom
# biped instead of Walker2d-v5. Same rollout/bootstrap/async-gradient-push
# structure; the only biped-specific line is the `import biped_env` below,
# which registers ENV_ID as a side effect before gym.make can find it.
import time

import numpy as np
import torch
import gymnasium as gym

import biped_env  # noqa: F401 -- registers ENV_ID as an import side effect
from model import GaussianACNetwork, step_loss
from constants import (GAMMA, LOCAL_T_MAX, ENTROPY_BETA, OBS_SIZE,
                        ACTION_SIZE, HIDDEN_SIZE, ENV_ID, VIEW_MODE,
                        GRID_TILE_SIZE, GRID_RENDER_EVERY)

LOG_INTERVAL = 100
PERFORMANCE_LOG_INTERVAL = 1000


def _to_tensor(obs):
  return torch.from_numpy(obs).float().unsqueeze(0)


def anneal_learning_rate(optimizer, initial_lr, global_t, max_global_time_step):
  # linear decay from initial_lr down to 0 as the *shared* global_t
  # approaches max_global_time_step -- see ../atari/worker.py for why setting
  # group['lr'] here is safe across processes
  lr = initial_lr * (max_global_time_step - global_t) / max_global_time_step
  lr = max(lr, 0.0)
  for group in optimizer.param_groups:
    group['lr'] = lr


def ensure_shared_grads(local_model, global_model):
  for local_param, global_param in zip(local_model.parameters(), global_model.parameters()):
    global_param._grad = local_param.grad


def worker(rank, global_model, optimizer, counter, counter_lock, stop_flag,
           initial_lr, max_global_time_step, start_time, wall=None):
  torch.manual_seed(113 * rank)
  np.random.seed(113 * rank)

  # How this worker is watched (see VIEW_MODE in constants.py). In "human"
  # mode env.step() already draws each frame, so the loop never calls
  # env.render() for it. In grid mode the worker renders a small off-screen
  # frame from the robot's tracking camera into its slot of the shared
  # `wall`, which cctv.viewer tiles into one window.
  use_grid = VIEW_MODE == "grid" and wall is not None
  if use_grid:
    tile_h, tile_w = GRID_TILE_SIZE
    env = gym.make(ENV_ID, render_mode="rgb_array", camera_name="track",
                   height=tile_h, width=tile_w)
  elif VIEW_MODE == "windows" or (VIEW_MODE == "worker0" and rank == 0):
    env = gym.make(ENV_ID, render_mode="human")
  else:
    env = gym.make(ENV_ID)
  obs, _ = env.reset(seed=113 * rank)
  action_low = torch.from_numpy(env.action_space.low).float()
  action_high = torch.from_numpy(env.action_space.high).float()

  local_model = GaussianACNetwork(OBS_SIZE, ACTION_SIZE, HIDDEN_SIZE)

  episode_reward = 0.0
  local_t = 0
  prev_local_t = 0
  prev_loss_log_t = 0

  while True:
    if stop_flag.value:
      break
    with counter_lock:
      global_t = counter.value
    if global_t > max_global_time_step:
      break

    # copy weights from shared global model to local
    local_model.load_state_dict(global_model.state_dict())

    actions, rewards, means, stds, values = [], [], [], [], []
    fell = False
    start_local_t = local_t

    # play up to LOCAL_T_MAX steps (fewer if the episode ends first) before
    # computing a gradient update -- see ../atari/worker.py for why grad must
    # stay enabled through this loop
    for i in range(LOCAL_T_MAX):
      obs_t = _to_tensor(obs)
      mean, std, v = local_model(obs_t)
      mean, std, v = mean[0], std[0], v[0]

      dist = torch.distributions.Normal(mean, std)
      action = dist.sample()
      # clip only what actually gets executed in the env -- the log-prob
      # used for the policy gradient below is still taken under the
      # *unclipped* Gaussian, matching the paper's recipe for this
      clipped_action = torch.clamp(action, action_low, action_high).numpy()

      means.append(mean)
      stds.append(std)
      actions.append(action)
      values.append(v)

      if rank == 0 and local_t % LOG_INTERVAL == 0:
        print("mean={} std={}".format(mean.detach().numpy(), std.detach().numpy()))
        print(" V={}".format(v.item()))

      obs, reward, terminated, truncated, info = env.step(clipped_action)
      if use_grid and local_t % GRID_RENDER_EVERY == 0:
        wall.write(rank, env.render())
      terminal = terminated or truncated
      episode_reward += reward

      # no reward clipping here (unlike ../atari/worker.py's Atari case) --
      # MuJoCo's reward is already a dense, shaped scalar (forward velocity
      # minus a control-cost penalty), and clipping would throw away
      # exactly the magnitude information that makes that shaping useful
      rewards.append(reward)

      local_t += 1

      # the state the return is bootstrapped from; kept separately because
      # env.reset() below overwrites obs with the next episode's first state
      final_obs = obs

      if terminal:
        # only a fall ends the future rewards -- running out of time
        # (truncated) does not, the robot was still standing
        fell = terminated
        print("worker {} episode_reward={:.2f}".format(rank, episode_reward))
        if use_grid:
          wall.set_reward(rank, episode_reward)
        episode_reward = 0.0
        obs, _ = env.reset()
        break

    R = 0.0
    if not fell:
      # rollout ended mid-episode, or the episode ran out of time: bootstrap
      # the remaining return with the critic's own value estimate of the
      # final state instead of 0
      obs_t = _to_tensor(final_obs)
      with torch.no_grad():
        _, _, v_final = local_model(obs_t)
      R = v_final[0].item()

    # walk the rollout backwards accumulating the discounted n-step return,
    # same backward loop as ../atari/worker.py
    total_loss = torch.zeros(())
    for i in reversed(range(len(rewards))):
      R = rewards[i] + GAMMA * R
      advantage = (R - values[i]).detach()
      total_loss = total_loss + step_loss(means[i], stds[i], values[i],
                                          actions[i], advantage, R, ENTROPY_BETA)

    # boundary-crossing check, not an exact modulo -- see ../atari/worker.py
    if rank == 0 and local_t - prev_loss_log_t >= LOG_INTERVAL:
      prev_loss_log_t = local_t
      print("worker 0 loss={:.4f} (avg/step={:.4f}) at local_t={}".format(
          total_loss.item(), total_loss.item() / len(rewards), local_t))

    anneal_learning_rate(optimizer, initial_lr, global_t, max_global_time_step)

    local_model.zero_grad()
    total_loss.backward()
    ensure_shared_grads(local_model, global_model)
    optimizer.step()

    with counter_lock:
      counter.value += (local_t - start_local_t)

    if rank == 0 and local_t - prev_local_t >= PERFORMANCE_LOG_INTERVAL:
      prev_local_t += PERFORMANCE_LOG_INTERVAL
      elapsed_time = time.time() - start_time
      steps_per_sec = global_t / elapsed_time if elapsed_time > 0 else 0.0
      print("### Performance : {} STEPS in {:.0f} sec. {:.0f} STEPS/sec. {:.2f}M STEPS/hour".format(
        global_t, elapsed_time, steps_per_sec, steps_per_sec * 3600 / 1000000.))

  env.close()
