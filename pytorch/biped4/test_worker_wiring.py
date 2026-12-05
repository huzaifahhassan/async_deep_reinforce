import sys

import numpy as np
import torch
import gymnasium as gym


def test_worker_import_registers_env_as_side_effect():
  # force a fresh import regardless of what earlier tests in this run have
  # already cached, so this actually proves worker.py imports biped_env
  # itself rather than relying on another test having done it first
  sys.modules.pop('worker', None)
  sys.modules.pop('biped_env', None)
  import worker  # noqa: F401
  assert 'biped_env' in sys.modules


def test_anneal_learning_rate_linear_decay():
  from worker import anneal_learning_rate
  opt = torch.optim.SGD([torch.nn.Parameter(torch.zeros(1))], lr=1.0)
  anneal_learning_rate(opt, initial_lr=1.0, global_t=50, max_global_time_step=100)
  assert abs(opt.param_groups[0]['lr'] - 0.5) < 1e-9


def test_train_module_imports_cleanly():
  import train  # noqa: F401 -- only defines functions/behind __main__ guard


def test_env_and_network_shapes_agree_end_to_end():
  from constants import ENV_ID, OBS_SIZE, ACTION_SIZE, HIDDEN_SIZE
  from model import GaussianACNetwork
  env = gym.make(ENV_ID)
  obs, _ = env.reset(seed=0)
  net = GaussianACNetwork(OBS_SIZE, ACTION_SIZE, HIDDEN_SIZE)
  obs_t = torch.from_numpy(obs).float().unsqueeze(0)
  mean, std, v = net(obs_t)
  assert mean.shape == (1, ACTION_SIZE)
  action = np.clip(mean[0].detach().numpy(), env.action_space.low, env.action_space.high)
  obs, reward, terminated, truncated, info = env.step(action)
  assert obs.shape == (OBS_SIZE,)
  env.close()
