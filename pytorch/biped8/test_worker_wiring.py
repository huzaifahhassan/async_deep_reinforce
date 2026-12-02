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


def _run_worker_once(monkeypatch, terminated, truncated):
  """Runs the real worker for one 20-step rollout on a scripted env that ends
  on the second step, and returns (targets passed to step_loss, V used)."""
  import worker
  from constants import OBS_SIZE, ACTION_SIZE, HIDDEN_SIZE
  from model import GaussianACNetwork
  FINAL, RESET = np.full(OBS_SIZE, 0.3), np.full(OBS_SIZE, -0.7)
  flag = torch.multiprocessing.get_context("spawn").Value('b', False)

  class Env:
    action_space = gym.spaces.Box(-1.0, 1.0, (ACTION_SIZE,), np.float32)
    n = 0
    def reset(self, seed=None):
      return RESET, {}
    def step(self, action):
      self.n += 1
      if self.n == 2:
        flag.value = True  # one rollout only
        return FINAL, 1.0, terminated, truncated, {}
      return RESET, 1.0, False, False, {}
    def close(self):
      pass

  targets = []
  real = worker.step_loss
  def spy(mean, std, v, action, advantage, R, beta):
    targets.append(R)
    return real(mean, std, v, action, advantage, R, beta)

  monkeypatch.setattr(worker.gym, "make", lambda *a, **k: Env())
  monkeypatch.setattr(worker, "step_loss", spy)
  torch.manual_seed(0)
  model = GaussianACNetwork(OBS_SIZE, ACTION_SIZE, HIDDEN_SIZE)
  def V(o):
    return model.run_value(worker._to_tensor(o)[0]).item()
  v_final, v_reset = V(FINAL), V(RESET)
  ctx = torch.multiprocessing.get_context("spawn")
  opt = torch.optim.SGD(model.parameters(), lr=0.0)
  worker.worker(1, model, opt, ctx.Value('l', 0), ctx.Lock(), flag, 0.0, 100, 0.0)
  return targets, v_final, v_reset


def test_falling_gives_the_final_state_zero_value(monkeypatch):
  targets, _, _ = _run_worker_once(monkeypatch, terminated=True, truncated=False)
  assert np.allclose(targets, [1.0, 1.99])


def test_running_out_of_time_bootstraps_from_the_final_state(monkeypatch):
  targets, v_final, v_reset = _run_worker_once(monkeypatch, terminated=False, truncated=True)
  assert abs(v_final - v_reset) > 1e-3  # otherwise this could not tell them apart
  assert np.allclose(targets[0], 1.0 + 0.99 * v_final, atol=1e-5)


def test_falling_on_the_last_allowed_step_counts_as_a_fall(monkeypatch):
  targets, _, _ = _run_worker_once(monkeypatch, terminated=True, truncated=True)
  assert np.allclose(targets, [1.0, 1.99])
