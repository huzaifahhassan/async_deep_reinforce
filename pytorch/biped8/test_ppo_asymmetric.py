# The PPO actor must only see the real-robot sensors; the critic sees everything.
import types

import numpy as np
import torch
from gymnasium.spaces import Box

from constants import OBS_SIZE, ACTOR_OBS_SIZE, ACTION_SIZE
from ppo_continuous_action import PPOGaussianACNetwork


def _network():
  torch.manual_seed(0)
  spaces = types.SimpleNamespace(single_observation_space=Box(-np.inf, np.inf, (OBS_SIZE,)),
                                 single_action_space=Box(-1.0, 1.0, (ACTION_SIZE,)))
  return PPOGaussianACNetwork(spaces)


def test_actor_ignores_privileged_observations():
  net = _network()
  obs = torch.randn(5, OBS_SIZE)
  changed = obs.clone()
  changed[:, ACTOR_OBS_SIZE:] = torch.randn(5, OBS_SIZE - ACTOR_OBS_SIZE)
  assert torch.equal(net.policy_mean(obs), net.policy_mean(changed))
  assert net.mean_net[0].in_features == ACTOR_OBS_SIZE  # the deployable network takes 15 inputs


def test_critic_uses_privileged_observations():
  net = _network()
  obs = torch.randn(5, OBS_SIZE)
  changed = obs.clone()
  changed[:, ACTOR_OBS_SIZE:] += 1.0
  assert not torch.allclose(net.run_value(obs), net.run_value(changed))
  assert net.value_net[0].in_features == OBS_SIZE
