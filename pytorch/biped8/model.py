# Continuous-control counterpart of ../atari/model.py. Walker2d's observation is
# already a flat vector of joint angles/velocities (MuJoCo gives you the
# full physics state directly, no raw pixels to convolve over), so there's
# no conv trunk here -- just two FC layers over the observation, same as
# ../atari/model.py's post-conv FC stack. The output side changes more: instead
# of one softmax over a handful of discrete actions, the policy head
# outputs the mean of a per-dimension Gaussian (plus a learned,
# state-independent log-std), since each of Walker2d's 6 joints takes a
# continuous torque in [-1, 1].
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def _init_fc(layer):
  # mirrors _fc_variable in ../../tensorflow_original/game_ac_network.py
  fan_in = layer.in_features
  d = 1.0 / math.sqrt(fan_in)
  nn.init.uniform_(layer.weight, -d, d)
  nn.init.uniform_(layer.bias, -d, d)


class GaussianACNetwork(nn.Module):
  """Actor-Critic network for continuous control: a diagonal Gaussian
  policy (mean from the network, log-std a learned parameter not
  conditioned on the observation -- the simplest continuous A3C baseline,
  and the one used here) plus a scalar value head."""

  def __init__(self, obs_size, action_size, hidden_size):
    super().__init__()
    self.fc1 = nn.Linear(obs_size, hidden_size)
    self.fc2 = nn.Linear(hidden_size, hidden_size)
    self.fc_mean = nn.Linear(hidden_size, action_size)
    self.fc_v = nn.Linear(hidden_size, 1)
    self.log_std = nn.Parameter(torch.zeros(action_size))

    _init_fc(self.fc1)
    _init_fc(self.fc2)
    _init_fc(self.fc_mean)
    _init_fc(self.fc_v)

  def forward(self, obs):
    h = F.relu(self.fc1(obs))
    h = F.relu(self.fc2(h))
    mean = self.fc_mean(h)
    v = self.fc_v(h).view(-1)
    std = self.log_std.exp().expand_as(mean)
    return mean, std, v

  def run_policy_and_value(self, obs_t):
    with torch.no_grad():
      mean, std, v = self.forward(obs_t.unsqueeze(0))
    return mean[0], std[0], v[0]

  def run_value(self, obs_t):
    with torch.no_grad():
      _, _, v = self.forward(obs_t.unsqueeze(0))
    return v[0]


def l2_loss(x):
  """Direct port of tf.nn.l2_loss: 0.5 * sum(x**2)."""
  return 0.5 * (x ** 2).sum()


def step_loss(mean, std, v, action, advantage, target_return, entropy_beta):
  """
  One rollout step's contribution to the total A3C loss -- continuous-action
  counterpart of ../atari/model.py's step_loss. `action` is the actual sample
  taken during the rollout (detached, like the discrete version's
  action_index); its log-probability under the *current* mean/std is what
  the policy gradient term uses, exactly as log_pi[action_index] does for
  the discrete case. `advantage` and `target_return` must already be
  detached constants -- same contract as ../atari/model.py's step_loss.
  """
  dist = torch.distributions.Normal(mean, std)

  # sum over action dimensions: the 6 joints are modeled as independent
  # per-dimension Gaussians, so the joint log-prob/entropy of the diagonal
  # distribution is just the sum of the per-dimension ones
  log_prob = dist.log_prob(action).sum()
  entropy = dist.entropy().sum()

  policy_loss = -(log_prob * advantage + entropy_beta * entropy)
  value_loss = 0.5 * l2_loss(target_return - v)

  return policy_loss + value_loss
