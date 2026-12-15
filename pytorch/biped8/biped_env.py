# Custom Gymnasium MuJoCo environment for the 3D-printed biped
# (robots/8dof_biped/8dof_biped_stable.xml), mirroring Walker2d-v5's own
# MujocoEnv subclass structure (gymnasium/envs/mujoco/walker2d_v5.py),
# which this project already traces end to end -- see
# docs/superpowers/specs/2026-11-27-simple-biped-env-design.md.
import os

import mujoco
import numpy as np
import gymnasium as gym
from gymnasium.envs.mujoco import MujocoEnv
from gymnasium.spaces import Box

from constants import (ENV_ID, OBS_SIZE, ACTION_SIZE, FRAME_SKIP,
                        HEALTHY_HEIGHT_RANGE, TILT_LIMIT, CTRL_COST_WEIGHT,
                        RESET_NOISE_SCALE, HEALTHY_REWARD,
                        FORWARD_REWARD_WEIGHT, RADIAL_DISTANCE_WEIGHT, MAX_EPISODE_STEPS)

_ROBOT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                          "..", "..", "robots", "8dof_biped")
_MODEL_PATH = os.path.join(_ROBOT_DIR, "8dof_biped_stable.xml")


def rotate_vector_by_quat(q, v):
  """Rotate vector v (length 3) by quaternion q ([w, x, y, z]), using the
  optimized formula verified this session against MuJoCo's own
  mju_rotVecQuat: t = 2 * cross(q_xyz, v); result = v + w*t + cross(q_xyz, t)."""
  w = q[0]
  q_xyz = q[1:4]
  t = 2.0 * np.cross(q_xyz, v)
  return v + w * t + np.cross(q_xyz, t)


def _conj(q):
  return np.array([q[0], -q[1], -q[2], -q[3]])


def tilt_from_quat(q):
  """Angle (radians) between the body's own up-axis and world vertical --
  order-independent, unlike separately decomposing pitch/roll (see the
  design doc's Section 3 for the numerical case that motivated this)."""
  g_body = rotate_vector_by_quat(_conj(q), np.array([0.0, 0.0, -1.0]))
  return np.arccos(np.clip(-g_body[2], -1.0, 1.0))


class BipedEnv(MujocoEnv):
  """Standing/walking task for the 3D-printed biped. Action: target angle for
  each of the 8 leg joints, written to the <position> PD actuators' ctrl.

  Observation (41) = actor part (15) + privileged part (26), for an
  asymmetric actor-critic: the actor (the policy that runs on the robot) gets
  only what the real hardware can sense; the critic, used only in training,
  gets everything the simulator knows.
    actor:      height above the ground under the Base (1, ToF x cos(tilt)),
                gravity direction in the body frame (3, IMU tilt),
                body angular velocity (3, gyro), last servo command (8)
    privileged: orientation quaternion (4, includes heading, which drifts on a
                real IMU), true joint angles (8, MG996 servos have no
                encoders), qvel (14, includes linear velocity)."""

  metadata = {
      "render_modes": ["human", "rgb_array", "depth_array", "rgbd_tuple"],
  }

  def __init__(self, xml_file=None, **kwargs):
    # xml_file: another scene for the same robot (e.g. with stairs), given
    # as a path or a file name inside robots/8dof_biped/. Default: flat floor.
    if xml_file is None:
      model_path = _MODEL_PATH
    elif os.path.isabs(xml_file) or os.path.exists(xml_file):
      model_path = os.path.abspath(xml_file)
    else:
      model_path = os.path.join(_ROBOT_DIR, xml_file)
    self._last_action = np.zeros(ACTION_SIZE)  # the servo command the robot last sent
    observation_space = Box(low=-np.inf, high=np.inf, shape=(OBS_SIZE,), dtype=np.float64)
    MujocoEnv.__init__(self, model_path, FRAME_SKIP,
                        observation_space=observation_space, **kwargs)
    self.metadata["render_fps"] = int(np.round(1.0 / self.dt))
    self._base_body_id = self.model.body("Base").id
    self._floor_z = self.model.geom("floor").pos[2]

  def _get_obs(self):
    quat = self.data.qpos[3:7]
    actor = np.concatenate([
        # height above the ground under the Base, not world z: what a downward
        # ToF measures, and on stairs world z keeps rising while this doesn't
        [self.base_height],
        rotate_vector_by_quat(_conj(quat), np.array([0.0, 0.0, -1.0])),  # gravity in body frame
        np.clip(self.data.qvel[3:6], -10, 10),  # free joint angular velocity is in the body frame, like a gyro
        self._last_action,
    ])
    privileged = np.concatenate([
        quat,
        self.data.qpos[7:],  # true joint angles
        np.clip(self.data.qvel.flat, -10, 10),
    ])
    return np.concatenate([actor, privileged])

  @property
  def base_height(self):
    """Height of the Base origin above the ground directly under it. qpos[2]
    alone is not a height: it is world z, which is about 0 at reset because
    the XML puts the floor below the origin. On flat ground this is exactly
    qpos[2] - floor z; with stairs it is measured from the step underneath,
    so climbing doesn't push the robot out of HEALTHY_HEIGHT_RANGE."""
    return self.data.qpos[2] - self._ground_z_below_base()

  def _ground_z_below_base(self):
    # cast a ray straight down from the Base, skipping the robot's own parts
    # (only world-fixed geoms -- floor, steps -- count as ground)
    point = self.data.xpos[self._base_body_id].copy()
    down = np.array([0.0, 0.0, -1.0])
    hit_geom = np.array([-1], dtype=np.int32)
    for _ in range(10):
      distance = mujoco.mj_ray(self.model, self.data, point, down, None, 1,
                               self._base_body_id, hit_geom)
      if hit_geom[0] < 0:
        return self._floor_z  # nothing below (off the edge of the world)
      point = point + down * distance
      if self.model.geom_bodyid[hit_geom[0]] == 0:  # body 0 = the world
        return point[2]
      point = point + down * 1e-6  # hit a leg: continue the ray below it
    return self._floor_z

  @property
  def is_healthy(self):
    min_height, max_height = HEALTHY_HEIGHT_RANGE
    healthy_z = min_height < self.base_height < max_height # healthy_z is True if the height is within the healthy range
    tilt = tilt_from_quat(self.data.qpos[3:7]) 
    healthy_tilt = tilt < TILT_LIMIT # healthy_tilt is True if tilt is less than the tilt limit
    return healthy_z and healthy_tilt

  def reset_model(self):
    noise_low = -RESET_NOISE_SCALE
    noise_high = RESET_NOISE_SCALE
    qpos = self.init_qpos + self.np_random.uniform(
        low=noise_low, high=noise_high, size=self.model.nq)
    qvel = self.init_qvel + self.np_random.uniform(
        low=noise_low, high=noise_high, size=self.model.nv)
    self._last_action = np.zeros(ACTION_SIZE)
    self.set_state(qpos, qvel)
    # the joint noise can bend a leg so a foot starts a few mm inside the floor;
    # the stiff sole contact would then kick the robot out on the first step.
    # Lift the whole robot by the deepest overlap with the ground instead.
    world_geom = self.model.geom_bodyid == 0
    overlaps = [c.dist for c in self.data.contact[:self.data.ncon]
                if world_geom[c.geom1] or world_geom[c.geom2]]  # set_state ran mj_forward
    if overlaps and min(overlaps) < 0:
      qpos[2] -= min(overlaps)
      self.set_state(qpos, qvel)
    return self._get_obs()

  def step(self, action):
    # the servos can only reach their range, so that is the command the robot "sent"
    self._last_action = np.clip(action, self.action_space.low, self.action_space.high)
    x_position_before = self.data.qpos[0]
    self.do_simulation(action, self.frame_skip) # this just runs the actions not return as of yet
    x_position_after = self.data.qpos[0]
    x_velocity = (x_position_after - x_position_before) / self.dt

    healthy = self.is_healthy
    forward_reward = FORWARD_REWARD_WEIGHT * x_velocity 
    healthy_reward = HEALTHY_REWARD if healthy else 0.0
    further_reward = RADIAL_DISTANCE_WEIGHT * np.linalg.norm(self.data.qpos[0:2])  # this is like doing root(x^2 + y^2) to get the distance from the origin in the xy-plane
    ctrl_cost = CTRL_COST_WEIGHT * np.sum(np.square(action))
    reward = forward_reward + healthy_reward + further_reward - ctrl_cost

    terminated = not healthy # if healthy then not terminated, if not healthy then terminated
    observation = self._get_obs()
    info = {
        "x_position": x_position_after,
        "x_velocity": x_velocity,
        "reward_forward": forward_reward,
        "reward_survive": healthy_reward,
        "reward_further": further_reward,
        "reward_ctrl": -ctrl_cost,
    }

    if self.render_mode == "human":
      self.render()
    return observation, reward, terminated, False, info


if ENV_ID not in gym.envs.registry:
  gym.register(id=ENV_ID, entry_point=f"{__name__}:BipedEnv",
               max_episode_steps=MAX_EPISODE_STEPS)
