import numpy as np
import gymnasium as gym
import mujoco

import biped_env  # noqa: F401 -- registers ENV_ID as an import side effect
from biped_env import rotate_vector_by_quat, tilt_from_quat
from constants import ENV_ID, OBS_SIZE, ACTION_SIZE, MAX_EPISODE_STEPS


def _axis_angle(axis, angle_rad):
  h = angle_rad / 2
  s = np.sin(h)
  return np.array([np.cos(h), axis[0] * s, axis[1] * s, axis[2] * s])


def _quat_mul(a, b):
  aw, ax, ay, az = a
  bw, bx, by, bz = b
  return np.array([
      aw * bw - ax * bx - ay * by - az * bz,
      aw * bx + ax * bw + ay * bz - az * by,
      aw * by - ax * bz + ay * bw + az * bx,
      aw * bz + ax * by - ay * bx + az * bw,
  ])


def test_tilt_from_quat_upright_is_zero():
  assert abs(tilt_from_quat(np.array([1.0, 0.0, 0.0, 0.0]))) < 1e-9


def test_tilt_from_quat_pure_yaw_is_zero():
  # 45 deg rotation about the vertical (z) axis is a turn, not a tilt
  q = _axis_angle(np.array([0., 0., 1.]), np.radians(45))
  assert abs(tilt_from_quat(q)) < 1e-9


def test_tilt_from_quat_combined_pitch_roll():
  # pitch=30 deg (body y), then roll=30 deg (body x), composed q = q_roll * q_pitch.
  # Verified numerically this session: g_body = (0.4330127, -0.5, -0.75),
  # tilt = arccos(0.75) = 41.4096 deg -- NOT 30, because the two don't decouple.
  q_pitch = _axis_angle(np.array([0., 1., 0.]), np.radians(30))
  q_roll = _axis_angle(np.array([1., 0., 0.]), np.radians(30))
  q = _quat_mul(q_roll, q_pitch)
  tilt_deg = np.degrees(tilt_from_quat(q))
  assert abs(tilt_deg - 41.4096) < 0.01


def test_registered_env_has_correct_shapes():
  env = gym.make(ENV_ID)
  assert env.observation_space.shape == (OBS_SIZE,)
  assert env.action_space.shape == (ACTION_SIZE,)
  env.close()


def test_reset_returns_finite_obs_of_correct_shape():
  env = gym.make(ENV_ID)
  obs, info = env.reset(seed=0)
  assert obs.shape == (OBS_SIZE,)
  assert np.all(np.isfinite(obs))
  env.close()


def test_reset_noise_varies_across_seeds():
  env = gym.make(ENV_ID)
  obs1, _ = env.reset(seed=1)
  obs2, _ = env.reset(seed=2)
  assert not np.allclose(obs1, obs2)
  env.close()


def test_reset_never_starts_inside_the_floor():
  # the reset noise bends the legs; the robot is lifted so no part starts embedded
  env = gym.make(ENV_ID)
  u = env.unwrapped
  for seed in range(100):
    env.reset(seed=seed)
    mujoco.mj_forward(u.model, u.data)
    dists = [c.dist for c in u.data.contact[:u.data.ncon]]
    assert not dists or min(dists) > -1e-4, f"seed {seed}: starts {-min(dists) * 1000:.2f} mm inside the floor"
  env.close()


def test_step_zero_action_from_upright_is_healthy_and_near_healthy_reward():
  env = gym.make(ENV_ID)
  env.reset(seed=0)
  obs, reward, terminated, truncated, info = env.step(np.zeros(ACTION_SIZE))
  assert obs.shape == (OBS_SIZE,)
  assert not terminated
  assert abs(reward - 1.0) < 0.1  # healthy_reward=1 dominates near-zero velocity/action
  env.close()


def test_step_action_at_actuator_bounds_does_not_error():
  env = gym.make(ENV_ID)
  env.reset(seed=0)
  obs, reward, terminated, truncated, info = env.step(env.action_space.high)
  assert np.all(np.isfinite(obs))
  env.close()


def test_random_rollout_stays_finite_or_terminates():
  env = gym.make(ENV_ID)
  env.reset(seed=0)
  for _ in range(200):
    action = env.action_space.sample()
    obs, reward, terminated, truncated, info = env.step(action)
    assert np.all(np.isfinite(obs))
    assert np.isfinite(reward)
    if terminated or truncated:
      env.reset(seed=0)
  env.close()


def test_tilt_boundary_49_9_degrees_stays_healthy():
  env = gym.make(ENV_ID).unwrapped
  env.reset(seed=0)
  qpos = env.data.qpos.copy()
  half = np.radians(49.9) / 2
  qpos[3:7] = [np.cos(half), 0, np.sin(half), 0]  # pure pitch, tilt == angle exactly
  env.set_state(qpos, env.data.qvel)
  _, _, terminated, _, _ = env.step(np.zeros(ACTION_SIZE))
  assert not terminated
  env.close()


def test_tilt_boundary_50_1_degrees_terminates():
  env = gym.make(ENV_ID).unwrapped
  env.reset(seed=0)
  qpos = env.data.qpos.copy()
  half = np.radians(50.1) / 2
  qpos[3:7] = [np.cos(half), 0, np.sin(half), 0]
  env.set_state(qpos, env.data.qvel)
  _, _, terminated, _, _ = env.step(np.zeros(ACTION_SIZE))
  assert terminated
  env.close()


def _terminates_at_height(height):
  env = gym.make(ENV_ID).unwrapped
  env.reset(seed=0)
  floor_z = env.model.geom("floor").pos[2]
  qpos = env.init_qpos.copy()
  qpos[2] = floor_z + height
  env.set_state(qpos, np.zeros(env.model.nv))
  healthy = env.is_healthy
  env.close()
  return not healthy


def test_default_pose_height_above_floor_is_about_0_197():
  env = gym.make(ENV_ID).unwrapped
  env.reset(seed=0)
  assert abs(env.base_height - 0.1974) < 0.006  # 5 mm reset noise
  env.close()


def test_observed_height_is_height_above_the_ground_not_world_z():
  # what a real robot can sense (ToF or leg kinematics): ~0.197 standing, not world z ~0
  env = gym.make(ENV_ID).unwrapped
  obs, _ = env.reset(seed=0)
  assert obs[0] == env.base_height
  assert abs(obs[0] - 0.1974) < 0.006
  env.close()


def test_observed_height_on_a_stair_is_measured_from_the_step():
  env = gym.make(ENV_ID, xml_file="8dof_biped_stable_fusion_easier_stairs.xml").unwrapped
  env.reset(seed=0)
  floor_z = env.model.geom("floor").pos[2]
  qpos = env.init_qpos.copy()
  for x in np.arange(0.0, 3.0, 0.01):  # walk the base forward until it is over a step
    qpos[0] = x
    env.set_state(qpos, np.zeros(env.model.nv))
    step_z = env._ground_z_below_base()
    if step_z > floor_z + 0.02:
      break
  else:
    raise AssertionError("no step found in front of the robot")
  qpos[2] = step_z + 0.19  # stand 19 cm above that step
  env.set_state(qpos, np.zeros(env.model.nv))
  obs = env._get_obs()
  assert abs(obs[0] - 0.19) < 1e-6           # sees height above the step...
  assert qpos[2] - floor_z > 0.19 + 0.02     # ...even though its world z is well above that
  env.close()


def test_height_limits_are_measured_from_the_floor():
  assert _terminates_at_height(0.139)
  assert not _terminates_at_height(0.141)
  assert not _terminates_at_height(0.249)
  assert _terminates_at_height(0.251)


def test_action_and_observation_layout():
  env = gym.make(ENV_ID).unwrapped
  assert (env.model.nq, env.model.nv, env.model.nu) == (15, 14, 8)
  assert np.allclose(np.degrees(env.action_space.high), 70, atol=1e-3)
  assert np.allclose(np.degrees(env.action_space.low), -70, atol=1e-3)
  names = [env.model.actuator(i).name for i in range(8)]
  joints = [env.model.joint(i).name for i in range(1, 9)]
  assert names == joints
  env.close()


def test_holding_default_pose_survives_a_full_episode():
  env = gym.make(ENV_ID)
  env.reset(seed=0)
  for _ in range(MAX_EPISODE_STEPS):
    _, _, terminated, truncated, _ = env.step(np.zeros(ACTION_SIZE))
    assert not terminated
  assert truncated
  env.close()


def test_reimporting_biped_env_does_not_raise():
  import importlib
  importlib.reload(biped_env)  # must not raise on double-registration


# --- observation layout: [actor (real-robot sensors) | privileged (critic only)] ---

def test_actor_observation_holds_only_what_the_real_robot_can_sense():
  from constants import ACTOR_OBS_SIZE
  env = gym.make(ENV_ID).unwrapped
  obs, _ = env.reset(seed=0)
  assert ACTOR_OBS_SIZE == 15
  assert obs[0] == env.base_height                                   # ToF x cos(tilt)
  g = rotate_vector_by_quat(np.array([1.0, -1, -1, -1]) * env.data.qpos[3:7], np.array([0.0, 0, -1]))
  assert np.allclose(obs[1:4], g)                                    # IMU gravity direction
  assert np.allclose(obs[4:7], env.data.qvel[3:6])                   # gyro (body frame)
  assert np.allclose(obs[7:15], 0)                                   # no command sent yet
  env.close()


def test_gravity_direction_follows_body_pitch():
  env = gym.make(ENV_ID).unwrapped
  env.reset(seed=0)
  qpos = env.data.qpos.copy()
  half = np.radians(30) / 2
  qpos[3:7] = [np.cos(half), 0, np.sin(half), 0]  # pitched 30 deg about y
  env.set_state(qpos, np.zeros(env.model.nv))
  g = env._get_obs()[1:4]
  assert np.allclose(g, [np.sin(np.radians(30)), 0, -np.cos(np.radians(30))], atol=1e-9)
  env.close()


def test_actor_observation_includes_the_last_command_clipped_to_servo_range():
  env = gym.make(ENV_ID).unwrapped
  env.reset(seed=0)
  action = np.linspace(-2, 2, ACTION_SIZE)  # some beyond the +-70 deg servo range
  obs, *_ = env.step(action)
  assert np.allclose(obs[7:15], np.clip(action, env.action_space.low, env.action_space.high))
  obs, _ = env.reset(seed=1)
  assert np.allclose(obs[7:15], 0)  # forgotten on reset
  env.close()


def test_privileged_part_holds_the_full_simulator_state():
  env = gym.make(ENV_ID).unwrapped
  env.reset(seed=0)
  obs, *_ = env.step(np.zeros(ACTION_SIZE))
  assert obs.shape == (OBS_SIZE,)
  assert np.allclose(obs[15:19], env.data.qpos[3:7])                      # quaternion incl. yaw
  assert np.allclose(obs[19:27], env.data.qpos[7:15])                     # true joint angles
  assert np.allclose(obs[27:41], np.clip(env.data.qvel, -10, 10))         # all velocities
  env.close()
