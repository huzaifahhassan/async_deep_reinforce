import numpy as np

from biped_env import rotate_vector_by_quat, tilt_from_quat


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
