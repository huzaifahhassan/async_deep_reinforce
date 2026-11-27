# Custom Gymnasium MuJoCo environment for the 3D-printed biped
# (simple_biped/simple_biped_stable.xml), mirroring Walker2d-v5's own
# MujocoEnv subclass structure (gymnasium/envs/mujoco/walker2d_v5.py),
# which this project already traces end to end -- see
# docs/superpowers/specs/2026-11-27-simple-biped-env-design.md.
import numpy as np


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
