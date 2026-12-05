import math

from constants import (OBS_SIZE, ACTION_SIZE, ENV_ID, FRAME_SKIP,
                        HEALTHY_Z_RANGE, TILT_LIMIT, CTRL_COST_WEIGHT,
                        RESET_NOISE_SCALE, HEALTHY_REWARD,
                        FORWARD_REWARD_WEIGHT, MAX_EPISODE_STEPS)


def test_biped_constants_match_design_doc():
  assert OBS_SIZE == 19
  assert ACTION_SIZE == 4
  assert ENV_ID == "SimpleBiped-v0"
  assert FRAME_SKIP == 4
  assert HEALTHY_Z_RANGE == (-0.1, 0.1)
  assert abs(TILT_LIMIT - math.radians(50)) < 1e-4
  assert CTRL_COST_WEIGHT == 1e-3
  assert RESET_NOISE_SCALE == 5e-3
  assert HEALTHY_REWARD == 1
  assert FORWARD_REWARD_WEIGHT == 2
  assert MAX_EPISODE_STEPS == 1500
