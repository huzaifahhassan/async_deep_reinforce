import math

from constants import (OBS_SIZE, ACTOR_OBS_SIZE, ACTION_SIZE, ENV_ID, FRAME_SKIP,
                        HEALTHY_HEIGHT_RANGE, TILT_LIMIT, CTRL_COST_WEIGHT,
                        RESET_NOISE_SCALE, HEALTHY_REWARD,
                        FORWARD_REWARD_WEIGHT, MAX_EPISODE_STEPS)


def test_biped8_constants():
  assert OBS_SIZE == 41        # actor's 15 + 26 privileged values for the critic
  assert ACTOR_OBS_SIZE == 15  # what the real robot can sense
  assert ACTION_SIZE == 8
  assert ENV_ID == "Biped8-v0"
  assert FRAME_SKIP == 4
  assert HEALTHY_HEIGHT_RANGE == (0.14, 0.25)
  assert abs(TILT_LIMIT - math.radians(50)) < 1e-4
  assert CTRL_COST_WEIGHT == 1e-3
  assert RESET_NOISE_SCALE == 5e-3
  assert HEALTHY_REWARD == 1
  assert FORWARD_REWARD_WEIGHT == 2
  assert MAX_EPISODE_STEPS > 0  # a tuning knob, deliberately not pinned
