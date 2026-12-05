# Hyperparameters for the custom biped robot, duplicated here (not shared
# with ../walker2d/constants.py) so this folder is self-contained and
# importable on its own -- same convention ../walker2d/constants.py follows
# relative to ../atari/constants.py.
#
# See docs/superpowers/specs/2026-11-27-simple-biped-env-design.md for the
# full derivation of every value below.

ENV_ID = "SimpleBiped-v0"
OBS_SIZE = 19   # z (1) + orientation quaternion (4) + 4 joint angles + qvel (10)
ACTION_SIZE = 4 # target angle for hip_left, knee_left, hip_right, knee_right
HIDDEN_SIZE = 200 # two FC layers of this width, per the paper's continuous-control network

# Episode / reward parameters (Gymnasium MujocoEnv-style)
FRAME_SKIP = 4            # 125 Hz control rate at timestep=0.002
HEALTHY_Z_RANGE = (-0.1, 0.1)   # base sits at world z=0 at reset (verified)
TILT_LIMIT = 0.8727             # 50 degrees in radians; single order-independent tilt check
CTRL_COST_WEIGHT = 1e-3         # Walker2d-v5 default
RESET_NOISE_SCALE = 5e-3        # Walker2d-v5 default; uniform noise on every qpos/qvel at reset
HEALTHY_REWARD = 1              # Walker2d-v5 default, per-step alive bonus
FORWARD_REWARD_WEIGHT = 2       # inert while standing is the task, load-bearing once walking is
MAX_EPISODE_STEPS = 300

LOCAL_T_MAX = 20 # steps a worker plays before it bootstraps + syncs (the "n" in n-step returns)
RMSP_ALPHA = 0.99 # decay parameter for RMSProp
RMSP_EPSILON = 0.1 # epsilon parameter for RMSProp
# Everything one training run writes (checkpoints, logs) lives in
# runs/<RUN_NAME>/. Change RUN_NAME to start a separate run; keep it to
# resume the existing one from its latest checkpoint.
RUN_NAME = 'run2_300steps'
RUN_DIR = 'runs/' + RUN_NAME
CHECKPOINT_DIR = RUN_DIR + '/checkpoints'
LOG_DIR = RUN_DIR + '/tensorboard'
SAVE_INTERVAL_SEC = 300 # how often train.py checkpoints while training keeps running
INITIAL_ALPHA_LOW = 1e-4    # log_uniform low limit for learning rate
INITIAL_ALPHA_HIGH = 1e-2   # log_uniform high limit for learning rate
INITIAL_ALPHA_LOG_RATE = 0.4226 # log_uniform interpolate rate for learning rate (around 7 * 10^-4)

PARALLEL_SIZE = 4 # number of worker processes (each owns one gym env + one local model)

GAMMA = 0.99 # discount factor for rewards
# much smaller than the discrete Atari network's 0.01 -- a Gaussian's
# differential entropy has a different scale than a softmax's, and a large
# coefficient here just inflates std instead of helping exploration
ENTROPY_BETA = 1e-4
MAX_TIME_STEP = 20 * 10**7 # training stops once the shared global step counter passes this
GRAD_NORM_CLIP = 40.0 # gradient norm clipping
USE_GPU = False # set True to run forward/backward passes on CUDA
