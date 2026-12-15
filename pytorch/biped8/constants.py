# Hyperparameters for the 8-joint biped robot, duplicated here (not shared
# with ../walker2d/constants.py) so this folder is self-contained and
# importable on its own -- same convention ../walker2d/constants.py follows
# relative to ../atari/constants.py.
#
# See docs/superpowers/specs/2026-11-27-simple-biped-env-design.md for the
# full derivation of every value below.

ENV_ID = "Biped8-v0"
# Observation = [actor part | privileged part] (asymmetric actor-critic, PPO).
# The actor gets only what the real robot can sense: MG996 servos have no
# encoders, so no joint angles; an accelerometer+gyro IMU gives tilt (gravity
# direction) and rotation rates but no drift-free velocity or heading; a ToF
# gives height. The critic -- used only in training -- also gets the full
# simulator state.
ACTOR_OBS_SIZE = 15  # height above ground (1) + gravity in body frame (3) + gyro (3) + last servo command (8)
PRIVILEGED_OBS_SIZE = 26  # quaternion (4) + true joint angles (8) + qvel (14)
OBS_SIZE = ACTOR_OBS_SIZE + PRIVILEGED_OBS_SIZE  # 41, what the env returns and the critic sees
ACTION_SIZE = 8 # target angle for left roll, upper, lower, foot, then the same on the right
HIDDEN_SIZE = 200 # two FC layers of this width, per the paper's continuous-control network

# Episode / reward parameters (Gymnasium MujocoEnv-style)
FRAME_SKIP = 4            # 125 Hz control rate at timestep=0.002
HEALTHY_HEIGHT_RANGE = (0.14, 0.25)   # Base height above the floor, m (about 0.197 at reset)
TILT_LIMIT = 0.8727             # 50 degrees in radians; single order-independent tilt check
CTRL_COST_WEIGHT = 1e-3         # Walker2d-v5 default
RESET_NOISE_SCALE = 5e-3        # Walker2d-v5 default; uniform noise on every qpos/qvel at reset
HEALTHY_REWARD = 1              # Walker2d-v5 default, per-step alive bonus
FORWARD_REWARD_WEIGHT = 2
RADIAL_DISTANCE_WEIGHT = 5      # inert while standing is the task, load-bearing once walking is
MAX_EPISODE_STEPS = 800

LOCAL_T_MAX = 20 # steps a worker plays before it bootstraps + syncs (the "n" in n-step returns)
RMSP_ALPHA = 0.99 # decay parameter for RMSProp
RMSP_EPSILON = 0.1 # epsilon parameter for RMSProp
# Everything one training run writes (checkpoints, logs) lives in
# runs/<RUN_NAME>/. Change RUN_NAME to start a separate run; keep it to
# resume the existing one from its latest checkpoint.
RUN_NAME = 'run3'
RUN_DIR = 'runs/' + RUN_NAME
CHECKPOINT_DIR = RUN_DIR + '/checkpoints'
LOG_DIR = RUN_DIR + '/tensorboard'
SAVE_INTERVAL_SEC = 300 # how often train.py checkpoints while training keeps running
# How to watch training:
#   "grid"    - one window tiling every worker's camera, like CCTV (cctv.py)
#   "windows" - a separate interactive MuJoCo viewer per worker (slowest)
#   "worker0" - one interactive MuJoCo viewer for worker 0 only
#   "none"    - headless, fastest
VIEW_MODE = "grid"
GRID_TILE_SIZE = (480, 640)  # (height, width) in pixels of each worker's tile
GRID_COLS = 4                # tiles per row: 8 workers -> 2 rows of 4
GRID_RENDER_EVERY = 2        # a worker renders a tile every N env steps
GRID_FPS = 25                # how often the grid window refreshes
INITIAL_ALPHA_LOW = 1e-4    # log_uniform low limit for learning rate
INITIAL_ALPHA_HIGH = 1e-2   # log_uniform high limit for learning rate
INITIAL_ALPHA_LOG_RATE = 0.4226 # log_uniform interpolate rate for learning rate (around 7 * 10^-4)

PARALLEL_SIZE = 8 # number of worker processes (each owns one gym env + one local model)

GAMMA = 0.99 # discount factor for rewards
# much smaller than the discrete Atari network's 0.01 -- a Gaussian's
# differential entropy has a different scale than a softmax's, and a large
# coefficient here just inflates std instead of helping exploration
ENTROPY_BETA = 1e-4
MAX_TIME_STEP = 20 * 10**7 # training stops once the shared global step counter passes this
GRAD_NORM_CLIP = 40.0 # gradient norm clipping
USE_GPU = False # set True to run forward/backward passes on CUDA
