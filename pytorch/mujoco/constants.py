# Hyperparameters for A3C's continuous-control variant (the paper's
# "Continuous Action Control Using the MuJoCo Physics Simulator" section),
# duplicated here (not shared with ../constants.py) so this folder is
# self-contained and importable on its own.

ENV_ID = "Walker2d-v5"
OBS_SIZE = 17   # Walker2d-v5's observation vector length
ACTION_SIZE = 6 # Walker2d-v5's action vector length -- 6 joint torques, each in [-1, 1]
HIDDEN_SIZE = 200 # two FC layers of this width, per the paper's continuous-control network

LOCAL_T_MAX = 20 # steps a worker plays before it bootstraps + syncs (the "n" in n-step returns)
RMSP_ALPHA = 0.99 # decay parameter for RMSProp
RMSP_EPSILON = 0.1 # epsilon parameter for RMSProp
CHECKPOINT_DIR = 'checkpoints_mujoco'
LOG_DIR = 'tmp/a3c_log_mujoco'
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
