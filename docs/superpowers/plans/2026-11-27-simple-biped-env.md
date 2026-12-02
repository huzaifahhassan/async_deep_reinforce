# Simple Biped Environment Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Register the user's custom 3D-printed biped robot as a Gymnasium environment and wire it into the existing A3C continuous-control training pipeline, as a self-contained `pytorch/biped/` sibling of `pytorch/mujoco/`.

**Architecture:** A `BipedEnv(gymnasium.envs.mujoco.MujocoEnv)` subclass, structured as a close mirror of Gymnasium's own `Walker2dEnv` (traced end-to-end from the installed package source this session), loading `simple_biped/simple_biped_stable.xml` in place. Registered via `gymnasium.register` as an import-time side effect, so the existing `worker.py`'s `gym.make(ENV_ID, ...)` call needs no structural change — only `ENV_ID` changes, plus one new `import biped_env` line for the registration side effect. `model.py` (the `GaussianACNetwork`) and `shared_optim.py` (`SharedRMSprop`) are environment-agnostic and copy over unchanged.

**Tech Stack:** Python, PyTorch, Gymnasium (`gymnasium.envs.mujoco.MujocoEnv`), MuJoCo, pytest.

**Spec:** `docs/superpowers/specs/2026-11-27-simple-biped-env-design.md`

## Global Constraints

- `OBS_SIZE = 19` (`z` + quaternion(4) + 4 joint angles + qvel(10), per the spec's §4).
- `ACTION_SIZE = 4` (`hip_left`, `knee_left`, `hip_right`, `knee_right` target angles).
- `ENV_ID = "SimpleBiped-v0"`.
- `FRAME_SKIP = 4`, `HEALTHY_Z_RANGE = (-0.1, 0.1)`, `TILT_LIMIT = 0.8727` rad (50°), `CTRL_COST_WEIGHT = 1e-3`, `RESET_NOISE_SCALE = 5e-3`, `HEALTHY_REWARD = 1`, `FORWARD_REWARD_WEIGHT = 2`, `MAX_EPISODE_STEPS = 1500`.
- `CHECKPOINT_DIR = 'checkpoints_biped'`, `LOG_DIR = 'tmp/a3c_log_biped'`.
- `timestep=0.002` and `integrator=Euler` in the XML are not touched by any task here.
- The model XML is referenced in place at `simple_biped/simple_biped_stable.xml` (repo root), resolved relative to `biped_env.py`'s own file path — never copied.
- Forward direction for `forward_reward` is world `+x` (`qpos[0]`), matching the XML's default mesh orientation, same convention as Walker2d-v5.
- Tests follow this repo's existing convention (plain pytest functions, `from <module> import X`, run from inside the module's own directory) — see `pytorch/test_shared_optim.py`.

## Review Focus

1. **Divergent/NaN physics under random early-training actions** — a random policy can command large PD targets; the env must either stay finite or terminate before NaN reaches the network. (Task 3)
2. **Reset noise actually varies state across seeds** — `reset_noise_scale` must not be silently inert. (Task 3)
3. **Tilt boundary precision** — 49.9° must stay healthy, 50.1° must terminate; the comparison direction (`<` vs `<=`) must match the agreed bound exactly. (Task 3)
4. **Re-importing the env module doesn't crash multi-worker training** — `gymnasium.register` called twice (e.g. a reload, or an already-registered id) must not raise. (Task 3)
5. **Actions at the actuator's clipped bounds** — `action_space.low`/`.high` (the `inheritrange=0.5` edges) must step without error or NaN. (Task 3)

---

### Task 1: `pytorch/biped/constants.py` + copy environment-agnostic modules

**Files:**
- Create: `pytorch/biped/constants.py`
- Create: `pytorch/biped/model.py` (verbatim copy of `pytorch/mujoco/model.py`)
- Create: `pytorch/biped/shared_optim.py` (verbatim copy of `pytorch/mujoco/shared_optim.py`)
- Test: `pytorch/biped/test_constants.py`

**Interfaces:**
- Produces: `OBS_SIZE=19`, `ACTION_SIZE=4`, `HIDDEN_SIZE=200`, `ENV_ID="SimpleBiped-v0"`, `FRAME_SKIP=4`, `HEALTHY_Z_RANGE=(-0.1, 0.1)`, `TILT_LIMIT=0.8727`, `CTRL_COST_WEIGHT=1e-3`, `RESET_NOISE_SCALE=5e-3`, `HEALTHY_REWARD=1`, `FORWARD_REWARD_WEIGHT=2`, `MAX_EPISODE_STEPS=1500`, `CHECKPOINT_DIR='checkpoints_biped'`, `LOG_DIR='tmp/a3c_log_biped'`, plus the unchanged A3C hyperparameters already in `pytorch/mujoco/constants.py` (`LOCAL_T_MAX`, `RMSP_ALPHA`, `RMSP_EPSILON`, `SAVE_INTERVAL_SEC`, `INITIAL_ALPHA_LOW/HIGH/LOG_RATE`, `PARALLEL_SIZE`, `GAMMA`, `ENTROPY_BETA`, `MAX_TIME_STEP`, `GRAD_NORM_CLIP`, `USE_GPU`).

- [ ] **Step 1: Write the failing test**

```python
# pytorch/biped/test_constants.py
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
```

- [ ] **Step 2: Run test to verify it fails**

Run: `cd pytorch/biped && python -m pytest test_constants.py -v`
Expected: FAIL/ERROR — `ModuleNotFoundError: No module named 'constants'` (the directory doesn't exist yet).

- [ ] **Step 3: Create the files**

Create `pytorch/biped/constants.py` with every value from this task's Interfaces block (copy the unchanged A3C hyperparameters' values directly from `pytorch/mujoco/constants.py`). Copy `pytorch/mujoco/model.py` to `pytorch/biped/model.py` and `pytorch/mujoco/shared_optim.py` to `pytorch/biped/shared_optim.py` byte-for-byte (no logic changes — both are environment-agnostic).

- [ ] **Step 4: Run test to verify it passes**

Run: `cd pytorch/biped && python -m pytest test_constants.py -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add pytorch/biped/constants.py pytorch/biped/model.py pytorch/biped/shared_optim.py pytorch/biped/test_constants.py
git commit -m "feat(biped): add constants and copy environment-agnostic A3C modules"
```

---

### Task 2: Quaternion rotation + tilt helper functions

**Files:**
- Create: `pytorch/biped/biped_env.py` (this task: only the two pure helper functions)
- Test: `pytorch/biped/test_biped_env.py`

**Interfaces:**
- Consumes: nothing (pure NumPy math).
- Produces: `rotate_vector_by_quat(q: np.ndarray, v: np.ndarray) -> np.ndarray` (`q` is `[w, x, y, z]`, `v` is length-3); `tilt_from_quat(q: np.ndarray) -> float` (radians). Task 3 consumes both.

- [ ] **Step 1: Write the failing tests**

```python
# pytorch/biped/test_biped_env.py
import numpy as np
from biped_env import rotate_vector_by_quat, tilt_from_quat

def _axis_angle(axis, angle_rad):
    h = angle_rad / 2
    s = np.sin(h)
    return np.array([np.cos(h), axis[0]*s, axis[1]*s, axis[2]*s])

def _quat_mul(a, b):
    aw, ax, ay, az = a
    bw, bx, by, bz = b
    return np.array([
        aw*bw - ax*bx - ay*by - az*bz,
        aw*bx + ax*bw + ay*bz - az*by,
        aw*by - ax*bz + ay*bw + az*bx,
        aw*bz + ax*by - ay*bx + az*bw,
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
```

- [ ] **Step 2: Run test to verify it fails**

Run: `cd pytorch/biped && python -m pytest test_biped_env.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'biped_env'`.

- [ ] **Step 3: Implement `rotate_vector_by_quat` and `tilt_from_quat` in `biped_env.py`**

`rotate_vector_by_quat(q, v)`: conjugate `q` (`[w, -x, -y, -z]`), then apply the optimized quaternion-vector rotation formula already verified this session (`t = 2 * cross(q_xyz, v)`; `result = v + q_w * t + cross(q_xyz, t)`). `tilt_from_quat(q)`: `g_body = rotate_vector_by_quat(conj(q), [0, 0, -1])`; return `arccos(clip(-g_body[2], -1, 1))`.

- [ ] **Step 4: Run test to verify it passes**

Run: `cd pytorch/biped && python -m pytest test_biped_env.py -v`
Expected: PASS (3 passed)

- [ ] **Step 5: Commit**

```bash
git add pytorch/biped/biped_env.py pytorch/biped/test_biped_env.py
git commit -m "feat(biped): add quaternion rotation and tilt-angle helpers"
```

---

### Task 3: `BipedEnv(MujocoEnv)` — observation, reset, step, reward, termination

**Files:**
- Modify: `pytorch/biped/biped_env.py` (add the class + `gymnasium.register` call)
- Test: `pytorch/biped/test_biped_env.py` (append)

**Interfaces:**
- Consumes: `rotate_vector_by_quat`, `tilt_from_quat` (Task 2); `OBS_SIZE`, `ACTION_SIZE`, `ENV_ID`, `FRAME_SKIP`, `HEALTHY_Z_RANGE`, `TILT_LIMIT`, `CTRL_COST_WEIGHT`, `RESET_NOISE_SCALE`, `HEALTHY_REWARD`, `FORWARD_REWARD_WEIGHT`, `MAX_EPISODE_STEPS` (Task 1).
- Produces: `BipedEnv` class, registered under `ENV_ID` as an import-time side effect of importing `biped_env`. `gym.make(ENV_ID)` returns a working env with `observation_space.shape == (OBS_SIZE,)` and `action_space.shape == (ACTION_SIZE,)`. Task 4 consumes this via `import biped_env` for its registration side effect only.

- [ ] **Step 1: Write the failing tests**

```python
# appended to pytorch/biped/test_biped_env.py
import gymnasium as gym
import biped_env  # noqa: F401 -- registers ENV_ID as an import side effect
from constants import ENV_ID, OBS_SIZE, ACTION_SIZE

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

def test_step_zero_action_from_upright_is_healthy_and_near_healthy_reward():
    env = gym.make(ENV_ID)
    env.reset(seed=0)
    obs, reward, terminated, truncated, info = env.step(np.zeros(ACTION_SIZE))
    assert obs.shape == (OBS_SIZE,)
    assert not terminated
    assert abs(reward - 1.0) < 0.1  # healthy_reward=1 dominates near-zero velocity/action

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

def test_reimporting_biped_env_does_not_raise():
    import importlib
    importlib.reload(biped_env)  # must not raise on double-registration
```

(`np` is already imported at the top of this file from Task 2.)

- [ ] **Step 2: Run test to verify it fails**

Run: `cd pytorch/biped && python -m pytest test_biped_env.py -v`
Expected: FAIL — `ImportError`/`AttributeError`, `BipedEnv` and the registration don't exist yet (the first two tests from Task 2 still pass).

- [ ] **Step 3: Implement `BipedEnv` in `biped_env.py`**

Structure, mirroring `walker2d_v5.py` (already traced this session):

- `__init__(self, **kwargs)`: resolve `model_path` as `os.path.join(os.path.dirname(__file__), "..", "..", "simple_biped", "simple_biped_stable.xml")`; build `observation_space = Box(-np.inf, np.inf, (OBS_SIZE,), np.float64)`; call `super().__init__(model_path, FRAME_SKIP, observation_space=observation_space, **kwargs)`.
- `_get_obs(self)`: `np.concatenate([self.data.qpos.flat[2:], np.clip(self.data.qvel.flat, -10, 10)])` — drops `x, y` (first 2 of `qpos`), keeps `z` + quaternion(4) + 4 joint angles = 9, plus clipped `qvel` (10) = 19.
- `is_healthy` (property): `z = self.data.qpos[2]`; `min_z, max_z = HEALTHY_Z_RANGE`; `healthy_z = min_z < z < max_z`; `tilt = tilt_from_quat(self.data.qpos[3:7])`; `healthy_tilt = tilt < TILT_LIMIT`; return `healthy_z and healthy_tilt`.
- `reset_model(self)`: same uniform-noise pattern as `walker2d_v5.py`'s own `reset_model` (`±RESET_NOISE_SCALE` added to `init_qpos`/`init_qvel`, then `set_state`).
- `step(self, action)`: `x_position_before = self.data.qpos[0]`; `self.do_simulation(action, self.frame_skip)`; `x_position_after = self.data.qpos[0]`; `x_velocity = (x_position_after - x_position_before) / self.dt`; `forward_reward = FORWARD_REWARD_WEIGHT * x_velocity`; `healthy_reward = HEALTHY_REWARD if self.is_healthy else 0.0`; `ctrl_cost = CTRL_COST_WEIGHT * np.sum(np.square(action))`; `reward = forward_reward + healthy_reward - ctrl_cost`; `terminated = not self.is_healthy`; return `self._get_obs(), reward, terminated, False, info`.
- Module level, after the class: `if ENV_ID not in gym.envs.registry: gym.register(id=ENV_ID, entry_point=f"{__name__}:BipedEnv", max_episode_steps=MAX_EPISODE_STEPS)` — the existence check is what makes Step-1's reload test safe.

- [ ] **Step 4: Run test to verify it passes**

Run: `cd pytorch/biped && python -m pytest test_biped_env.py -v`
Expected: PASS (all tests in the file)

- [ ] **Step 5: Commit**

```bash
git add pytorch/biped/biped_env.py pytorch/biped/test_biped_env.py
git commit -m "feat(biped): implement BipedEnv observation, reward, and tilt-based termination"
```

---

### Task 4: Wire `worker.py` / `train.py` for end-to-end training

**Files:**
- Create: `pytorch/biped/worker.py` (copy of `pytorch/mujoco/worker.py` + one new `import biped_env` line)
- Create: `pytorch/biped/train.py` (verbatim copy of `pytorch/mujoco/train.py`)
- Test: `pytorch/biped/test_worker_wiring.py`

**Interfaces:**
- Consumes: `BipedEnv`/registration (Task 3); `GaussianACNetwork` (Task 1); constants (Task 1).
- Produces: a `worker()` entry point with the same signature as `pytorch/mujoco/worker.py`'s (`rank, global_model, optimizer, counter, counter_lock, stop_flag, initial_lr, max_global_time_step, start_time`), now driving `BipedEnv` instead of `Walker2d-v5`.

- [ ] **Step 1: Write the failing tests**

```python
# pytorch/biped/test_worker_wiring.py
import sys
import numpy as np
import torch
import gymnasium as gym

def test_worker_import_registers_env_as_side_effect():
    import worker  # noqa: F401
    assert 'biped_env' in sys.modules

def test_anneal_learning_rate_linear_decay():
    from worker import anneal_learning_rate
    opt = torch.optim.SGD([torch.nn.Parameter(torch.zeros(1))], lr=1.0)
    anneal_learning_rate(opt, initial_lr=1.0, global_t=50, max_global_time_step=100)
    assert abs(opt.param_groups[0]['lr'] - 0.5) < 1e-9

def test_train_module_imports_cleanly():
    import train  # noqa: F401 -- only defines functions/behind __main__ guard

def test_env_and_network_shapes_agree_end_to_end():
    from constants import ENV_ID, OBS_SIZE, ACTION_SIZE, HIDDEN_SIZE
    from model import GaussianACNetwork
    env = gym.make(ENV_ID)
    obs, _ = env.reset(seed=0)
    net = GaussianACNetwork(OBS_SIZE, ACTION_SIZE, HIDDEN_SIZE)
    obs_t = torch.from_numpy(obs).float().unsqueeze(0)
    mean, std, v = net(obs_t)
    assert mean.shape == (1, ACTION_SIZE)
    action = np.clip(mean[0].detach().numpy(), env.action_space.low, env.action_space.high)
    obs, reward, terminated, truncated, info = env.step(action)
    assert obs.shape == (OBS_SIZE,)
    env.close()
```

- [ ] **Step 2: Run test to verify it fails**

Run: `cd pytorch/biped && python -m pytest test_worker_wiring.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'worker'` (and `'train'`).

- [ ] **Step 3: Create the files**

Copy `pytorch/mujoco/worker.py` to `pytorch/biped/worker.py`, adding one new line, `import biped_env`, directly above the existing `env = gym.make(ENV_ID, ...)` line (registration side effect — no other change). Copy `pytorch/mujoco/train.py` to `pytorch/biped/train.py` unchanged — it only depends on the already-ported `constants`/`model`/`shared_optim`/`worker` modules.

- [ ] **Step 4: Run test to verify it passes**

Run: `cd pytorch/biped && python -m pytest test_worker_wiring.py -v`
Expected: PASS (4 passed)

- [ ] **Step 5: Commit**

```bash
git add pytorch/biped/worker.py pytorch/biped/train.py pytorch/biped/test_worker_wiring.py
git commit -m "feat(biped): wire worker.py/train.py to the registered BipedEnv"
```

---

## Self-Review Notes

- **Spec coverage:** every §-numbered item in the design doc (physical model — pre-existing, not re-touched; episode/reward params; termination; observation/action space; reward formula) has a corresponding Global Constraint and/or task. File layout, registration, and model-path decisions from the spec's Approaches section are each a Global Constraint here.
- **Review Focus:** all 5 items have a named test in Task 3.
- **Type/name consistency:** `tilt_from_quat`, `rotate_vector_by_quat`, `BipedEnv`, `ENV_ID`, `OBS_SIZE`, `ACTION_SIZE` are used identically across Tasks 2-4.
- **Open item carried from the spec:** §3's single-vs-two-angle termination switch — this plan implements the single `tilt_from_quat` approach as already decided; if that gets overturned, only Task 3's `is_healthy` property and its boundary tests change.
