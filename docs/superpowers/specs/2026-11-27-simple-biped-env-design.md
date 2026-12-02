# Simple Biped A3C Environment — Design Doc

## Intent and why

The project's A3C continuous-control pipeline (`pytorch/mujoco/`) currently trains
against Gymnasium's `Walker2d-v5`. The goal is to replace that stand-in with the
user's own 3D-printed biped robot (`simple_biped/simple_biped_stable.xml`), so the
same A3C algorithm trains a policy for hardware the user actually owns, instead of
a generic benchmark robot.

Near-term target: **standing**, not walking. Proving the pipeline (physics, reward,
termination, observation/action wiring) holds a stable balance is the first
milestone; forward locomotion is explicitly deferred.

## Goals

- Swap the training environment from `Walker2d-v5` to the custom biped with minimal
  disruption to the existing, working A3C code (`model.py`, `shared_optim.py`,
  `train.py`, `worker.py`).
- Ground every numeric parameter in verified facts: either read from the actual
  Gymnasium source, measured from the loaded MuJoCo model, or numerically checked
  — never guessed.
- Keep the new environment self-contained and swappable, so Walker2d-v5 training
  remains runnable unmodified.

## Non-goals

- Walking / forward locomotion reward shaping (the `forward_reward_weight` term
  exists in the formula below for parity with Walker2d-v5, but is expected to stay
  near-inert while the task is standing).
- Correcting the 4 `<!-- TODO pos -->` placeholder joint positions in the XML
  against real hardware measurements — user has confirmed training against the
  current estimates is fine for now; real measurements are a later, separate task.
- Any change to the A3C algorithm itself, network architecture, or the Atari/Pong
  pipeline.

## Anti-goals

- Silently reusing Walker2d-v5 assumptions that don't hold for this robot (e.g. its
  pitch-only, planar termination check — this biped is a free-standing 3D body, not
  constrained to a plane).

## Constraints

- The robot's physical/contact tuning (density, friction, armature, damping,
  actuator `forcerange`) is already fixed in `simple_biped_stable.xml` and verified
  stable (qvel stays ~0.2 over 60 steps vs. exploding to ~1.2e6 without it) — not
  renegotiated here.
- `timestep=0.002` and `integrator=Euler` are left untouched: proven stable against
  this model's contact behavior; frame_skip is the only ratio being tuned on top of
  that.
- `worker.py` constructs its environment via `gym.make(ENV_ID, ...)` — any new env
  must be reachable through that same call, not a special-cased constructor.

## Approaches

**How the custom robot plugs into Gymnasium:**

1. **Subclass `gymnasium.envs.mujoco.MujocoEnv`, mirroring `Walker2dEnv` structure**
   (recommended). We already traced `walker2d_v5.py` and `mujoco_env.py` end to end
   this session — `do_simulation`, `frame_skip`, rendering, and the base reset/step
   contract are all provided; the new class only needs to define
   `observation_space`, `_get_obs`, `reset_model`, and `step` (reward + termination).
   `worker.py` needs zero changes beyond `ENV_ID`.
2. **Hand-roll a bare `mujoco` Python-binding loop, no Gymnasium.** Rejected — we'd
   be re-deriving frame-skip, rendering, and the step/reset contract that
   `MujocoEnv` already gives for free, for no benefit; `worker.py` would also need
   rewriting to a different env interface.
3. **Subclass `Walker2dEnv` itself and override just the XML path.** Rejected —
   `Walker2dEnv`'s own code bakes in planar assumptions (pitch-only healthy check,
   `exclude_current_positions_from_observation` dropping only `x`) that don't hold
   for this free-standing 3D biped; fighting those assumptions is messier than
   writing a small class fresh against the same base (`MujocoEnv`).

**File layout:**

1. **New sibling folder `pytorch/biped/`, self-contained like `pytorch/mujoco/`**
   (recommended). Matches this project's own established convention — the comment
   already in `pytorch/mujoco/constants.py` explains that folder duplicates
   `../constants.py` on purpose so it's independently importable. Keeps Walker2d-v5
   training runnable unmodified, side by side with biped training.
2. **Repurpose `pytorch/mujoco/` in place.** Rejected — destroys the ability to run
   or compare against Walker2d-v5 training, and breaks the project's own
   self-contained-per-env-family pattern.

**Env registration:**

1. **`gymnasium.register(...)` as an import-time side effect in the new env module**
   (recommended) — the same pattern Gymnasium's own built-in envs use. `worker.py`
   only needs `import biped_env` before its existing `gym.make(ENV_ID, ...)` call;
   `ENV_ID` just becomes the new registered id in `constants.py`. This also gets the
   standard `TimeLimit` wrapper (`max_episode_steps`) for free.
2. **Direct instantiation, bypassing `gym.make`.** Rejected — would require
   rewriting `worker.py`'s env-construction line and loses the `TimeLimit` wrapper,
   for no corresponding benefit.

**Model XML location:**

1. **Reference `simple_biped/simple_biped_stable.xml` in place** (recommended,
   resolved relative to the new env module's own file path, the same way
   Gymnasium's built-ins locate their own `assets/*.xml`) — avoids duplicating or
   drifting from the single, already-tuned source of truth for the robot model.
2. **Copy the XML + meshes into `pytorch/biped/assets/`.** Rejected — introduces a
   second copy that can silently drift from the one actually used for any other
   (non-RL) work against this robot.

## Decided parameters

### 1. Physical model (`simple_biped/simple_biped_stable.xml`) — already written and verified

| Parameter | Value | Basis |
|---|---|---|
| Gravity | `0 0 -9.81` | explicit `<option>` |
| Friction | `0.7 0.1 0.1` | matches Walker2d-v5's foot-ground tuning |
| Density (legs + base) | `1240 kg/m³` | PLA filament spec |
| Density (`electronics` body) | `1000 kg/m³` (unscaled) | placeholder PCB/battery mass, not a printed part |
| `inertiafromgeom` | `auto` | explicit, no behavior change |
| Actuator `forcerange` | `±1.0 N·m` | ~10 kgf·cm standard digital servo stall torque |
| Actuator `gear` | `1` | servo torque spec is already output-shaft rating |
| Actuator `forcelimited` | auto → `True` | verified by loading the model |
| `timestep` | `0.002` (unchanged) | proven stable against this model's contact issues |
| `integrator` | `Euler` (unchanged) | same reason |
| Total mass | `0.548 kg` | verified via `mujoco` load |
| Camera | `trackcom`, `pos="0 -0.5 -0.04"` | scaled from Walker2d-v5's own track camera; verified via offscreen render |
| 4× hip/knee joint `pos` | current estimates, unresolved `<!-- TODO -->` | **user confirmed**: fine to train against as-is; real hardware measurement is later, out of scope here |

### 2. Episode / reward parameters

| Parameter | Value | Note |
|---|---|---|
| `frame_skip` | `4` | 125 Hz control rate at `timestep=0.002` |
| `healthy_z_range` | `(-0.1, 0.1)` m | base sits at world z=0 at reset (verified) |
| `terminate_when_unhealthy` | `True` | ends episode if z or tilt goes out of range |
| `exclude_current_positions_from_observation` | `True` | drops x, y (not just x — this robot isn't planar) |
| `ctrl_cost_weight` | `1e-3` | Walker2d-v5 default |
| `reset_noise_scale` | `5e-3` | Walker2d-v5 default; uniform noise added to every qpos/qvel at reset |
| `healthy_reward` | `1` | Walker2d-v5 default, per-step alive bonus |
| `forward_reward_weight` | `2` | Walker2d-v5 default; inert while standing is the task, load-bearing once walking is |
| `max_episode_steps` | `1500` | |
| Near-term goal | **Standing**, not walking | |

### 3. Termination — tilt check (supersedes a separate pitch/roll check)

The original plan was to derive pitch and roll separately from `g_body` (via
`atan2`) and check each against `±50°` (`±0.873` rad). Numerical verification this
session found that doesn't decompose cleanly once both pitch and roll are nonzero
at once (rotation composition is order-dependent) — a combined 30°+30° tilt
recovered as pitch≈25.7°, not 30°, which would make the termination check
inconsistent with the actual tilt.

**Decided instead:** a single, order-independent tilt angle,
`tilt = arccos(-g_body.z)`, checked against the same `0.873` rad (`50°`) bound.
This is exact and yaw-invariant (confirmed numerically against MuJoCo's own
`mju_rotVecQuat`), and is derived from a dot product (angle between the body's own
z-axis and world vertical), not a decomposition — there's no axis-order assumption
to break. The `±50°` bound itself was already explicitly confirmed; only the
computation method changed, from two separate checks to one. **Flagging for final
one-line confirmation before this is implemented**, since the switch from
two-angle to one-angle wasn't itself given an explicit yes/no the way the bound was.

### 4. Observation & action space

Per the user's explicit decision to keep the raw quaternion (not the gravity-projected
`g_body`) in the observation:

| | size | contents |
|---|---|---|
| **Observation** | `19` | `z` (1) + raw orientation quaternion (4, `qpos[3:7]`) + 4 joint angles + base linear velocity (3) + base angular velocity (3) + 4 joint velocities |
| **Action** | `4` | target angle for `hip_left`, `knee_left`, `hip_right`, `knee_right` (written to `ctrl` on the `<position>` PD actuators) |

(`g_body` is still computed internally for the termination check above — it's just
not part of what the policy network sees.)

### 5. Reward formula — confirmed

```
reward = healthy_reward − ctrl_cost_weight · ‖action‖² + forward_reward_weight · forward_velocity
```

Same structure as Walker2d-v5. Since the near-term goal is standing, `forward_velocity`
should stay near 0 most of the time, so in practice this reward is "alive bonus minus
a penalty for jerky actuation" for now — the forward term becomes load-bearing once
the task moves to walking.

## What's left to the builder

- Exact file contents of `pytorch/biped/biped_env.py` (the `MujocoEnv` subclass),
  `constants.py` (`ENV_ID`, `OBS_SIZE=19`, `ACTION_SIZE=4`, new `CHECKPOINT_DIR`/
  `LOG_DIR`), and the one-line `import biped_env` + `ENV_ID` change needed in a
  copied `worker.py`.
- `model.py` and `shared_optim.py` are environment-agnostic (generic
  `GaussianACNetwork` / RMSProp) — copy as-is into `pytorch/biped/` per the
  self-contained-folder convention, no logic changes expected.
- The exact `gymnasium.register(id=..., entry_point=..., max_episode_steps=1500)`
  call and what id string to use.
- Implementation of `_get_obs`, `reset_model` (noise application), and `step`
  (reward computation + both termination conditions: z-range and tilt) following
  the parameter tables above.
