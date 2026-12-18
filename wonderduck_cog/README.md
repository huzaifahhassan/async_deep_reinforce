# WonderDuck centre-of-gravity viewer

`walk_cog.py` runs WonderDuck's own walking policy (`wonderduck_rl/.../teachers/walking.onnx`) with
their BAM servo model, and draws the robot's centre of gravity live in the MuJoCo viewer:

- **red ball**: whole-robot CoG (0.78 kg); **red line / disc**: its drop and shadow on the floor
- **red trail**: the shadow's path over the last ~3 s (the side-to-side sway)
- **green outline**: support area, i.e. the soles of the feet currently on the floor
- **panel**: CoG x/y/z, the velocity command, and whether the shadow is inside the support area

Drive by **holding** keys while the viewer window has focus; let go and it stops and stands still
(the walking policy holds still at zero command):

| Hold | Does |
|---|---|
| Up / Down | walk forward (0.25 m/s) / back (0.15 m/s) |
| Left / Right | turn (0.8 rad/s) |
| `,` / `.` | side-step left / right (0.15 m/s) |
| + Shift | the policy's top speed (0.4 m/s, 0.3 m/s, 1.0 rad/s) |

End resets, Space pauses. Parts are drawn solid on a white background; press T for see-through
(the CoG ball sits inside the pelvis). Held keys are read with the Windows API (`GetAsyncKeyState`), because the
MuJoCo viewer reports key presses but not releases, so this runs on Windows only.

The coloured display meshes are ~2.9 M triangles, which made the viewer lag; the viewer simplifies
each to ~8,000 triangles with pyfqmr (border-preserving, so thin parts do not tear into spikes) (cached in `wonderduck_cog/.mesh_cache/`, about 30 s on the first run).
Only the massless, collision-free display geoms change, so physics is identical.

## Setup (once)

BAM needs Python < 3.13, so the viewer uses its own Python 3.12 env with the versions pinned in
`wonderduck_rl/uv.lock` (only what the player needs, not the training stack):

```bash
cd wonderduck_rl
uv venv --python 3.12 .venv
uv pip install --python .venv mujoco==3.10.0 onnxruntime==1.24.4 websockets==15.0.1 numpy==2.4.1 colorama onnx pillow trimesh pyfqmr
uv pip install --python .venv torch==2.9.1 --index-url https://download.pytorch.org/whl/cpu
uv pip install --python .venv --no-deps "better-actuator-models @ git+https://github.com/Rhoban/bam.git@62bd8ce12154340be97e06f7f41a0ca8f116d967"
```

On Windows with `core.autocrlf=true`, git checks the servo calibration out with CRLF line endings
and the player rejects it (`requires the user-selected 013/004 calibration`). Restore the
committed bytes:

```bash
F=wonderduck_rl/src/mjlab_microduck/wonderduck/robot/wonderduck/mujoco/actuators/wonderduck.json
git show HEAD:$F > $F   # sha256 must be dc24ebc6...
```

## Run (from the repo root)

```bash
wonderduck_rl/.venv/Scripts/python.exe wonderduck_cog/walk_cog.py                 # walking.onnx
wonderduck_rl/.venv/Scripts/python.exe wonderduck_cog/walk_cog.py other.onnx      # another policy
wonderduck_rl/.venv/Scripts/python.exe wonderduck_cog/walk_cog.py --snapshot w.png  # headless check
```

`--seconds N` closes the window after N s and prints the real-time factor, frame rate and final CoG;
add `--auto-walk` to walk forward at 0.2 m/s instead of reading the keyboard. `--snapshot` walks forward at 0.2 m/s for 3 s, saves two frames and prints how often the CoG shadow
was inside the support area (about 10% of control steps: the duck walks dynamically, falling from
foot to foot). `--collision-look` shows the plain collision meshes instead of the coloured ones.

Each run picks a random 15-25 ms servo delay (their domain randomisation), so runs differ slightly.
