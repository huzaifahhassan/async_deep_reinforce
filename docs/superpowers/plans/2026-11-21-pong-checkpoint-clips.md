# Pong Checkpoint Clips Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Every time `pytorch/train.py` checkpoints the Pong A3C model, also record a short gameplay clip of that checkpoint's policy, so the user can later watch how play evolved over the course of training.

**Architecture:** A new `pytorch/record_clip.py` module plays a given model through a fixed number of Pong decision-steps in a fresh, headless `GameState`, writing ALE's raw RGB screen to an upscaled mp4 via `cv2.VideoWriter`. `pytorch/train.py` is refactored so the existing checkpoint-save closure becomes a module-level function that saves the `.pt` checkpoint and then calls `record_clip` with a freshly-loaded copy of the just-saved weights, writing to a parallel `clips_pytorch/` folder. The same function also fires once immediately on a truly fresh start (no checkpoint found) to capture a step-0 "random policy" baseline, before any worker touches the shared model.

**Tech Stack:** PyTorch (`torch.multiprocessing`), `ale_py` (Arcade Learning Environment), OpenCV (`cv2.VideoWriter`/`cv2.VideoCapture`) — all already project dependencies.

**Spec:** Agreed inline in conversation (small change, no separate design doc): bump `PARALLEL_SIZE` 8→12 and `SAVE_INTERVAL_SEC` 300→1800 (30 min) in `pytorch/constants.py`; add a 15-second gameplay clip alongside every checkpoint (including an immediate step-0 baseline clip on a fresh start); clips and checkpoints share a step number so they're easy to pair up.

## Global Constraints

- `PARALLEL_SIZE = 12` (pytorch/constants.py) — matches the user's 14-core machine.
- `SAVE_INTERVAL_SEC = 1800` (pytorch/constants.py) — 30 minutes, not 1 hour.
- `CLIP_SECONDS = 15`, `CLIP_FPS = 15` (= 60 Hz ALE / `frame_skip=4`) — clip must contain exactly `CLIP_SECONDS * CLIP_FPS = 225` frames so playback duration matches 15 real Pong-seconds.
- `CLIP_DIR = 'clips_pytorch'`, `CLIP_SCALE = 3` — clips live in their own folder, upscaled 3x (native ALE frame is 160x210).
- Clip filenames: `clip_<HHh><MMm>_step<global_t>.mp4` (zero-padded hours/minutes) so they sort chronologically.
- Action selection in clips reuses `display.py`'s existing stochastic sampling (`np.random.choice` over the policy), not greedy argmax.
- A step-0 baseline clip (random-init policy) is recorded only on a fresh start (no checkpoint found) — never on resume.
- Scope is Pong only (`pytorch/`); `pytorch/mujoco/` is untouched by this plan.

## Review Focus

- Resuming from an existing checkpoint must not re-trigger the step-0 baseline clip or overwrite it with an already-trained policy under a misleading name.
- The LSTM network variant (`USE_LSTM=True`) must reset its recurrent hidden state at episode boundaries during clip recording, same as `display.py`, so memory doesn't leak across episodes within one clip.
- `CHECKPOINT_DIR` and `CLIP_DIR` must be created on demand — a fresh checkout has neither directory yet.
- The written clip's frame count must be exactly `CLIP_SECONDS * CLIP_FPS`, not approximate, so "15 seconds" is accurate.
- Clip filenames must zero-pad hours/minutes so lexicographic sort order matches training order (e.g. `clip_00h30m_...` before `clip_01h00m_...`, not `clip_1h...` sorting before `clip_30m...` under naive string comparisons).

---

## Task 1: Clip recording module

**Files:**
- Modify: `pytorch/constants.py`
- Create: `pytorch/record_clip.py`
- Test: `pytorch/test_record_clip.py`

**Interfaces:**
- Consumes: `GameState` (pytorch/game_state.py, unchanged), `GameACFFNetwork`/`GameACLSTMNetwork.run_policy(s_t) -> pi` and `.reset_state()` (pytorch/model.py, unchanged), `ACTION_SIZE`, `CLIP_SECONDS`, `CLIP_FPS`, `CLIP_SCALE` (pytorch/constants.py).
- Produces: `record_clip(model: nn.Module, out_path: str, use_lstm: bool, rand_seed: int = 0) -> None` — plays `model` for `CLIP_SECONDS * CLIP_FPS` decision-steps and writes the result to `out_path` (creating parent directories as needed). Task 2 calls this directly.

- [ ] **Step 1: Add the new constants to `pytorch/constants.py`**

  Change `PARALLEL_SIZE = 8` to `PARALLEL_SIZE = 12`. Change `SAVE_INTERVAL_SEC = 300` to `SAVE_INTERVAL_SEC = 1800`. Add, near `CHECKPOINT_DIR`/`LOG_DIR`:
  ```python
  CLIP_DIR = 'clips_pytorch'
  CLIP_SECONDS = 15
  CLIP_FPS = 15  # ALE runs at 60Hz; frame_skip=4 -> 15 decision-steps/sec of real game time
  CLIP_SCALE = 3  # upscale factor; native ALE frame is 160x210
  ```

- [ ] **Step 2: Write the failing test for `record_clip`**

  ```python
  # pytorch/test_record_clip.py
  import os
  import tempfile
  import unittest

  import cv2

  from constants import ACTION_SIZE, CLIP_FPS, CLIP_SECONDS
  from model import GameACFFNetwork, GameACLSTMNetwork
  from record_clip import record_clip


  class TestRecordClip(unittest.TestCase):

    def test_writes_expected_frame_count_and_creates_parent_dir(self):
      model = GameACFFNetwork(ACTION_SIZE)
      model.eval()
      with tempfile.TemporaryDirectory() as tmp:
        out_path = os.path.join(tmp, "nested", "clip.mp4")
        record_clip(model, out_path, use_lstm=False)

        self.assertTrue(os.path.exists(out_path))
        cap = cv2.VideoCapture(out_path)
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        cap.release()
        self.assertEqual(frame_count, CLIP_SECONDS * CLIP_FPS)

    def test_lstm_model_resets_state_and_does_not_crash(self):
      model = GameACLSTMNetwork(ACTION_SIZE)
      model.eval()
      with tempfile.TemporaryDirectory() as tmp:
        out_path = os.path.join(tmp, "clip.mp4")
        record_clip(model, out_path, use_lstm=True)
        self.assertTrue(os.path.exists(out_path))


  if __name__ == '__main__':
    unittest.main()
  ```

- [ ] **Step 3: Run the test to verify it fails**

  Run: `python -m pytest pytorch/test_record_clip.py -v` (from repo root, or `python -m unittest test_record_clip` from `pytorch/`)
  Expected: FAIL with `ModuleNotFoundError: No module named 'record_clip'`

- [ ] **Step 4: Implement `record_clip` in `pytorch/record_clip.py`**

  ```python
  import os

  import cv2
  import numpy as np
  import torch

  from constants import CLIP_FPS, CLIP_SCALE, CLIP_SECONDS
  from game_state import GameState


  def choose_action(pi_values):
    return np.random.choice(len(pi_values), p=pi_values)


  def record_clip(model, out_path, use_lstm, rand_seed=0):
    """Plays `model` through CLIP_SECONDS of Pong and writes the result to
    out_path. `model` must already hold the weights to show."""
  ```

  Body follows the same step shape as `display.py`'s loop (`run_policy` -> sample action -> `process` -> reset-or-update), with one addition: capture `game_state.ale.getScreenRGB()` right after `game_state.process(action)` each step (so the captured frame reflects that step's consequence, matching `s_t1`), convert RGB→BGR with `cv2.cvtColor`, upscale by `CLIP_SCALE` with `cv2.resize(..., interpolation=cv2.INTER_NEAREST)`, and write it via a `cv2.VideoWriter` (fourcc `"mp4v"`, fps `CLIP_FPS`, frame size taken from the captured frame's actual shape) lazily constructed on the first frame. Create `os.path.dirname(out_path)` with `os.makedirs` if it doesn't exist, before the loop. Loop for `CLIP_SECONDS * CLIP_FPS` steps. Call `model.reset_state()` before the loop and again whenever `game_state.terminal` is true, but only `if use_lstm` (mirrors `display.py`). Call `writer.release()` after the loop.

- [ ] **Step 5: Run the test to verify it passes**

  Run: `python -m pytest pytorch/test_record_clip.py -v`
  Expected: PASS (2 tests)

- [ ] **Step 6: Commit**

  ```bash
  git add pytorch/constants.py pytorch/record_clip.py pytorch/test_record_clip.py
  git commit -m "Add Pong gameplay clip recording"
  ```

## Task 2: Wire checkpoint+clip saving into train.py

**Files:**
- Modify: `pytorch/train.py`
- Test: `pytorch/test_train_checkpoint_clip.py`

**Interfaces:**
- Consumes: `record_clip(model, out_path, use_lstm, rand_seed=0)` (Task 1), `CLIP_DIR`, `CLIP_SECONDS` (pytorch/constants.py), existing `_checkpoint_path(global_t)` / `_find_latest_checkpoint()` (pytorch/train.py, unchanged).
- Produces: `_clip_path(global_t: int, elapsed_sec: float) -> str`, `_save_checkpoint_and_clip(global_model, optimizer, global_t: int, wall_t: float, use_lstm: bool) -> None`, `_maybe_record_baseline(checkpoint_path, global_model, optimizer, use_lstm: bool) -> None` — all module-level in `pytorch/train.py`, callable directly in tests without spawning any worker process.

- [ ] **Step 1: Write the failing tests**

  ```python
  # pytorch/test_train_checkpoint_clip.py
  import os
  import tempfile
  import unittest

  import torch

  import train
  from constants import ACTION_SIZE, CLIP_DIR
  from model import GameACFFNetwork


  class TestClipPath(unittest.TestCase):

    def test_zero_pads_hours_and_minutes(self):
      self.assertEqual(
        train._clip_path(123456, 0),
        os.path.join(CLIP_DIR, "clip_00h00m_step123456.mp4"))
      self.assertEqual(
        train._clip_path(0, 1800),
        os.path.join(CLIP_DIR, "clip_00h30m_step0.mp4"))
      self.assertEqual(
        train._clip_path(99, 5400),
        os.path.join(CLIP_DIR, "clip_01h30m_step99.mp4"))


  class TestSaveCheckpointAndClip(unittest.TestCase):

    def test_creates_checkpoint_and_clip_files(self):
      orig_ckpt_dir, orig_clip_dir = train.CHECKPOINT_DIR, train.CLIP_DIR
      self.addCleanup(lambda: setattr(train, 'CHECKPOINT_DIR', orig_ckpt_dir))
      self.addCleanup(lambda: setattr(train, 'CLIP_DIR', orig_clip_dir))

      with tempfile.TemporaryDirectory() as tmp:
        train.CHECKPOINT_DIR = os.path.join(tmp, "ckpt")
        train.CLIP_DIR = os.path.join(tmp, "clips")

        model = GameACFFNetwork(ACTION_SIZE)
        optimizer = torch.optim.RMSprop(model.parameters())

        train._save_checkpoint_and_clip(model, optimizer, 0, 0.0, use_lstm=False)

        self.assertTrue(os.path.exists(
          os.path.join(train.CHECKPOINT_DIR, "checkpoint-0.pt")))
        self.assertTrue(os.path.exists(
          os.path.join(train.CLIP_DIR, "clip_00h00m_step0.mp4")))


  class TestMaybeRecordBaseline(unittest.TestCase):

    def test_skips_when_checkpoint_path_given(self):
      orig_ckpt_dir, orig_clip_dir = train.CHECKPOINT_DIR, train.CLIP_DIR
      self.addCleanup(lambda: setattr(train, 'CHECKPOINT_DIR', orig_ckpt_dir))
      self.addCleanup(lambda: setattr(train, 'CLIP_DIR', orig_clip_dir))

      with tempfile.TemporaryDirectory() as tmp:
        train.CHECKPOINT_DIR = os.path.join(tmp, "ckpt")
        train.CLIP_DIR = os.path.join(tmp, "clips")
        model = GameACFFNetwork(ACTION_SIZE)
        optimizer = torch.optim.RMSprop(model.parameters())

        train._maybe_record_baseline("some/existing/checkpoint.pt", model, optimizer, use_lstm=False)

        self.assertFalse(os.path.exists(train.CHECKPOINT_DIR))
        self.assertFalse(os.path.exists(train.CLIP_DIR))

    def test_records_when_no_checkpoint_found(self):
      orig_ckpt_dir, orig_clip_dir = train.CHECKPOINT_DIR, train.CLIP_DIR
      self.addCleanup(lambda: setattr(train, 'CHECKPOINT_DIR', orig_ckpt_dir))
      self.addCleanup(lambda: setattr(train, 'CLIP_DIR', orig_clip_dir))

      with tempfile.TemporaryDirectory() as tmp:
        train.CHECKPOINT_DIR = os.path.join(tmp, "ckpt")
        train.CLIP_DIR = os.path.join(tmp, "clips")
        model = GameACFFNetwork(ACTION_SIZE)
        optimizer = torch.optim.RMSprop(model.parameters())

        train._maybe_record_baseline(None, model, optimizer, use_lstm=False)

        self.assertTrue(os.path.exists(
          os.path.join(train.CHECKPOINT_DIR, "checkpoint-0.pt")))
        self.assertTrue(os.path.exists(
          os.path.join(train.CLIP_DIR, "clip_00h00m_step0.mp4")))


  if __name__ == '__main__':
    unittest.main()
  ```

- [ ] **Step 2: Run the tests to verify they fail**

  Run: `python -m pytest pytorch/test_train_checkpoint_clip.py -v`
  Expected: FAIL with `AttributeError: module 'train' has no attribute '_clip_path'`

- [ ] **Step 3: Implement `_clip_path`, `_save_checkpoint_and_clip`, and `_maybe_record_baseline` in `pytorch/train.py`, and use them**

  Add imports: `from constants import (..., CLIP_DIR)` and `from record_clip import record_clip`.

  ```python
  def _clip_path(global_t, elapsed_sec):
    h, rem = divmod(int(elapsed_sec), 3600)
    m = rem // 60
    return os.path.join(CLIP_DIR, "clip_{:02d}h{:02d}m_step{}.mp4".format(h, m, global_t))


  def _save_checkpoint_and_clip(global_model, optimizer, global_t, wall_t, use_lstm):
    if not os.path.exists(CHECKPOINT_DIR):
      os.makedirs(CHECKPOINT_DIR)
    torch.save({
      "model": global_model.state_dict(),
      "optimizer": optimizer.state_dict(),
      "global_t": global_t,
      "wall_t": wall_t,
    }, _checkpoint_path(global_t))
    print("checkpoint saved at global_t={}".format(global_t))

    clip_model = (GameACLSTMNetwork if use_lstm else GameACFFNetwork)(ACTION_SIZE)
    clip_model.load_state_dict(global_model.state_dict())
    clip_model.eval()
    clip_path = _clip_path(global_t, wall_t)
    record_clip(clip_model, clip_path, use_lstm)
    print("clip saved to {}".format(clip_path))


  def _maybe_record_baseline(checkpoint_path, global_model, optimizer, use_lstm):
    if checkpoint_path:
      return
    _save_checkpoint_and_clip(global_model, optimizer, 0, 0.0, use_lstm)
  ```

  Remove the nested `save_checkpoint()` closure from `main()`. Right after the existing `if checkpoint_path: ... else: ...` block that loads or initializes `global_t`/`wall_t`, call `_maybe_record_baseline(checkpoint_path, global_model, optimizer, USE_LSTM)` — before `counter`/`processes` are created, so the baseline reflects the untouched random init and is skipped entirely on resume. Replace the two remaining `save_checkpoint()` call sites (inside the poll loop, and the final save after the loop) with `_save_checkpoint_and_clip(global_model, optimizer, counter.value, time.time() - start_time, USE_LSTM)`.

- [ ] **Step 4: Run the tests to verify they pass**

  Run: `python -m pytest pytorch/test_train_checkpoint_clip.py -v`
  Expected: PASS (2 tests)

- [ ] **Step 5: Run the full pytorch test suite**

  Run: `python -m pytest pytorch/ -v`
  Expected: all PASS (existing `test_game_state.py`, `test_shared_optim.py` unaffected)

- [ ] **Step 6: Commit**

  ```bash
  git add pytorch/train.py pytorch/test_train_checkpoint_clip.py
  git commit -m "Record a gameplay clip alongside every Pong checkpoint"
  ```
