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

  def test_checkpoint_still_saved_when_clip_recording_fails(self):
    orig_ckpt_dir = train.CHECKPOINT_DIR
    orig_record_clip = train.record_clip
    self.addCleanup(lambda: setattr(train, 'CHECKPOINT_DIR', orig_ckpt_dir))
    self.addCleanup(lambda: setattr(train, 'record_clip', orig_record_clip))

    def boom(*args, **kwargs):
      raise RuntimeError("simulated clip failure")
    train.record_clip = boom

    with tempfile.TemporaryDirectory() as tmp:
      train.CHECKPOINT_DIR = os.path.join(tmp, "ckpt")

      model = GameACFFNetwork(ACTION_SIZE)
      optimizer = torch.optim.RMSprop(model.parameters())

      # must not raise -- a broken clip recorder must never take the
      # checkpoint save (or the caller's poll loop) down with it
      train._save_checkpoint_and_clip(model, optimizer, 0, 0.0, use_lstm=False)

      self.assertTrue(os.path.exists(
        os.path.join(train.CHECKPOINT_DIR, "checkpoint-0.pt")))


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
