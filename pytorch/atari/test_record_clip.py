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

  def test_raises_when_video_writer_fails_to_open(self):
    model = GameACFFNetwork(ACTION_SIZE)
    model.eval()
    with tempfile.TemporaryDirectory() as tmp:
      # a plain file where a directory is expected -- cv2.VideoWriter
      # can never open a path under it, so this reliably forces the
      # writer-failed-to-open path without depending on codec/OS specifics
      blocking_file = os.path.join(tmp, "blocked")
      open(blocking_file, "w").close()
      out_path = os.path.join(blocking_file, "clip.mp4")

      with self.assertRaises(RuntimeError):
        record_clip(model, out_path, use_lstm=False)


if __name__ == '__main__':
  unittest.main()
