# "CCTV" view of training: every worker renders a small off-screen frame
# from the robot's tracking camera into one shared block of memory, and a
# separate viewer process tiles all of them into a single window.
#
# Workers never wait on the viewer: they just overwrite their own slot.
# The viewer may sometimes show a half-updated frame, which is harmless
# for watching.
import multiprocessing as mp

import numpy as np


class FrameWall:
  """One shared RGB frame slot per worker, plus each worker's last
  episode reward for the on-screen label."""

  def __init__(self, n, height, width):
    self.n, self.height, self.width = n, height, width
    self._pixels = mp.Array('B', n * height * width * 3, lock=False)
    self._rewards = mp.Array('d', n, lock=False)

  def _slot(self, rank):
    flat = np.frombuffer(self._pixels, dtype=np.uint8)
    return flat.reshape(self.n, self.height, self.width, 3)[rank]

  def write(self, rank, frame):
    self._slot(rank)[...] = frame

  def read(self, rank):
    return self._slot(rank).copy()

  def set_reward(self, rank, reward):
    self._rewards[rank] = reward

  def reward(self, rank):
    return self._rewards[rank]


def tile_grid(frames, cols):
  """Arrange equally sized HxWx3 frames row by row into one image; empty
  cells in the last row stay black."""
  h, w, _ = frames[0].shape
  rows = -(-len(frames) // cols)
  grid = np.zeros((rows * h, cols * w, 3), dtype=np.uint8)
  for i, frame in enumerate(frames):
    r, c = divmod(i, cols)
    grid[r * h:(r + 1) * h, c * w:(c + 1) * w] = frame
  return grid


def viewer(wall, counter, stop_flag, cols, fps):
  """Show the wall until training stops or the window is closed. Closing
  the window only closes the view; training keeps running."""
  import cv2

  title = "biped8 training - all workers"
  cv2.namedWindow(title, cv2.WINDOW_NORMAL)
  # full-size grid (e.g. 4 x 640 px wide) is bigger than most screens; open
  # it scaled to fit 1800 px wide, keeping the aspect ratio. The window can
  # be resized or maximized to see every pixel.
  rows = -(-wall.n // cols)
  scale = min(1.0, 1800 / (cols * wall.width))
  cv2.resizeWindow(title, int(cols * wall.width * scale),
                   int(rows * wall.height * scale))
  delay_ms = max(1, int(1000 / fps))
  while not stop_flag.value:
    grid = tile_grid([wall.read(i) for i in range(wall.n)], cols)
    grid = np.ascontiguousarray(grid[:, :, ::-1])  # RGB -> BGR for OpenCV
    for i in range(wall.n):
      r, c = divmod(i, cols)
      font = wall.height / 500  # label size follows the tile size
      x, y = c * wall.width + 8, r * wall.height + int(36 * font)
      label = "worker {}  last ep {:.0f}".format(i, wall.reward(i))
      cv2.putText(grid, label, (x, y), cv2.FONT_HERSHEY_SIMPLEX, font,
                  (0, 0, 0), 4, cv2.LINE_AA)
      cv2.putText(grid, label, (x, y), cv2.FONT_HERSHEY_SIMPLEX, font,
                  (255, 255, 255), 2, cv2.LINE_AA)
    cv2.setWindowTitle(title, "{}  |  global step {:,}".format(title, counter.value))
    cv2.imshow(title, grid)
    cv2.waitKey(delay_ms)
    if cv2.getWindowProperty(title, cv2.WND_PROP_VISIBLE) < 1:
      break
  cv2.destroyAllWindows()
