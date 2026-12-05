import numpy as np

import cctv


def test_tile_grid_places_each_worker_in_its_own_cell():
  h, w = 4, 6
  frames = [np.full((h, w, 3), rank, dtype=np.uint8) for rank in range(8)]
  grid = cctv.tile_grid(frames, cols=4)
  assert grid.shape == (2 * h, 4 * w, 3)
  for rank in range(8):
    r, c = divmod(rank, 4)
    cell = grid[r * h:(r + 1) * h, c * w:(c + 1) * w]
    assert (cell == rank).all()


def test_tile_grid_pads_an_incomplete_last_row_with_black():
  frames = [np.full((2, 2, 3), 9, dtype=np.uint8) for _ in range(3)]
  grid = cctv.tile_grid(frames, cols=2)
  assert grid.shape == (4, 4, 3)
  assert (grid[2:4, 2:4] == 0).all()


def test_a_frame_written_by_a_worker_is_read_back_unchanged():
  wall = cctv.FrameWall(n=3, height=4, width=5)
  frame = np.random.randint(0, 256, size=(4, 5, 3), dtype=np.uint8)
  wall.write(1, frame)
  assert (wall.read(1) == frame).all()
  assert (wall.read(0) == 0).all()
  assert (wall.read(2) == 0).all()
