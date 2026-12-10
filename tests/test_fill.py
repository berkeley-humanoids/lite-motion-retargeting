"""The jump fill removes a flip pair, marks it filled, and moves the bodies below with it."""

import numpy as np
from scipy.spatial.transform import Rotation

from lite_motion_retargeting.human import Human, matrices, wxyz
from lite_motion_retargeting.spans import fill_jumps, jump_frames

FPS = 120.0
OFFSET = np.array([0.3, 0.0, 0.0])


def chain(arm: np.ndarray) -> Human:
  """Return a root, an arm on the root and a hand on the arm, from the (T, 3, 3) world rotations of the arm."""
  frames = len(arm)
  pos = np.zeros((frames, 3, 3))
  pos[:, 1] = [0.0, 0.0, 1.0]
  pos[:, 2] = pos[:, 1] + arm @ OFFSET
  quat = np.tile(np.array([1.0, 0.0, 0.0, 0.0]), (frames, 3, 1))
  quat[:, 1] = wxyz(arm)
  quat[:, 2] = wxyz(arm)
  return Human(
    skeleton="lafan1",
    names=["root", "arm", "hand"],
    parents=np.array([-1, 0, 1]),
    rest_pos=pos[0],
    rest_quat=quat[0],
    fps=FPS,
    pos=pos,
    quat=quat,
    filled=np.zeros(frames, dtype=bool),
  )


def test_fill_removes_a_flip_pair():
  frames = 240
  arm = Rotation.from_euler("z", np.arange(frames)[:, None] / FPS).as_matrix()
  flip = slice(100, 115)
  arm[flip] = Rotation.from_euler("x", 160, degrees=True).as_matrix() @ arm[flip]
  source = chain(arm)
  assert jump_frames(source.quat, FPS).any()

  human = fill_jumps(source)
  assert not jump_frames(human.quat, FPS).any()
  assert human.filled[flip].all() and human.filled.sum() < 0.5 * FPS
  np.testing.assert_array_equal(human.quat[~human.filled], source.quat[~human.filled])
  np.testing.assert_array_equal(human.pos[~human.filled], source.pos[~human.filled])
  # The hand keeps its offset in the frame of the arm.
  offset = np.einsum("tji,tj->ti", matrices(human.quat[:, 1]), human.pos[:, 2] - human.pos[:, 1])
  np.testing.assert_allclose(offset, np.tile(OFFSET, (frames, 1)), atol=1e-9)
