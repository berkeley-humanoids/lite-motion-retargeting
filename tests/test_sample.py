"""The human sampled at fractional source frames: exact at the source frames and smooth between them."""

import numpy as np
from scipy.spatial.transform import Rotation

from lite_motion_retargeting.human import Human, sample, wxyz

FPS_SOURCE = 30.0
OFFSETS = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 0.5], [0.0, 0.3, 0.0]])
PARENTS = np.array([-1, 0, 1])


def pose(t: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
  """Return the world rotations and positions of a three-joint chain whose joints and root accelerate."""
  local = [
    Rotation.from_rotvec(np.outer(0.8 * t + 1.5 * t**2, [0.0, 0.0, 1.0])),
    Rotation.from_rotvec(np.outer(2.0 * t**2, [1.0, 0.0, 0.0])),
    Rotation.from_rotvec(np.outer(-3.0 * t + t**2, [0.0, 1.0, 0.0])),
  ]
  root = np.stack([0.5 * t, 2.0 * t**2, 0.9 + 0.0 * t], axis=1)
  world, pos = [local[0]], [root]
  for joint in (1, 2):
    pos.append(pos[-1] + world[-1].apply(OFFSETS[joint]))
    world.append(world[-1] * local[joint])
  return np.stack([w.as_matrix() for w in world], axis=1), np.stack(pos, axis=1)


def chain(frames: int) -> Human:
  rotation, pos = pose(np.arange(frames) / FPS_SOURCE)
  return Human(
    skeleton="test",
    names=["root", "spine", "arm"],
    parents=PARENTS,
    rest_pos=np.cumsum(OFFSETS, axis=0),
    rest_quat=np.tile([1.0, 0.0, 0.0, 0.0], (3, 1)),
    fps=FPS_SOURCE,
    pos=pos.astype(np.float32),
    quat=wxyz(rotation).astype(np.float32),
    filled=np.zeros(frames, dtype=bool),
  )


def test_sample_is_the_source_at_its_frames():
  human = chain(61)
  frames = np.arange(5.0, 41.0)
  rotation, pos = sample(human, 5, 41, frames, [2, 0])
  np.testing.assert_allclose(pos, human.pos[5:41][:, [2, 0]], atol=1e-6)
  np.testing.assert_allclose(wxyz(rotation), human.quat[5:41][:, [2, 0]], atol=1e-6)


def test_sample_follows_accelerating_joints_between_frames():
  human = chain(61)
  frames = np.linspace(10.0, 50.0, 97)
  rotation, pos = sample(human, 0, 61, frames, [0, 1, 2])
  truth_rotation, truth_pos = pose(frames / FPS_SOURCE)
  # Linear interpolation of the positions is 3 mm off.
  assert np.abs(pos - truth_pos).max() < 1e-5
  angle = Rotation.from_matrix((np.swapaxes(rotation, -1, -2) @ truth_rotation).reshape(-1, 3, 3)).magnitude()
  assert angle.max() < 1e-5
  bones = np.linalg.norm(np.diff(pos, axis=1), axis=-1)
  np.testing.assert_allclose(bones, np.broadcast_to([0.5, 0.3], bones.shape), atol=1e-6)

