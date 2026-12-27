import numpy as np
from scipy.spatial.transform import Rotation

from lite_motion_retargeting.cleanup import plant_feet, smooth_poses
from lite_motion_retargeting.human import Human, matrices, wxyz
from lite_motion_retargeting.sources.omomo import SMPLX_TO_WORLD

NAMES = ["pelvis"] + [f"{side}_{joint}" for side in ("left", "right") for joint in ("hip", "knee", "ankle", "foot")]
PARENTS = np.array([-1, 0, 1, 2, 3, 0, 5, 6, 7])
LEG = np.array([[0.0, 0.0, -0.05], [0.0, 0.0, -0.40], [0.0, 0.0, -0.42], [0.12, 0.0, -0.05]])


def person(hip: float, knee: float, foot: float, height: float, frames: int = 90) -> Human:
  """Pitch the thighs up, the shins back and the feet down, in degrees, with the pelvis at `height`."""
  offsets = np.concatenate([[[0.0, 0.0, 0.0]], LEG + [[0.0, 0.1, 0.0]], LEG])
  offsets[2:5, 1] = 0.0
  offsets[5, 1] = -0.1
  rest = np.zeros((9, 3))
  for joint in range(1, 9):
    rest[joint] = rest[PARENTS[joint]] + offsets[joint]
  rest[:, 2] += 0.02 - rest[4, 2]
  world = [Rotation.identity()] + 2 * [
    Rotation.from_euler("y", angle, degrees=True) for angle in (-hip, knee - hip, foot, foot)
  ]
  pos = np.zeros((9, 3))
  pos[0, 2] = height
  for joint in range(1, 9):
    pos[joint] = pos[PARENTS[joint]] + world[PARENTS[joint]].apply(offsets[joint])
  turn = np.stack([rotation.as_matrix() @ SMPLX_TO_WORLD for rotation in world])
  return Human(
    skeleton="smplx",
    names=NAMES,
    parents=PARENTS,
    rest_pos=rest,
    rest_quat=wxyz(np.broadcast_to(SMPLX_TO_WORLD, (9, 3, 3))),
    fps=30.0,
    pos=np.tile(pos, (frames, 1, 1)),
    quat=np.tile(wxyz(turn), (frames, 1, 1)),
    filled=np.zeros(frames, dtype=bool),
  )


def chain_error(human: Human) -> float:
  """How far the joint positions are from the ones that the joint rotations give."""
  turn = matrices(human.quat) @ np.swapaxes(matrices(human.rest_quat), 1, 2)
  errors = []
  for joint in range(1, len(human.names)):
    parent = human.parents[joint]
    offset = human.rest_pos[joint] - human.rest_pos[parent]
    errors.append(human.pos[:, joint] - human.pos[:, parent] - turn[:, parent] @ offset)
  return float(np.abs(errors).max())


def test_a_planted_person_keeps_the_pose():
  human = person(20.0, 40.0, 0.0, 0.0)
  human.pos[..., 2] += human.rest_pos[4, 2] - human.pos[0, 4, 2]
  planted = plant_feet(human)
  np.testing.assert_allclose(planted.pos, human.pos, atol=1e-6)
  assert chain_error(planted) < 1e-6


def test_sunk_and_tilted_feet_land_flat_on_the_floor():
  human = person(60.0, 100.0, 8.0, 0.0)
  human.pos[..., 2] += human.rest_pos[4, 2] - human.pos[0, 4, 2] - 0.08
  planted = plant_feet(human)
  np.testing.assert_allclose(planted.pos[:, 0], human.pos[:, 0], atol=1e-6)
  for joint in (3, 4, 7, 8):
    np.testing.assert_allclose(planted.pos[:, joint, 2], human.rest_pos[joint, 2], atol=1e-6)
  assert chain_error(planted) < 1e-6


def test_a_straight_leg_brings_the_body_down():
  human = person(0.0, 0.0, 0.0, 0.0)
  human.pos[..., 2] += human.rest_pos[4, 2] - human.pos[0, 4, 2] + 0.03
  planted = plant_feet(human)
  np.testing.assert_allclose(planted.pos[:, 4, 2], human.rest_pos[4, 2], atol=1e-3)
  drop = human.pos[:, 0, 2] - planted.pos[:, 0, 2]
  assert 0.029 < drop.min() and drop.max() < 0.033
  assert chain_error(planted) < 1e-6


def test_a_raised_heel_stays_raised():
  human = person(60.0, 100.0, 45.0, 0.0)
  human.pos[..., 2] += human.rest_pos[4, 2] - human.pos[0, 4, 2] - 0.05
  planted = plant_feet(human)
  np.testing.assert_allclose(planted.pos[:, 4, 2], human.rest_pos[4, 2], atol=1e-6)
  np.testing.assert_allclose(planted.quat[:, 3], human.quat[:, 3], atol=1e-6)


def test_smoothing_takes_out_jitter_and_keeps_slow_motion():
  human = person(20.0, 40.0, 0.0, 0.9, 300)
  time = np.arange(300) / human.fps
  slow, jitter = 0.1 * np.sin(2.0 * np.pi * 0.5 * time), 0.01 * np.sin(2.0 * np.pi * 12.0 * time)
  human.pos[..., 0] += (slow + jitter)[:, None]
  human.quat[150:] *= -1.0
  smooth = smooth_poses(human, 5.0)
  expected = person(20.0, 40.0, 0.0, 0.9, 300).pos[..., 0] + slow[:, None]
  np.testing.assert_allclose(smooth.pos[30:-30, :, 0], expected[30:-30], atol=2e-4)
  assert chain_error(smooth) < 1e-9


def test_a_wandering_foot_is_steadied():
  human = person(20.0, 40.0, 0.0, 0.0, 300)
  human.pos[..., 2] += human.rest_pos[4, 2] - human.pos[0, 4, 2]
  human.pos[..., 0] += 0.004 * np.sin(2.0 * np.pi * 1.5 * np.arange(300) / human.fps)[:, None]
  planted = plant_feet(human)
  assert np.ptp(planted.pos[60:-60, 4, 0]) < 1e-3
  np.testing.assert_allclose(planted.pos[:, 0], human.pos[:, 0], atol=1e-6)
  assert chain_error(planted) < 1e-6
