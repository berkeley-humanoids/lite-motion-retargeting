"""The object repair rebuilds a carry that the tracker did not see, and says so when nothing explains a move."""

import numpy as np
from hypothesis import given, settings
from hypothesis import strategies as st

from lite_motion_retargeting.human import Human, Objects
from lite_motion_retargeting.objects import LOST, PINNED, RESTING, TRACKED, repair_objects

FPS = 60.0
FRAMES = 600
PICK, PUT = 200, 400
HIDDEN = slice(150, 450)


def carry(reach: float) -> tuple[Human, Objects, np.ndarray]:
  """Return two hands that carry a box 1 m to the side in [PICK, PUT), with the box hidden in HIDDEN.

  The hands stop `reach` m short of the box before the pick up, so they touch it only if `reach` is 0.
  """
  side = np.interp(np.arange(FRAMES), [PICK, PUT], [0.0, 1.0])
  away = np.interp(np.arange(FRAMES), [PICK - 60, PICK, PUT, PUT + 60], [0.6, 0.0, 0.0, 0.6]) + reach
  box = np.column_stack([np.full(FRAMES, 0.5), side, np.ones(FRAMES)])
  hands = np.stack([box + [0.0, 0.2, 0.0], box - [0.0, 0.2, 0.0]], axis=1)
  hands[..., 0] -= away[:, None]
  quat = np.tile([1.0, 0.0, 0.0, 0.0], (FRAMES, 2, 1))
  human = Human(
    "nokov", ["LeftHand", "RightHand"], np.array([-1, 0]), hands[0], quat[0], FPS, hands, quat, np.zeros(FRAMES, bool)
  )
  valid = np.ones((1, FRAMES), dtype=bool)
  valid[0, HIDDEN] = False
  pos = np.where(valid[..., None], box[None], np.nan)
  objects = Objects(
    names=["box"],
    types=["box"],
    pos=pos,
    quat=np.where(valid[..., None], [1.0, 0.0, 0.0, 0.0], np.nan),
    valid=valid,
    held_by=np.zeros((1, FRAMES), dtype=np.uint8),
    box_center=np.zeros((1, 3)),
    box_size=np.full((1, 3), 0.3),
    markers=np.zeros((1, FRAMES, 0, 3)),
  )
  return human, objects, box


@given(st.integers(-10, 10))
@settings(max_examples=12, deadline=None)
def test_a_hidden_carry_rides_the_hands(shift):
  human, objects, box = carry(reach=0.0)
  human.pos[..., 1] += shift
  objects.pos[..., 1] += shift
  box[:, 1] += shift
  repaired = repair_objects(objects, human)
  assert np.linalg.norm(repaired.pos[0] - box, axis=1).max() < 0.02
  middle = (PICK + PUT) // 2
  assert repaired.state[0, [0, HIDDEN.start, middle, HIDDEN.stop - 1]].tolist() == [TRACKED, RESTING, PINNED, RESTING]
  assert repaired.held_by[0, middle] == 3 and not repaired.held_by[0, HIDDEN.start]


@given(st.floats(1, 3))
@settings(max_examples=12, deadline=None)
def test_a_move_out_of_reach_is_lost(reach):
  human, objects, _ = carry(reach=reach)
  repaired = repair_objects(objects, human)
  assert (repaired.state[0, HIDDEN] == LOST).all()
  assert not repaired.held_by.any()
