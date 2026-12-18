"""The joint of each body19 body in a HiPHI skeleton, with the full and the short spine."""

import numpy as np
from hypothesis import given
from hypothesis import strategies as st

from lite_motion_retargeting.human import BODY19, Human, body19_joints


def hiphi(names: list[str]) -> Human:
  count = len(names)
  return Human(
    skeleton="hiphi",
    names=names,
    parents=np.full(count, -1),
    rest_pos=np.zeros((count, 3)),
    rest_quat=np.tile([1.0, 0.0, 0.0, 0.0], (count, 1)),
    fps=60.0,
    pos=np.zeros((1, count, 3)),
    quat=np.tile([1.0, 0.0, 0.0, 0.0], (1, count, 1)),
    filled=np.zeros(1, dtype=bool),
  )


def test_full_spine_keeps_the_body19_joints():
  names = list(BODY19["hiphi"].values()) + ["Spine1", "Spine2", "Spine3"]
  joints = body19_joints(hiphi(names), BODY19["hiphi"])
  assert [names[joint] for joint in joints] == list(BODY19["hiphi"].values())


def test_short_spine_puts_the_chest_at_spine1():
  names = [name for name in BODY19["hiphi"].values() if name != "Spine4"] + ["Spine1"]
  joints = dict(zip(BODY19["hiphi"], body19_joints(hiphi(names), BODY19["hiphi"])))
  assert names[joints["chest"]] == "Spine1"
  assert names[joints["waist"]] == "Spine"


@given(st.permutations(["Spine", "Spine1", "Spine4", "Head"]), st.booleans())
def test_chest_uses_the_available_hiphi_spine(names, short):
  if short:
    names.remove("Spine4")
  human = hiphi(names)
  chest, waist = body19_joints(human, ["chest", "waist"])
  assert names[chest] == ("Spine1" if short else "Spine4")
  assert names[waist] == "Spine"
