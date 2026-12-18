"""The MMD reader on a small VMD file and a VRM character: axes, rest pose, leg IK and Bezier curves."""

import json
import struct
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from scipy.spatial.transform import Rotation

from lite_motion_retargeting.human import matrices
from lite_motion_retargeting.sources import mmd

LINEAR = bytes([20, 20, 0, 0, 20, 20, 20, 20, 107, 107, 107, 107, 107, 107, 107, 107] + [0] * 48)


def write_character(path: Path) -> None:
  """A VRM 1.0 character 1.4 m tall, every bone a root node at its joint: y up, facing +z, left at +x."""
  joints = {
    "hips": (0, 0.8, 0),
    "spine": (0, 0.85, 0),
    "chest": (0, 0.95, 0),
    "neck": (0, 1.15, 0),
    "head": (0, 1.22, 0),
  }
  for side, x in (("left", 1.0), ("right", -1.0)):
    joints |= {
      f"{side}Shoulder": (0.02 * x, 1.13, 0),
      f"{side}UpperArm": (0.09 * x, 1.13, 0),
      f"{side}LowerArm": (0.29 * x, 1.13, 0),
      f"{side}Hand": (0.48 * x, 1.13, 0),
      f"{side}UpperLeg": (0.07 * x, 0.76, 0),
      f"{side}LowerLeg": (0.07 * x, 0.44, 0),
      f"{side}Foot": (0.07 * x, 0.09, 0),
      f"{side}Toes": (0.07 * x, 0.03, 0.1),
    }
    for finger, k in (("Thumb", 0), ("Index", 1), ("Middle", 2), ("Ring", 3), ("Little", 4)):
      parts = ("Metacarpal", "Proximal", "Distal") if finger == "Thumb" else ("Proximal", "Intermediate", "Distal")
      for n, part in enumerate(parts):
        joints[f"{side}{finger}{part}"] = ((0.52 + 0.02 * n) * x, 1.13, 0.02 * (2 - k))
  gltf = {
    "nodes": [{"translation": list(position)} for position in joints.values()],
    "extensions": {"VRMC_vrm": {"humanoid": {"humanBones": {name: {"node": k} for k, name in enumerate(joints)}}}},
  }
  text = json.dumps(gltf).encode()
  text += b" " * (-len(text) % 4)
  path.write_bytes(b"glTF" + struct.pack("<II", 2, 20 + len(text)) + struct.pack("<I", len(text)) + b"JSON" + text)


def write_vmd(path: Path, keys: list[tuple[str, int, tuple, tuple]], ik_off: tuple[str, ...] = ()) -> None:
  """A VMD file of bone keys (name, frame, translation, xyzw rotation), in the frame of MMD, with the IK of the bones
  `ik_off` off from frame 0."""
  data = b"Vocaloid Motion Data 0002".ljust(30, b"\0") + "model".encode("cp932").ljust(20, b"\0")
  data += struct.pack("<I", len(keys))
  for name, frame, pos, quat in keys:
    data += name.encode("cp932").ljust(15, b"\0") + struct.pack("<I3f4f", frame, *pos, *quat) + LINEAR
  # No morph, camera, light or shadow keys, then one IK key.
  data += struct.pack("<4I", 0, 0, 0, 0) + struct.pack("<IIBI", 1, 0, 1, len(ik_off))
  for name in ik_off:
    data += name.encode("cp932").ljust(20, b"\0") + b"\0"
  path.write_bytes(data)


def mmd_rotation(axis: str, degrees: float) -> tuple:
  """An xyzw rotation in the left-handed frame of MMD, as MMD stores it."""
  return tuple(Rotation.from_euler(axis, degrees, degrees=True).as_quat())


def take(tmp_path: Path, keys: list, ik_off: tuple[str, ...] = ()) -> tuple:
  write_character(tmp_path / mmd.CHARACTER)
  write_vmd(tmp_path / "dance.vmd", keys, ik_off)
  human = mmd.read_take(tmp_path / "dance.vmd", tmp_path).human
  return human, {name: k for k, name in enumerate(human.names)}


def test_the_human_layer_leaves_out_the_root_the_ik_targets_and_the_fingers(tmp_path: Path):
  human, _ = take(tmp_path, [("センター", 0, (0, 0, 0), (0, 0, 0, 1))])
  assert len(human.names) == 34 and "center" in human.names and "wrist_r" in human.names
  assert not {"root", "leg_ik_l", "toe_ik_r", "thumb0_l", "index1_r"} & set(human.names)
  assert human.parents[human.names.index("center")] == -1 and (human.parents[1:] >= 0).all()


def test_a_linear_curve_keeps_the_time():
  t = np.linspace(0.0, 1.0, 11)
  np.testing.assert_allclose(mmd.bezier(np.tile([20, 20, 107, 107], (11, 1)), t), t, atol=1e-6)


def test_the_arms_rest_in_the_a_pose_and_the_t_pose_is_the_rest(tmp_path: Path):
  human, index = take(tmp_path, [("センター", 0, (0, 0, 0), (0, 0, 0, 1))])
  shoulder, hand = human.pos[0, index["arm_l"]], human.pos[0, index["wrist_l"]]
  drop = np.degrees(np.arctan2(shoulder[2] - hand[2], hand[1] - shoulder[1]))
  assert abs(drop - mmd.ARM_ANGLE) < 0.01 and hand[1] > shoulder[1]
  # The rest-normalized rotation of the arm turns the T-pose down by the arm angle, about the forward axis.
  turn = matrices(human.quat[0, index["arm_l"]]) @ matrices(human.rest_quat[index["arm_l"]]).T
  np.testing.assert_allclose(Rotation.from_matrix(turn).as_rotvec(), [-np.radians(mmd.ARM_ANGLE), 0, 0], atol=1e-9)


def test_a_keyed_knee_bends_the_shin_back(tmp_path: Path):
  # MMD bends a knee by a negative turn about its x, as the limit of its knee IK says. The IK of the right leg is off,
  # so that the key holds.
  human, index = take(tmp_path, [("右ひざ", 0, (0, 0, 0), mmd_rotation("x", -40))], ik_off=("右足ＩＫ",))
  knee, ankle = human.pos[0, index["knee_r"]], human.pos[0, index["ankle_r"]]
  shin = (ankle - knee) / np.linalg.norm(ankle - knee)
  np.testing.assert_allclose(shin, [-np.sin(np.radians(40)), 0, -np.cos(np.radians(40))], atol=1e-6)


def test_the_leg_reaches_its_ik_target_with_the_knee_forward(tmp_path: Path):
  # The ankle target 20 cm up and 10 cm forward of the rest ankle, at UNIT = 0.065 (MMD faces -z).
  human, index = take(tmp_path, [("左足ＩＫ", 0, (0, 20 / 6.5, -10 / 6.5), (0, 0, 0, 1))])
  ankle = human.pos[0, index["ankle_l"]]
  shift = np.array([0.10, 0.0, 0.20]) * mmd.UNIT / 0.065
  np.testing.assert_allclose(ankle - human.rest_pos[index["ankle_l"]], shift, atol=1e-6)
  knee, hip = human.pos[0, index["knee_l"]], human.pos[0, index["leg_l"]]
  assert knee[0] > (hip[0] + ankle[0]) / 2
  for a, b in (("leg_l", "knee_l"), ("knee_l", "ankle_l")):
    length = np.linalg.norm(human.pos[0, index[a]] - human.pos[0, index[b]])
    assert abs(length - np.linalg.norm(human.rest_pos[index[a]] - human.rest_pos[index[b]])) < 1e-9


@given(st.tuples(*(st.integers(-100, 100) for _ in range(3))).filter(any))
def test_half_turn_aligns_opposites(direction):
  u = np.array([direction], dtype=float)
  turn = mmd._align(u, -u)
  np.testing.assert_allclose(turn[0] @ u[0], -u[0], atol=1e-12)
  np.testing.assert_allclose(np.linalg.det(turn), 1)


@settings(max_examples=24, deadline=None)
@given(st.integers(1, 15), st.integers(-180, 180), st.integers(1, 90), st.sampled_from([30, 60]))
def test_pv_cut_stays_in_base_and_straight_legs_reach(frame, yaw, distance, fps):
  with TemporaryDirectory() as folder:
    root = Path(folder)
    write_character(root / mmd.CHARACTER)
    path = root / "dance.vmd"
    path.with_suffix(".json").write_text('{"fps": %d}' % fps)
    identity = (0, 0, 0, 1)
    keys = [("センター", 0, (0, 1, 0), identity), ("全ての親", 0, (0, 0, 0), identity)]
    keys += [("全ての親", frame, (x, 0, 0), mmd_rotation("y", yaw)) for x in (0, distance)]
    write_vmd(path, keys)
    take = mmd.read_take(path, root)
    assert take.base.fps == take.human.fps == fps
    np.testing.assert_allclose(take.base.channels["translations"][-1, 0], distance, rtol=1e-12)
    for side in ("l", "r"):
      ankle = take.human.names.index(f"ankle_{side}")
      np.testing.assert_allclose(take.human.pos[:, ankle] - take.human.rest_pos[ankle], 0, atol=1e-8)
    np.testing.assert_allclose(np.diff(take.human.pos, axis=0), 0, atol=1e-10)
    np.testing.assert_allclose(np.diff(take.human.quat, axis=0), 0, atol=1e-10)


@given(st.lists(st.tuples(st.integers(0, 15), st.booleans()), min_size=1, max_size=24))
def test_ik_state_follows_latest_key_even_if_unsorted(keys):
  times, states = map(np.array, zip(*keys))
  vmd = mmd.Vmd("dance", {}, {"左足ＩＫ": (times, states)}, 16)
  actual = mmd._ik_on(vmd, 16)["leg_ik_l"]
  expected = np.ones(16, dtype=bool)
  for frame, enabled in sorted(keys, key=lambda pair: pair[0]):
    expected[frame:] = enabled
  np.testing.assert_array_equal(actual, expected)


@pytest.mark.parametrize("fps", [0, -1, "NaN", "Infinity"])
def test_invalid_mmd_rate_fails_before_character_loading(tmp_path, fps):
  path = tmp_path / "dance.vmd"
  write_vmd(path, [("センター", 0, (0, 0, 0), (0, 0, 0, 1))])
  path.with_suffix(".json").write_text('{"fps": "%s"}' % fps)
  with pytest.raises(ValueError, match="fps"):
    mmd.read_take(path, tmp_path)
