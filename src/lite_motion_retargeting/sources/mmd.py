"""MMD motions: VMD files of MikuMikuDance, on the skeleton of a VRM character.

A VMD file keys the bones of the MMD model that it was made for, by their Japanese names, at 30 frames per second,
or at 60 in a motion made for 60. A key holds a translation and a rotation of the bone, and the Bezier curves that
lead to it from the key before. An MMD bone has no rotation of its own: in the rest pose of the model, an A-pose, the
frame of every bone is the world frame. MMD is left-handed, y up, and a model faces -z. The legs follow two IK targets
each, 足ＩＫ for the ankle and つま先ＩＫ for the toe, in the frames where the motion turns the IK on.

The model is not in the motion, and its terms seldom allow a copy. So the reader puts the bones of an MMD model with
the semi-standard bones on the joints of a VRM character, `<root>/character.vrm`, and lowers its arms by ARM_ANGLE
into the A-pose of MMD. A twist bone sits on the joint that it turns about: a turn about the axis of the arm moves no
child. The translations of the motion scale by UNIT. Each leg reaches its targets as MMD's IK does: the knee bends
only forward, about the axis of the hip, and the thigh and the ankle turn by the smallest rotation from their keyed
rotations. Where the straight leg is too short for 足ＩＫ, MMD leaves the foot in the air: the reader lowers the body
until the leg reaches it. The root bone, 全ての親, stays at rest: it slides the whole model, as a PV motion does to move
the dancer between camera shots.

The human layer holds the bones of that model but the root, the IK targets and the fingers, under English names, at
the frame rate of the motion. The base layer holds the keyed values of the VMD bones in each frame, fingers too, in
the frame of MMD.

Put each motion at `<root>/<segment>.vmd`, with an ASCII name, and its facts at `<root>/<segment>.json`, if any:
`text`, `title`, `author`, `url`, and `fps` if it is not 30. The terms of most MMD motions forbid a copy: keep the
data private.
"""

import json
import struct
from dataclasses import dataclass
from functools import cache
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from ..human import Base, Human, Labels, Take, wxyz

FPS = 30
CHARACTER = "character.vrm"
# m per MMD unit. MMD draws a model of about 20 units as a person of 1.6 m, 8 cm per unit. The character is smaller:
# on NAI (1.4 m), the keyed legs of the zamuza motion come nearest to its IK targets at 6.5 cm per unit, and the legs
# reach the targets in 98% of its frames.
UNIT = 0.065
# deg. The arms of an MMD model at rest, below the horizontal. On NAI, the palms of a motion meet most often at 35.
ARM_ANGLE = 35.0
# From MMD (left-handed, y up, facing -z, its left at +x) with z negated, to z up, facing +x, left at +y.
TO_WORLD = np.array([[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])

# The bones of an MMD model with the semi-standard bones: name, VMD name, parent, VRM bone at its joint. A parent
# comes before its children. In SIDE, the VMD name takes 左 or 右, and the VRM bone left or right. The VMD name of a
# bone of GRANTS is None: the reader sets its rotation.
TRUNK = (
  ("root", "全ての親", None, None),
  ("center", "センター", "root", "hips"),
  ("groove", "グルーブ", "center", "hips"),
  ("waist", "腰", "groove", "hips"),
  ("upper_body", "上半身", "waist", "spine"),
  ("upper_body2", "上半身2", "upper_body", "chest"),
  ("neck", "首", "upper_body2", "neck"),
  ("head", "頭", "neck", "head"),
  ("lower_body", "下半身", "waist", "hips"),
)
SIDE = (
  ("waist_cancel", None, "lower_body", "UpperLeg"),
  ("leg", "足", "waist_cancel", "UpperLeg"),
  ("knee", "ひざ", "leg", "LowerLeg"),
  ("ankle", "足首", "knee", "Foot"),
  ("toe", "つま先", "ankle", "Toes"),
  ("shoulder_p", "肩P", "upper_body2", "Shoulder"),
  ("shoulder", "肩", "shoulder_p", "Shoulder"),
  ("shoulder_c", None, "shoulder", "UpperArm"),
  ("arm", "腕", "shoulder_c", "UpperArm"),
  ("arm_twist", "腕捩", "arm", "UpperArm"),
  ("elbow", "ひじ", "arm_twist", "LowerArm"),
  ("wrist_twist", "手捩", "elbow", "LowerArm"),
  ("wrist", "手首", "wrist_twist", "Hand"),
  ("thumb0", "親指０", "wrist", "ThumbMetacarpal"),
  ("thumb1", "親指１", "thumb0", "ThumbProximal"),
  ("thumb2", "親指２", "thumb1", "ThumbDistal"),
  *(
    (f"{finger}{k}", f"{vmd}{'１２３'[k - 1]}", f"{finger}{k - 1}" if k > 1 else "wrist", f"{vrm}{joint}")
    for finger, vmd, vrm in (
      ("index", "人指", "Index"),
      ("middle", "中指", "Middle"),
      ("ring", "薬指", "Ring"),
      ("little", "小指", "Little"),
    )
    for k, joint in ((1, "Proximal"), (2, "Intermediate"), (3, "Distal"))
  ),
  ("leg_ik_parent", "足IK親", "root", "Foot"),
  ("leg_ik", "足ＩＫ", "leg_ik_parent", "Foot"),
  ("toe_ik", "つま先ＩＫ", "leg_ik", "Toes"),
)
# A bone that turns by the inverse of the local rotation of another bone, so that its children keep their rotation.
GRANTS = {"waist_cancel": "waist", "shoulder_c": "shoulder_p"}
FINGERS = {"thumb0", "thumb1", "thumb2"} | {f"{f}{k}" for f in ("index", "middle", "ring", "little") for k in (1, 2, 3)}
# The bones of the arm, which ARM_ANGLE lowers about the joint of `arm`.
ARM = {"arm", "arm_twist", "elbow", "wrist_twist", "wrist"} | FINGERS
# Bones that the human layer leaves out: the root, at the origin, the IK targets, and the fingers. A dance snaps the
# fingers open and shut within a frame or two, which the jump fill of the human layer takes for errors.
HIDDEN = {"root", "leg_ik_parent", "leg_ik", "toe_ik"} | FINGERS


def _bones() -> list[tuple[str, str | None, str | None, str | None]]:
  bones = list(TRUNK)
  for side, jp in (("l", "左"), ("r", "右")):
    vrm = "left" if side == "l" else "right"
    for name, vmd, parent, joint in SIDE:
      parent = parent if parent in {b[0] for b in TRUNK} else f"{parent}_{side}"
      bones.append((f"{name}_{side}", vmd and jp + vmd, parent, vrm + joint))
  return bones


BONES = _bones()
NAMES = [bone[0] for bone in BONES]


def _kind(name: str) -> str:
  """Return the name of a bone without its side."""
  return name[:-2] if name[-2:] in ("_l", "_r") else name


@dataclass
class Vmd:
  """The keys of a VMD file, in the frame of MMD.

  Attributes:
    model: The name of the model that the motion was made for.
    keys: For each keyed bone, its frames (K,), translations (K, 3), rotations (K, 4) xyzw, and Bezier curves (K, 16).
    ik: For each IK bone, the frames (K,) at which its state changes, and its state (K,) from there.
    frames: The number of frames, to the last key.
  """

  model: str
  keys: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]
  ik: dict[str, tuple[np.ndarray, np.ndarray]]
  frames: int


def _text(raw: bytes) -> str:
  return raw.split(b"\0")[0].decode("cp932", "replace")


def read_vmd(path: Path) -> Vmd:
  """Read the bone keys and the IK states of a VMD file. Morphs, camera and lights stay out."""
  data = path.read_bytes()
  if not data.startswith(b"Vocaloid Motion Data 0002"):
    raise ValueError(f"{path}: not a VMD file")
  count, offset = struct.unpack_from("<I", data, 50)[0], 54
  row = np.dtype([("name", "S15"), ("frame", "<u4"), ("pos", "<f4", 3), ("quat", "<f4", 4), ("curve", "u1", 64)])
  rows = np.frombuffer(data, row, count, offset)
  offset += row.itemsize * count
  names = np.array([_text(name) for name in rows["name"]])
  keys = {}
  for name in np.unique(names):
    keyed = rows[names == name]
    keyed = keyed[np.argsort(keyed["frame"], kind="stable")]
    # Last key wins at a repeated frame, including the final frame.
    keyed = keyed[np.r_[keyed["frame"][1:] != keyed["frame"][:-1], True]]
    keys[str(name)] = (keyed["frame"].astype(np.int64), keyed["pos"], keyed["quat"], keyed["curve"][:, :16])
  # Morph, camera, light and shadow keys come before the IK states, if the file has them.
  ik: dict[str, tuple[list, list]] = {}
  for size in (23, 61, 28, 9):
    if offset + 4 > len(data):
      break
    offset += 4 + size * struct.unpack_from("<I", data, offset)[0]
  if offset + 4 <= len(data):
    for _ in range(struct.unpack_from("<I", data, offset)[0]):
      frame, _, states = struct.unpack_from("<IBI", data, offset + 4)
      offset += 9
      for k in range(states):
        name = _text(data[offset + 4 + 21 * k : offset + 24 + 21 * k])
        ik.setdefault(name, ([], []))[0].append(frame)
        ik[name][1].append(bool(data[offset + 24 + 21 * k]))
      offset += 21 * states
    offset += 4
  if not keys:
    raise ValueError(f"{path}: no bone keys")
  last = max(int(frames[-1]) for frames, *_ in keys.values())
  return Vmd(_text(data[30:50]), keys, {k: (np.array(f), np.array(s)) for k, (f, s) in ik.items()}, last + 1)


def bezier(curve: np.ndarray, t: np.ndarray) -> np.ndarray:
  """Return y at x = t on MMD's Bezier curves from (0, 0) to (1, 1), with control points (x1, y1, x2, y2) / 127.

  Args:
    curve: (N, 4) control points x1, y1, x2, y2 in [0, 127].
    t: (N,) x in [0, 1].
  """
  x1, y1, x2, y2 = (curve.astype(np.float64) / 127.0).T

  def cubic(s: np.ndarray, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return 3.0 * (1.0 - s) ** 2 * s * a + 3.0 * (1.0 - s) * s**2 * b + s**3

  low, high = np.zeros_like(t), np.ones_like(t)
  for _ in range(40):
    middle = (low + high) / 2.0
    below = cubic(middle, x1, x2) < t
    low, high = np.where(below, middle, low), np.where(below, high, middle)
  return cubic((low + high) / 2.0, y1, y2)


def sample_bone(keys: tuple, frames: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
  """Return the (T, 3) translations and (T, 4) xyzw rotations of a bone at integer frames, in the frame of MMD.

  The curves of a key lead from the key before: X, Y and Z move the translation, R the rotation (slerp). A frame
  before the first key or after the last takes the pose of that key.
  """
  times, pos, quat, curve = keys
  if len(times) == 1:
    return np.repeat(pos.astype(np.float64), len(frames), 0), np.repeat(quat.astype(np.float64), len(frames), 0)
  segment = np.clip(np.searchsorted(times, frames, side="right") - 1, 0, len(times) - 2)
  t = np.clip((frames - times[segment]) / (times[segment + 1] - times[segment]), 0.0, 1.0)
  # The 16 bytes of a key hold x1 of X, Y, Z, R, then y1, x2 and y2 of each.
  points = curve[segment + 1].reshape(-1, 4, 4)
  weight = np.stack([bezier(points[:, :, axis], t) for axis in range(4)], axis=1)
  start, end = pos[segment].astype(np.float64), pos[segment + 1].astype(np.float64)
  first = Rotation.from_quat(quat[segment].astype(np.float64))
  turn = (first.inv() * Rotation.from_quat(quat[segment + 1].astype(np.float64))).as_rotvec()
  rotation = first * Rotation.from_rotvec(turn * weight[:, 3:])
  return start + (end - start) * weight[:, :3], rotation.as_quat()


def to_world(pos: np.ndarray, quat: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
  """Return MMD translations (..., 3) on the world axes, in MMD units, and MMD xyzw rotations as world matrices."""
  rotation = Rotation.from_quat((quat * [-1.0, -1.0, 1.0, 1.0]).reshape(-1, 4)).as_matrix()
  rotation = TO_WORLD @ rotation @ TO_WORLD.T
  return (pos * [1.0, 1.0, -1.0]) @ TO_WORLD.T, rotation.reshape(*quat.shape[:-1], 3, 3)


def read_vrm(path: Path) -> dict[str, np.ndarray]:
  """Return the world position of each humanoid bone of a VRM 1.0 character in its rest pose, z up, facing +x, m."""
  data = path.read_bytes()
  size = struct.unpack_from("<I", data, 12)[0]
  gltf = json.loads(data[20 : 20 + size])
  nodes = gltf["nodes"]
  parent = {child: index for index, node in enumerate(nodes) for child in node.get("children", [])}

  def world(index: int | None) -> np.ndarray:
    transform = np.eye(4)
    while index is not None:
      node, local = nodes[index], np.eye(4)
      local[:3, :3] = Rotation.from_quat(node.get("rotation", [0.0, 0.0, 0.0, 1.0])).as_matrix() * node.get(
        "scale", [1.0, 1.0, 1.0]
      )
      local[:3, 3] = node.get("translation", [0.0, 0.0, 0.0])
      transform, index = local @ transform, parent.get(index)
    return transform[:3, 3]

  # VRM 1.0 is y up, and a character faces +z with its left at +x.
  bones = gltf["extensions"]["VRMC_vrm"]["humanoid"]["humanBones"]
  return {name: TO_WORLD @ world(bone["node"]) for name, bone in bones.items()}


def rest_pose(character: dict[str, np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
  """Return the (B, 3) positions of BONES in the T-pose of the character and in the A-pose of MMD, m."""
  tpose = np.zeros((len(BONES), 3))
  for index, (name, _, _, joint) in enumerate(BONES):
    if joint is not None:
      tpose[index] = character[joint]
    if name.startswith("leg_ik_parent"):
      tpose[index, 2] = 0.0
  apose = tpose.copy()
  for side, sign in (("l", 1.0), ("r", -1.0)):
    pivot = tpose[NAMES.index(f"arm_{side}")]
    lower = Rotation.from_rotvec([-sign * np.radians(ARM_ANGLE), 0.0, 0.0])
    for index, name in enumerate(NAMES):
      if _kind(name) in ARM and name.endswith(side):
        apose[index] = pivot + lower.apply(tpose[index] - pivot)
  return tpose, apose


def _align(u: np.ndarray, v: np.ndarray) -> np.ndarray:
  """Return the (T, 3, 3) smallest rotations that turn the (T, 3) directions u to v."""
  axis = np.cross(u, v)
  norm = np.linalg.norm(axis, axis=1)
  angle = np.arctan2(norm, np.einsum("ti,ti->t", u, v))
  # Opposite directions need a half turn about any perpendicular axis.
  opposite = (norm == 0) & (angle > 0)
  if opposite.any():
    basis = np.eye(3)[np.argmin(np.abs(u[opposite]), axis=1)]
    axis[opposite] = np.cross(u[opposite], basis)
    norm[opposite] = np.linalg.norm(axis[opposite], axis=1)
  axis /= np.where(norm > 0, norm, 1.0)[:, None]
  return Rotation.from_rotvec(axis * angle[:, None]).as_matrix()


def forward(local: np.ndarray, shift: np.ndarray, apose: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
  """Return the (T, B, 3, 3) world rotations and (T, B, 3) positions of BONES from local rotations and shifts, m."""
  world, pos = np.empty_like(local), np.empty((len(local), len(BONES), 3))
  for index, (_, _, parent, _) in enumerate(BONES):
    if parent is None:
      world[:, index], pos[:, index] = local[:, index], apose[index] + shift[:, index]
      continue
    up = NAMES.index(parent)
    world[:, index] = world[:, up] @ local[:, index]
    offset = apose[index] - apose[up] + shift[:, index]
    pos[:, index] = pos[:, up] + np.einsum("tij,tj->ti", world[:, up], offset)
  return world, pos


def drop_to_reach(local: np.ndarray, shift: np.ndarray, apose: np.ndarray, on: dict[str, np.ndarray]) -> None:
  """Lower the body in `shift` in place, so that each leg reaches 足ＩＫ in the frames where its IK is `on`.

  MMD leaves the ankle short of a target that the straight leg cannot reach, so the foot floats. A motion captured with
  straight legs and a wide stance does that in a third of its frames on NAI.
  """
  world, pos = forward(local, shift, apose)
  drop = np.zeros(len(local))
  axis = np.array([0.0, 1.0, 0.0])
  for side in ("l", "r"):
    leg, knee, ankle = (NAMES.index(f"{bone}_{side}") for bone in ("leg", "knee", "ankle"))
    a, b = apose[knee] - apose[leg], apose[ankle] - apose[knee]
    along = axis * (b @ axis)
    # The longest reach of the knee hinge, as in solve_legs.
    longest = np.sqrt(a @ a + b @ b + 2.0 * (a @ along + np.hypot(a @ (b - along), a @ np.cross(axis, b))))
    to_target = pos[:, NAMES.index(f"leg_ik_{side}")] - pos[:, leg]
    level = np.sum(to_target[:, :2] ** 2, axis=1)
    # A target farther to the side than the leg is long stays out of reach at any height.
    need = -to_target[:, 2] - np.sqrt(np.maximum(longest**2 - level, 0.0))
    drop = np.where(on[f"leg_ik_{side}"] & (level < longest**2), np.maximum(drop, need), drop)
  root = world[:, NAMES.index("root")]
  shift[:, NAMES.index("center")] -= np.einsum("tji,j->ti", root, [0.0, 0.0, 1.0]) * drop[:, None]


def solve_legs(local: np.ndarray, shift: np.ndarray, apose: np.ndarray, on: dict[str, np.ndarray]) -> None:
  """Turn the legs of `local` in place to reach the IK targets, in the frames where the IK is `on`.

  The knee bends about the axis of the hip (+y at rest), forward only, to put the ankle at its distance from the hip
  to 足ＩＫ. The thigh turns by the smallest rotation that points the leg at it, and the ankle by the smallest rotation
  that points the toe at つま先ＩＫ.
  """
  # Both legs depend only on the trunk and independent targets. Solve both knees
  # before refreshing ankle positions for the two toe constraints.
  world, pos = forward(local, shift, apose)
  for side in ("l", "r"):
    leg, knee, ankle = (NAMES.index(f"{bone}_{side}") for bone in ("leg", "knee", "ankle"))
    target = NAMES.index(f"leg_ik_{side}")
    use = on[f"leg_ik_{side}"]
    a, b = apose[knee] - apose[leg], apose[ankle] - apose[knee]
    axis = np.array([0.0, 1.0, 0.0])
    along = axis * (b @ axis)
    # |a + Ry(bend) b| = d: A cos(bend) + B sin(bend) = K.
    big_a, big_b, c = a @ (b - along), a @ np.cross(axis, b), a @ along
    reach = np.linalg.norm(pos[:, target] - pos[:, leg], axis=1)
    k = (reach**2 - a @ a - b @ b) / 2.0 - c
    rho = np.hypot(big_a, big_b)
    bend = np.arctan2(big_b, big_a) + np.arccos(np.clip(k / rho, -1.0, 1.0))
    hinge = Rotation.from_rotvec(bend[:, None] * axis).as_matrix()
    thigh = world[:, NAMES.index(f"waist_cancel_{side}")] @ local[:, leg]
    turn = _align(np.einsum("tij,tj->ti", thigh, a + np.einsum("tij,j->ti", hinge, b)), pos[:, target] - pos[:, leg])
    parent = world[:, NAMES.index(f"waist_cancel_{side}")]
    local[use, leg] = (np.swapaxes(parent, 1, 2) @ turn @ thigh)[use]
    local[use, knee] = hinge[use]
  world, pos = forward(local, shift, apose)
  for side in ("l", "r"):
    knee, ankle, toe, toe_target = (NAMES.index(f"{bone}_{side}") for bone in ("knee", "ankle", "toe", "toe_ik"))
    use = on[f"toe_ik_{side}"]
    foot = world[:, knee] @ local[:, ankle]
    turn = _align(np.einsum("tij,j->ti", foot, apose[toe] - apose[ankle]), pos[:, toe_target] - pos[:, ankle])
    local[use, ankle] = (np.swapaxes(world[:, knee], 1, 2) @ turn @ foot)[use]


def _ik_on(vmd: Vmd, frames: int) -> dict[str, np.ndarray]:
  """Return the (T,) IK state of each IK target in every frame. MMD turns the IK on until a key turns it off."""
  states = {}
  for side, jp in (("l", "左"), ("r", "右")):
    for name, vmd_name in (("leg_ik", "足ＩＫ"), ("toe_ik", "つま先ＩＫ")):
      keyed, state = vmd.ik.get(jp + vmd_name, (np.zeros(1, dtype=int), np.ones(1, dtype=bool)))
      order = np.argsort(keyed, kind="stable")
      keyed, state = keyed[order], state[order]
      last = np.searchsorted(keyed, np.arange(frames), side="right") - 1
      states[f"{name}_{side}"] = np.where(last >= 0, state[np.maximum(last, 0)], True)
  return states


def download(root: Path) -> None:
  """MMD motions come from their authors, so there is nothing to download: check what the user put in `root`."""
  if not (root / CHARACTER).exists() or not takes(root):
    raise FileNotFoundError(f"put the VMD files and the VRM character `{CHARACTER}` in {root}")


def takes(root: Path) -> list[Path]:
  return sorted(root.glob("*.vmd"))


def segment_name(path: Path) -> str:
  if not path.stem.isascii():
    raise ValueError(f"{path}: give the VMD file an ASCII name, which becomes its segment ID")
  return path.stem


@cache
def _character(path: Path) -> dict[str, np.ndarray]:
  return read_vrm(path)


def read_facts(path: Path) -> dict:
  """Return the facts in `<segment>.json`, if any."""
  return json.loads(path.with_suffix(".json").read_text()) if path.with_suffix(".json").exists() else {}


def labels(facts: dict, segment: str, model: str) -> Labels:
  """Return the labels of a motion from its facts. Without a text, the motion is a dance."""
  properties = {key: facts[key] for key in ("title", "author", "url") if key in facts} | {"vmd_model": model}
  flags = {"mirror": False, "keyword_ok": True}
  return Labels([(0.0, facts.get("text", "dance"))], segment, flags, properties=properties)


def read_take(path: Path, root: Path) -> Take:
  vmd, facts = read_vmd(path), read_facts(path)
  fps = float(facts.get("fps", FPS))
  if not np.isfinite(fps) or fps <= 0:
    raise ValueError(f"{path}: fps must be positive and finite")
  tpose, apose = rest_pose(_character(root / CHARACTER))
  frames = np.arange(vmd.frames)
  keyed = [vmd_name for _, vmd_name, _, _ in BONES if vmd_name in vmd.keys]
  local = np.broadcast_to(np.eye(3), (vmd.frames, len(BONES), 3, 3)).copy()
  shift = np.zeros((vmd.frames, len(BONES), 3))
  channels = {"translations": [], "rotations": []}
  for index, (_, vmd_name, _, _) in enumerate(BONES):
    if vmd_name in vmd.keys:
      pos, quat = sample_bone(vmd.keys[vmd_name], frames)
      channels["translations"].append(pos)
      channels["rotations"].append(quat)
      shift[:, index], local[:, index] = to_world(pos, quat)
      shift[:, index] *= UNIT
  # 全ての親 stays at rest. Only the base layer holds its keys.
  local[:, NAMES.index("root")], shift[:, NAMES.index("root")] = np.eye(3), 0.0
  for bone, source in GRANTS.items():
    for side in ("l", "r"):
      giver = NAMES.index(source if source in NAMES else f"{source}_{side}")
      local[:, NAMES.index(f"{bone}_{side}")] = np.swapaxes(local[:, giver], 1, 2)
  on = _ik_on(vmd, vmd.frames)
  drop_to_reach(local, shift, apose, on)
  solve_legs(local, shift, apose, on)
  world, pos = forward(local, shift, apose)
  shown = [index for index, name in enumerate(NAMES) if _kind(name) not in HIDDEN]
  parents = [NAMES.index(parent) if parent and _kind(parent) not in HIDDEN else -1 for _, _, parent, _ in BONES]
  # The rotation of each bone in the T-pose, from the A-pose: the arms turn up by ARM_ANGLE.
  rest = np.broadcast_to(np.eye(3), (len(BONES), 3, 3)).copy()
  for index, name in enumerate(NAMES):
    if _kind(name) in ARM:
      sign = 1.0 if name.endswith("_l") else -1.0
      rest[index] = Rotation.from_rotvec([sign * np.radians(ARM_ANGLE), 0.0, 0.0]).as_matrix()
  human = Human(
    skeleton="mmd",
    names=[NAMES[index] for index in shown],
    parents=np.array([shown.index(parents[index]) if parents[index] >= 0 else -1 for index in shown]),
    rest_pos=tpose[shown],
    rest_quat=wxyz(rest[shown]),
    fps=fps,
    pos=pos[:, shown],
    quat=wxyz(world[:, shown]),
    filled=np.zeros(vmd.frames, dtype=bool),
  )
  info = {"model": vmd.model, "bone_names": keyed, "unit_m": UNIT, "arm_angle_deg": ARM_ANGLE, "character": CHARACTER}
  base = Base(info, {name: np.concatenate(values, axis=1) for name, values in channels.items()}, fps)
  return Take(base, human, None, labels(facts, path.stem, vmd.model))
