import json
import struct
from functools import cache
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from ..human import Audio, Base, Camera, Human, Labels, Take, wxyz
from .vmd import Vmd, read_vmd, sample_bone
from .vmd import bezier as bezier
from .vmd_camera import camera_pose, read_camera_keys, sample_camera

FPS = 30
CHARACTER = "character.vrm"
CAMERAS = "cameras"
AUDIO = "audio"
AUDIO_SUFFIXES = (".ogg", ".mp3", ".flac", ".m4a", ".wav")
UNIT = 0.065
ARM_ANGLE = 35.0
TO_WORLD = np.array([[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])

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
GRANTS = {"waist_cancel": "waist", "shoulder_c": "shoulder_p"}
FINGERS = {"thumb0", "thumb1", "thumb2"} | {f"{f}{k}" for f in ("index", "middle", "ring", "little") for k in (1, 2, 3)}
ARM = {"arm", "arm_twist", "elbow", "wrist_twist", "wrist"} | FINGERS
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
  return name[:-2] if name[-2:] in ("_l", "_r") else name


def to_world(pos: np.ndarray, quat: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
  rotation = Rotation.from_quat((quat * [-1.0, -1.0, 1.0, 1.0]).reshape(-1, 4)).as_matrix()
  rotation = TO_WORLD @ rotation @ TO_WORLD.T
  return (pos * [1.0, 1.0, -1.0]) @ TO_WORLD.T, rotation.reshape(*quat.shape[:-1], 3, 3)


def read_vrm(path: Path) -> dict[str, np.ndarray]:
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

  bones = gltf["extensions"]["VRMC_vrm"]["humanoid"]["humanBones"]
  return {name: TO_WORLD @ world(bone["node"]) for name, bone in bones.items()}


def rest_pose(character: dict[str, np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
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
  axis = np.cross(u, v)
  norm = np.linalg.norm(axis, axis=1)
  angle = np.arctan2(norm, np.einsum("ti,ti->t", u, v))
  opposite = (norm == 0) & (angle > 0)
  if opposite.any():
    basis = np.eye(3)[np.argmin(np.abs(u[opposite]), axis=1)]
    axis[opposite] = np.cross(u[opposite], basis)
    norm[opposite] = np.linalg.norm(axis[opposite], axis=1)
  axis /= np.where(norm > 0, norm, 1.0)[:, None]
  return Rotation.from_rotvec(axis * angle[:, None]).as_matrix()


def forward(local: np.ndarray, shift: np.ndarray, apose: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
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
  world, pos = forward(local, shift, apose)
  drop = np.zeros(len(local))
  axis = np.array([0.0, 1.0, 0.0])
  for side in ("l", "r"):
    leg, knee, ankle = (NAMES.index(f"{bone}_{side}") for bone in ("leg", "knee", "ankle"))
    a, b = apose[knee] - apose[leg], apose[ankle] - apose[knee]
    along = axis * (b @ axis)
    longest = np.sqrt(a @ a + b @ b + 2.0 * (a @ along + np.hypot(a @ (b - along), a @ np.cross(axis, b))))
    to_target = pos[:, NAMES.index(f"leg_ik_{side}")] - pos[:, leg]
    level = np.sum(to_target[:, :2] ** 2, axis=1)
    need = -to_target[:, 2] - np.sqrt(np.maximum(longest**2 - level, 0.0))
    drop = np.where(on[f"leg_ik_{side}"] & (level < longest**2), np.maximum(drop, need), drop)
  root = world[:, NAMES.index("root")]
  shift[:, NAMES.index("center")] -= np.einsum("tji,j->ti", root, [0.0, 0.0, 1.0]) * drop[:, None]


def solve_legs(local: np.ndarray, shift: np.ndarray, apose: np.ndarray, on: dict[str, np.ndarray]) -> None:
  world, pos = forward(local, shift, apose)
  for side in ("l", "r"):
    leg, knee, ankle = (NAMES.index(f"{bone}_{side}") for bone in ("leg", "knee", "ankle"))
    target = NAMES.index(f"leg_ik_{side}")
    use = on[f"leg_ik_{side}"]
    a, b = apose[knee] - apose[leg], apose[ankle] - apose[knee]
    axis = np.array([0.0, 1.0, 0.0])
    along = axis * (b @ axis)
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
  return json.loads(path.with_suffix(".json").read_text()) if path.with_suffix(".json").exists() else {}


def labels(facts: dict, segment: str, model: str) -> Labels:
  properties = {key: facts[key] for key in ("title", "author", "url") if key in facts} | {"vmd_model": model}
  flags = {"mirror": False, "keyword_ok": True}
  return Labels([(0.0, facts.get("text", "dance"))], segment, flags, properties=properties)


def rate(path: Path) -> float:
  fps = float(read_facts(path).get("fps", FPS))
  if not np.isfinite(fps) or fps <= 0:
    raise ValueError(f"{path}: fps must be positive and finite")
  return fps


def camera_path(root: Path, segment: str) -> Path:
  return root / CAMERAS / f"{segment}.vmd"


def read_camera(root: Path, segment: str, time: np.ndarray) -> Camera | None:
  """The camera of a take at `time` (human seconds), in the frame and metres of the human layer."""
  path = camera_path(root, segment)
  if not path.exists():
    return None
  take = root / path.name
  facts = read_facts(take)
  frames = (time * rate(take) - float(facts.get("camera_start", 0.0))) * float(facts.get("camera_rate", 1.0))
  values = sample_camera(read_camera_keys(path), frames)
  values[:, 1] += float(facts.get("camera_height", 0.0))
  pos, rotation = camera_pose(values)
  return Camera(pos * UNIT, wxyz(rotation), np.radians(values[:, 7]))


def read_audio(root: Path, segment: str) -> Audio | None:
  """The music of a take. It starts with the dance unless `audio_start` (seconds) says otherwise."""
  paths = [path for path in (root / AUDIO / f"{segment}{suffix}" for suffix in AUDIO_SUFFIXES) if path.exists()]
  if not paths:
    return None
  if len(paths) > 1:
    raise ValueError(f"{segment}: more than one sound file: {', '.join(path.name for path in paths)}")
  return Audio(paths[0], float(read_facts(root / f"{segment}.vmd").get("audio_start", 0.0)))


def read_take(path: Path, root: Path) -> Take:
  vmd, facts = read_vmd(path), read_facts(path)
  fps = rate(path)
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
