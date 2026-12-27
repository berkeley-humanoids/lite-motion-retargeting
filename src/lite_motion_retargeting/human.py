from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.spatial.transform import Rotation, RotationSpline, Slerp


@dataclass
class Human:
  skeleton: str
  names: list[str]
  parents: np.ndarray
  rest_pos: np.ndarray
  rest_quat: np.ndarray
  fps: float
  pos: np.ndarray
  quat: np.ndarray
  filled: np.ndarray

  def rest_normalized(self, bodies: list[str]) -> np.ndarray:
    index = [self.names.index(body) for body in bodies]
    rotation = matrices(self.quat[:, index]) @ np.swapaxes(matrices(self.rest_quat[index]), -1, -2)
    return wxyz(rotation)


@dataclass
class Objects:
  names: list[str]
  types: list[str]
  pos: np.ndarray
  quat: np.ndarray
  valid: np.ndarray
  held_by: np.ndarray
  box_center: np.ndarray
  box_size: np.ndarray
  markers: np.ndarray
  scale: np.ndarray | None = None
  state: np.ndarray | None = None


@dataclass
class Base:
  info: dict
  channels: dict[str, np.ndarray]
  fps: float


@dataclass
class Labels:
  text: list[tuple[float, str]]
  group: str
  flags: dict[str, bool]
  split: str | None = None
  trials: list[tuple[float, float, str]] = field(default_factory=list)
  properties: dict = field(default_factory=dict)
  dropped: dict[str, np.ndarray] = field(default_factory=dict)


@dataclass
class Audio:
  """The music of a take: a sound file, and the human time at which it starts."""

  path: Path
  start: float


@dataclass
class Camera:
  pos: np.ndarray
  quat: np.ndarray
  fov_y: np.ndarray


@dataclass
class Take:
  base: Base
  human: Human
  objects: Objects | None
  labels: Labels


def matrices(quat: np.ndarray) -> np.ndarray:
  flat = quat.reshape(-1, 4).astype(np.float64)[:, [1, 2, 3, 0]]
  return Rotation.from_quat(flat).as_matrix().reshape(*quat.shape[:-1], 3, 3)


def wxyz(rotation: np.ndarray) -> np.ndarray:
  quat = Rotation.from_matrix(rotation.reshape(-1, 3, 3)).as_quat()
  quat[quat[:, 3] < 0] *= -1.0
  return quat[:, [3, 0, 1, 2]].reshape(*rotation.shape[:-2], 4)


def quat_multiply(a: np.ndarray, b: np.ndarray) -> np.ndarray:
  aw, ax, ay, az = np.moveaxis(a, -1, 0)
  bw, bx, by, bz = np.moveaxis(b, -1, 0)
  return np.stack(
    [
      aw * bw - ax * bx - ay * by - az * bz,
      aw * bx + ax * bw + ay * bz - az * by,
      aw * by - ax * bz + ay * bw + az * bx,
      aw * bz + ax * by - ay * bx + az * bw,
    ],
    axis=-1,
  )


def sample(human: Human, lo: int, hi: int, frames: np.ndarray, joints: list[int]) -> tuple[np.ndarray, np.ndarray]:
  chain = set()
  for joint in joints:
    while joint >= 0 and joint not in chain:
      chain.add(joint)
      joint = int(human.parents[joint])
  chain = sorted(chain)
  parents = [chain.index(human.parents[joint]) if human.parents[joint] >= 0 else -1 for joint in chain]
  if any(parent >= child for child, parent in enumerate(parents)):
    raise ValueError("a parent comes after its child in the skeleton")
  rotation = matrices(human.quat[lo:hi, chain])
  pos = human.pos[lo:hi, chain].astype(np.float64)
  known = np.arange(lo, hi)
  below = np.minimum(np.floor(frames).astype(int), hi - 2) - lo
  weight = (frames - lo - below)[:, None]
  world = np.empty((len(frames), len(chain), 3, 3))
  out = np.empty((len(frames), len(chain), 3))
  for child, parent in enumerate(parents):
    if parent < 0:
      local = rotation[:, child]
      out[:, child] = CubicSpline(known, pos[:, child])(frames)
    else:
      local = np.swapaxes(rotation[:, parent], -1, -2) @ rotation[:, child]
      offset = np.einsum("tji,tj->ti", rotation[:, parent], pos[:, child] - pos[:, parent])
      offset = offset[below] * (1.0 - weight) + offset[below + 1] * weight
    turn = RotationSpline(known, Rotation.from_matrix(local))(frames).as_matrix()
    if parent < 0:
      world[:, child] = turn
    else:
      world[:, child] = world[:, parent] @ turn
      out[:, child] = out[:, parent] + np.einsum("tij,tj->ti", world[:, parent], offset)
  pick = [chain.index(joint) for joint in joints]
  return world[:, pick], out[:, pick]


def runs(mask: np.ndarray) -> list[tuple[int, int]]:
  edges = np.flatnonzero(np.diff(np.r_[0, mask.astype(np.int8), 0]))
  return list(zip(edges[::2].tolist(), edges[1::2].tolist()))


def fill_gaps(rotations: np.ndarray, positions: np.ndarray, gap: np.ndarray) -> None:
  if not gap.any():
    return
  frames = np.arange(len(gap))
  known = frames[~gap]
  if not len(known):
    raise ValueError("cannot fill a take without a known pose")
  if len(known) == 1:
    rotations[gap], positions[gap] = rotations[known], positions[known]
    return
  times = frames[gap].clip(known[0], known[-1])
  for joint in range(rotations.shape[1]):
    rotations[gap, joint] = Slerp(known, Rotation.from_matrix(rotations[~gap, joint]))(times).as_matrix()
    for axis in range(3):
      positions[gap, joint, axis] = np.interp(times, known, positions[~gap, joint, axis])


def rest_positions(parents: np.ndarray, offsets: np.ndarray, rest_rotation: np.ndarray, floor: list[int]) -> np.ndarray:
  pos = np.zeros((len(parents), 3))
  for joint, parent in enumerate(parents):
    if parent >= 0:
      pos[joint] = pos[parent] + rest_rotation[parent] @ offsets[joint]
  pos[:, 2] -= pos[floor, 2].min()
  return pos


_SKELETONS = ("lafan1", "soma", "nokov", "hiphi", "smplx", "mmd")
_JOINTS = {
  "pelvis": ("Hips", "Hips", "Hips", "Hips", "pelvis", "lower_body"),
  "left_hip": ("LeftUpLeg", "LeftLeg", "LeftUpLeg", "LeftUpLeg", "left_hip", "leg_l"),
  "left_knee": ("LeftLeg", "LeftShin", "LeftLeg", "LeftLeg", "left_knee", "knee_l"),
  "left_foot": ("LeftFoot", "LeftFoot", "LeftFoot", "LeftFoot", "left_ankle", "ankle_l"),
  "left_toe": ("LeftToe", "LeftToeBase", "LeftToeBase", "LeftToeBase", "left_foot", "toe_l"),
  "right_hip": ("RightUpLeg", "RightLeg", "RightUpLeg", "RightUpLeg", "right_hip", "leg_r"),
  "right_knee": ("RightLeg", "RightShin", "RightLeg", "RightLeg", "right_knee", "knee_r"),
  "right_foot": ("RightFoot", "RightFoot", "RightFoot", "RightFoot", "right_ankle", "ankle_r"),
  "right_toe": ("RightToe", "RightToeBase", "RightToeBase", "RightToeBase", "right_foot", "toe_r"),
  "waist": ("Spine", "Spine1", "Spine", "Spine", "spine1", "upper_body"),
  "chest": ("Spine2", "Chest", "Spine3", "Spine4", "spine3", "upper_body2"),
  "neck": ("Neck", "Neck1", "Neck", "Neck", "neck", "neck"),
  "head": ("Head", "Head", "Head", "Head", "head", "head"),
  "left_shoulder": ("LeftArm", "LeftArm", "LeftArm", "LeftArm", "left_shoulder", "arm_twist_l"),
  "left_elbow": ("LeftForeArm", "LeftForeArm", "LeftForeArm", "LeftForeArm", "left_elbow", "wrist_twist_l"),
  "left_hand": ("LeftHand", "LeftHand", "LeftHand", "LeftHand", "left_wrist", "wrist_l"),
  "right_shoulder": ("RightArm", "RightArm", "RightArm", "RightArm", "right_shoulder", "arm_twist_r"),
  "right_elbow": ("RightForeArm", "RightForeArm", "RightForeArm", "RightForeArm", "right_elbow", "wrist_twist_r"),
  "right_hand": ("RightHand", "RightHand", "RightHand", "RightHand", "right_wrist", "wrist_r"),
}
BODY19 = {name: {body: joints[i] for body, joints in _JOINTS.items()} for i, name in enumerate(_SKELETONS)}
BODY19_FALLBACK: dict[str, dict[str, str]] = {"hiphi": {"chest": "Spine1"}}


def body19_joints(human: Human, bodies: Iterable[str]) -> list[int]:
  names, fallback = BODY19[human.skeleton], BODY19_FALLBACK.get(human.skeleton, {})
  return [human.names.index(names[body] if names[body] in human.names else fallback[body]) for body in bodies]
