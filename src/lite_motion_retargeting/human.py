"""One take of a source, as the source and human layers hold it.

The human layer puts every source in one world: z up, metres, right-handed, the floor at z = 0. It keeps every joint
of the source skeleton, under its own name, as a body: the frame of the joint, in the world. Its rest pose is the
T-pose: on the floor, facing +x, left arm along +y, palms down. A rest-normalized rotation, the world rotation of a body
times the inverse of its rest rotation, is the identity in the T-pose for every source.
"""

from collections.abc import Iterable
from dataclasses import dataclass, field

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.spatial.transform import Rotation, RotationSpline, Slerp


@dataclass
class Human:
  """The bodies of one take at the source rate.

  Attributes:
    skeleton: The skeleton family, which names the joints: `lafan1`, `soma`, `nokov`, `smplx`, `hiphi` or `mmd`.
    names: (J,) body names.
    parents: (J,) index of the parent of each body, -1 for the root.
    rest_pos: (J, 3) T-pose positions, m.
    rest_quat: (J, 4) T-pose world rotations, wxyz.
    fps: Source rate, Hz.
    pos: (T, J, 3) world positions, m.
    quat: (T, J, 4) world rotations, wxyz.
    filled: (T,) frames that the reader filled, because the source had no pose or a wrong pose there.
  """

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
    """Return the (T, B, 4) wxyz rest-normalized rotations of `bodies`."""
    index = [self.names.index(body) for body in bodies]
    rotation = matrices(self.quat[:, index]) @ np.swapaxes(matrices(self.rest_quat[index]), -1, -2)
    return wxyz(rotation)


@dataclass
class Objects:
  """The objects of one take at the source rate, on the frames of its human.

  Attributes:
    names: (N,) object names.
    types: (N,) object types, which name the meshes of the dataset.
    pos: (N, T, 3) world positions of the mesh frame, m, NaN where there is no pose.
    quat: (N, T, 4) world rotations, wxyz, NaN where there is no pose.
    valid: (N, T) frames with a pose.
    held_by: (N, T) 0 none, 1 left hand, 2 right hand, 3 both hands.
    box_center: (N, 3) center of the box around the mesh, in the mesh frame, m. NaN for an object with no mesh.
    box_size: (N, 3) size of that box, m.
    markers: (N, T, K, 3) the markers of each object, NaN where unseen.
    scale: (N,) mesh scale, for a source that scales its meshes (OMOMO).
    state: (N, T) track state after the repair: 0 tracked, 1 resting, 2 pinned to the hands, 3 lost.
  """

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
  """The take as its source publishes it.

  Attributes:
    info: Static facts, such as the joints and offsets of a BVH skeleton.
    channels: Arrays with one row per source frame, from the first frame of the human layer.
    fps: Source rate, Hz.
  """

  info: dict
  channels: dict[str, np.ndarray]
  fps: float


@dataclass
class Labels:
  """What a source says about a take, beside the motion.

  Attributes:
    text: The task over time, as (start in s, text) pairs. Each text holds until the next one.
    group: The key that sets the split. Takes of one group get one split, so a test take has no near copy in training.
    flags: Facts that filter the take: `mirror` and `keyword_ok`.
    split: The split that the source gives, if it gives one.
    trials: Annotated trials as (start in s, end in s, task). The time outside them is a reset.
    properties: Other facts of the take, such as its category.
  """

  text: list[tuple[float, str]]
  group: str
  flags: dict[str, bool]
  split: str | None = None
  trials: list[tuple[float, float, str]] = field(default_factory=list)
  properties: dict = field(default_factory=dict)


@dataclass
class Take:
  base: Base
  human: Human
  objects: Objects | None
  labels: Labels


def matrices(quat: np.ndarray) -> np.ndarray:
  """Convert (..., 4) wxyz quaternions to (..., 3, 3) rotation matrices."""
  flat = quat.reshape(-1, 4).astype(np.float64)[:, [1, 2, 3, 0]]
  return Rotation.from_quat(flat).as_matrix().reshape(*quat.shape[:-1], 3, 3)


def wxyz(rotation: np.ndarray) -> np.ndarray:
  """Convert (..., 3, 3) rotation matrices to (..., 4) wxyz quaternions with w >= 0."""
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
  """Return the (F, B, 3, 3) world rotations and (F, B, 3) positions of `joints` at fractional source frames.

  The interpolation follows the skeleton. Each local rotation takes a rotation spline (continuous angular velocity and
  acceleration), each root position a cubic spline, and the offset of each joint in the frame of its parent moves
  linearly. Forward kinematics then gives the world poses. Bone lengths hold between frames, and velocities stay
  continuous at the source frames, so a 30 Hz source on the 50 Hz robot clock has no kink at each source frame. Only
  the frames [lo, hi) enter the splines, and only `joints` and their ancestors are computed.

  Args:
    frames: (F,) fractional source frames in [lo, hi - 1].
    joints: Indexes of the bodies to return.
  """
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
  """Return the runs of true values of a (T,) mask as (start, stop) frame pairs."""
  edges = np.flatnonzero(np.diff(np.r_[0, mask.astype(np.int8), 0]))
  return list(zip(edges[::2].tolist(), edges[1::2].tolist()))


def fill_gaps(rotations: np.ndarray, positions: np.ndarray, gap: np.ndarray) -> None:
  """Fill the (T,) `gap` frames of (T, J, 3, 3) rotations and (T, J, 3) positions in place.

  Positions interpolate linearly and rotations by slerp. A frame before the first known frame, or after the last,
  takes the pose of that frame.
  """
  if not gap.any():
    return
  frames = np.arange(len(gap))
  known = frames[~gap]
  times = frames[gap].clip(known[0], known[-1])
  for joint in range(rotations.shape[1]):
    rotations[gap, joint] = Slerp(known, Rotation.from_matrix(rotations[~gap, joint]))(times).as_matrix()
    for axis in range(3):
      positions[gap, joint, axis] = np.interp(times, known, positions[~gap, joint, axis])


def rest_positions(parents: np.ndarray, offsets: np.ndarray, rest_rotation: np.ndarray, floor: list[int]) -> np.ndarray:
  """Return (J, 3) T-pose positions from (J, 3) offsets in the parent frame and (J, 3, 3) T-pose world rotations.

  The lowest of the `floor` joints stands on the floor, and the root stands above the origin.
  """
  pos = np.zeros((len(parents), 3))
  for joint, parent in enumerate(parents):
    if parent >= 0:
      pos[joint] = pos[parent] + rest_rotation[parent] @ offsets[joint]
  pos[:, 2] -= pos[floor, 2].min()
  return pos


# The joint of each skeleton family at each of the 19 bodies of omniroto's body19 reader (`roto.omni.body19.BODIES`).
# A body19 body is the frame at a joint that turns with the segment below it: `left_knee` sits at the knee and turns
# with the shin.
BODY19: dict[str, dict[str, str]] = {
  "lafan1": {
    "pelvis": "Hips",
    "left_hip": "LeftUpLeg",
    "left_knee": "LeftLeg",
    "left_foot": "LeftFoot",
    "left_toe": "LeftToe",
    "right_hip": "RightUpLeg",
    "right_knee": "RightLeg",
    "right_foot": "RightFoot",
    "right_toe": "RightToe",
    "waist": "Spine",
    "chest": "Spine2",
    "neck": "Neck",
    "head": "Head",
    "left_shoulder": "LeftArm",
    "left_elbow": "LeftForeArm",
    "left_hand": "LeftHand",
    "right_shoulder": "RightArm",
    "right_elbow": "RightForeArm",
    "right_hand": "RightHand",
  },
  "soma": {
    "pelvis": "Hips",
    "left_hip": "LeftLeg",
    "left_knee": "LeftShin",
    "left_foot": "LeftFoot",
    "left_toe": "LeftToeBase",
    "right_hip": "RightLeg",
    "right_knee": "RightShin",
    "right_foot": "RightFoot",
    "right_toe": "RightToeBase",
    "waist": "Spine1",
    "chest": "Chest",
    "neck": "Neck1",
    "head": "Head",
    "left_shoulder": "LeftArm",
    "left_elbow": "LeftForeArm",
    "left_hand": "LeftHand",
    "right_shoulder": "RightArm",
    "right_elbow": "RightForeArm",
    "right_hand": "RightHand",
  },
  "nokov": {
    "pelvis": "Hips",
    "left_hip": "LeftUpLeg",
    "left_knee": "LeftLeg",
    "left_foot": "LeftFoot",
    "left_toe": "LeftToeBase",
    "right_hip": "RightUpLeg",
    "right_knee": "RightLeg",
    "right_foot": "RightFoot",
    "right_toe": "RightToeBase",
    "waist": "Spine",
    "chest": "Spine3",
    "neck": "Neck",
    "head": "Head",
    "left_shoulder": "LeftArm",
    "left_elbow": "LeftForeArm",
    "left_hand": "LeftHand",
    "right_shoulder": "RightArm",
    "right_elbow": "RightForeArm",
    "right_hand": "RightHand",
  },
  # The HiPHI clavicles hang from Spine4, and Neck1 turns with the neck.
  "hiphi": {
    "pelvis": "Hips",
    "left_hip": "LeftUpLeg",
    "left_knee": "LeftLeg",
    "left_foot": "LeftFoot",
    "left_toe": "LeftToeBase",
    "right_hip": "RightUpLeg",
    "right_knee": "RightLeg",
    "right_foot": "RightFoot",
    "right_toe": "RightToeBase",
    "waist": "Spine",
    "chest": "Spine4",
    "neck": "Neck",
    "head": "Head",
    "left_shoulder": "LeftArm",
    "left_elbow": "LeftForeArm",
    "left_hand": "LeftHand",
    "right_shoulder": "RightArm",
    "right_elbow": "RightForeArm",
    "right_hand": "RightHand",
  },
  # The SMPL-X `left_foot` is the ball of the foot, and `left_ankle` the ankle.
  "smplx": {
    "pelvis": "pelvis",
    "left_hip": "left_hip",
    "left_knee": "left_knee",
    "left_foot": "left_ankle",
    "left_toe": "left_foot",
    "right_hip": "right_hip",
    "right_knee": "right_knee",
    "right_foot": "right_ankle",
    "right_toe": "right_foot",
    "waist": "spine1",
    "chest": "spine3",
    "neck": "neck",
    "head": "head",
    "left_shoulder": "left_shoulder",
    "left_elbow": "left_elbow",
    "left_hand": "left_wrist",
    "right_shoulder": "right_shoulder",
    "right_elbow": "right_elbow",
    "right_hand": "right_wrist",
  },
  # An MMD twist bone sits on the joint that it turns about, so the twist bones carry the turn of the arm about its
  # axis: `arm_twist` at the shoulder and `wrist_twist` at the elbow.
  "mmd": {
    "pelvis": "lower_body",
    "left_hip": "leg_l",
    "left_knee": "knee_l",
    "left_foot": "ankle_l",
    "left_toe": "toe_l",
    "right_hip": "leg_r",
    "right_knee": "knee_r",
    "right_foot": "ankle_r",
    "right_toe": "toe_r",
    "waist": "upper_body",
    "chest": "upper_body2",
    "neck": "neck",
    "head": "head",
    "left_shoulder": "arm_twist_l",
    "left_elbow": "wrist_twist_l",
    "left_hand": "wrist_l",
    "right_shoulder": "arm_twist_r",
    "right_elbow": "wrist_twist_r",
    "right_hand": "wrist_r",
  },
}
# The joint of a body when the skeleton lacks the joint of BODY19. Some HiPHI takes have a short spine, Spine and
# Spine1, and their clavicles hang from Spine1.
BODY19_FALLBACK: dict[str, dict[str, str]] = {"hiphi": {"chest": "Spine1"}}


def body19_joints(human: Human, bodies: Iterable[str]) -> list[int]:
  """Return the index of the joint of each body of omniroto's body19 reader in the skeleton of `human`."""
  names, fallback = BODY19[human.skeleton], BODY19_FALLBACK.get(human.skeleton, {})
  return [human.names.index(names[body] if names[body] in human.names else fallback[body]) for body in bodies]
