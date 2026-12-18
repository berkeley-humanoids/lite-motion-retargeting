from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from ..human import Base

BVH_TO_WORLD = np.array([[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])


@dataclass
class Bvh:
  names: list[str]
  parents: np.ndarray
  offsets: np.ndarray
  channels: list[list[str]]
  values: np.ndarray
  frame_time: float


def read_bvh(path: Path) -> Bvh:
  names, parents, offsets, channels, stack = [], [], [], [], []
  in_end_site = False
  lines = path.read_text().splitlines()
  motion = next((i for i, line in enumerate(lines) if line.strip().startswith("MOTION")), None)
  if motion is None:
    raise ValueError(f"{path}: no MOTION section")
  for tokens in map(str.split, lines[:motion]):
    if not tokens:
      continue
    if tokens[0] in ("ROOT", "JOINT"):
      names.append(tokens[1])
      parents.append(stack[-1] if stack else -1)
    elif tokens[0] == "End":
      in_end_site = True
    elif tokens[0] == "{" and not in_end_site:
      stack.append(len(names) - 1)
    elif tokens[0] == "}":
      if in_end_site:
        in_end_site = False
      else:
        stack.pop()
    elif tokens[0] == "OFFSET" and not in_end_site:
      offsets.append([float(value) for value in tokens[1:4]])
    elif tokens[0] == "CHANNELS":
      channels.append(tokens[2:])
  frames = int(lines[motion + 1].split()[1])
  frame_time = float(lines[motion + 2].split()[2])
  values = np.loadtxt(lines[motion + 3 : motion + 3 + frames], dtype=np.float64, ndmin=2)
  return Bvh(names, np.asarray(parents), np.asarray(offsets) / 100.0, channels, values, frame_time)


def forward_kinematics(bvh: Bvh, values: np.ndarray, to_world: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
  frames = len(values)
  rotations = np.empty((frames, len(bvh.names), 3, 3))
  positions = np.empty((frames, len(bvh.names), 3))
  column = 0
  for joint, parent in enumerate(bvh.parents):
    local_pos = np.broadcast_to(bvh.offsets[joint], (frames, 3)).copy()
    axes, angles = "", []
    for channel in bvh.channels[joint]:
      if channel.endswith("position"):
        local_pos[:, "XYZ".index(channel[0])] = values[:, column] / 100.0
      else:
        axes += channel[0]
        angles.append(values[:, column])
      column += 1
    local_rotation = Rotation.from_euler(axes, np.stack(angles, axis=1), degrees=True).as_matrix()
    if parent < 0:
      rotations[:, joint], positions[:, joint] = local_rotation, local_pos
    else:
      rotations[:, joint] = rotations[:, parent] @ local_rotation
      positions[:, joint] = positions[:, parent] + np.einsum("tij,tj->ti", rotations[:, parent], local_pos)
  return to_world @ rotations, positions @ to_world.T


def bvh_base(bvh: Bvh, first: int, frames: int) -> Base:
  info = {
    "joint_names": bvh.names,
    "parent_names": [bvh.names[parent] if parent >= 0 else "" for parent in bvh.parents],
    "offsets_m": bvh.offsets.reshape(-1),
    "channels": [" ".join(channels) for channels in bvh.channels],
    "frame_time_s": bvh.frame_time,
    "first_frame": first,
  }
  return Base(info, {"values": bvh.values[first : first + frames]}, 1.0 / bvh.frame_time)
