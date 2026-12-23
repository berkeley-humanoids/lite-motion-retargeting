from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from .vmd import CAMERA_KEY_BYTES, MORPH_KEY_BYTES, bezier

BONE_KEY_BYTES = 111
HEADER_BYTES = 50
KEY = np.dtype(
  [
    ("frame", "<u4"),
    ("distance", "<f4"),
    ("target", "<f4", 3),
    ("angles", "<f4", 3),
    ("curve", "u1", (6, 4)),
    ("fov", "<u4"),
    ("orthographic", "u1"),
  ]
)
# The curve that eases each value: target x, y and z, the three angles, the distance and the field of view.
CURVE = np.array([0, 1, 2, 3, 3, 3, 4, 5])
assert KEY.itemsize == CAMERA_KEY_BYTES


@dataclass
class CameraKeys:
  frames: np.ndarray
  values: np.ndarray
  curves: np.ndarray


def read_camera_keys(path: Path) -> CameraKeys:
  data = path.read_bytes()
  if not data.startswith(b"Vocaloid Motion Data 0002"):
    raise ValueError(f"{path}: not a VMD file")
  offset = HEADER_BYTES
  for size in (BONE_KEY_BYTES, MORPH_KEY_BYTES):
    offset += 4 + size * int.from_bytes(data[offset : offset + 4], "little")
  rows = np.frombuffer(data, KEY, int.from_bytes(data[offset : offset + 4], "little"), offset + 4)
  if not len(rows):
    raise ValueError(f"{path}: no camera keys")
  if rows["orthographic"].any():
    raise ValueError(f"{path}: orthographic camera keys are not supported")
  rows = rows[np.argsort(rows["frame"], kind="stable")]
  rows = rows[np.r_[rows["frame"][1:] != rows["frame"][:-1], True]]
  values = np.column_stack([rows["target"], rows["angles"], rows["distance"], rows["fov"]]).astype(np.float64)
  # A curve is stored as x1, x2, y1, y2, and `bezier` takes x1, y1, x2, y2.
  return CameraKeys(rows["frame"].astype(np.int64), values, rows["curve"][:, :, [0, 2, 1, 3]])


def sample_camera(keys: CameraKeys, frames: np.ndarray) -> np.ndarray:
  """Target, angles, distance and field of view at `frames`. Keys on two successive frames are a cut, not a move."""
  if len(keys.frames) == 1:
    return np.repeat(keys.values, len(frames), 0)
  segment = np.clip(np.searchsorted(keys.frames, frames + 1e-6, side="right") - 1, 0, len(keys.frames) - 2)
  gap = keys.frames[segment + 1] - keys.frames[segment]
  t = np.clip((frames - keys.frames[segment]) / gap, 0.0, 1.0)
  t = np.where(gap == 1, np.floor(t + 1e-6), t)
  curves = keys.curves[segment + 1]
  weight = np.stack([bezier(curves[:, curve], t) for curve in range(6)], axis=1)[:, CURVE]
  return keys.values[segment] + (keys.values[segment + 1] - keys.values[segment]) * weight


def camera_pose(values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
  """Eye position in motion units and rotation (x right, y down, z forward), in a z-up frame that faces +x.

  MMD turns the camera about its target: roll, then pitch, then yaw, in a left-handed y-up frame that faces -z.
  """
  target, (pitch, yaw, roll), distance = values[:, :3], values[:, 3:6].T, values[:, 6]
  # Swapping y and z gives a right-handed z-up frame that faces -y, in which the angles keep their sign.
  turn = Rotation.from_euler("ZXY", np.column_stack([yaw, pitch, roll])).as_matrix()
  to_world = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
  right, forward, up = np.moveaxis(to_world @ turn, 2, 0)
  return target[:, [0, 2, 1]] @ to_world.T + distance[:, None] * forward, np.stack([right, -up, forward], axis=2)
