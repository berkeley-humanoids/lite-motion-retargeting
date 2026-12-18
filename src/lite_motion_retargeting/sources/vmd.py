import struct
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

MORPH_KEY_BYTES = 23
CAMERA_KEY_BYTES = 61
LIGHT_KEY_BYTES = 28
SHADOW_KEY_BYTES = 9
IK_KEY = struct.Struct("<IBI")
IK_SWITCH = struct.Struct("<20s?")


@dataclass
class Vmd:
  model: str
  keys: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]
  ik: dict[str, tuple[np.ndarray, np.ndarray]]
  frames: int


def _decode_name(raw: bytes) -> str:
  return raw.split(b"\0")[0].decode("cp932", "replace")


def read_vmd(path: Path) -> Vmd:
  data = path.read_bytes()
  if not data.startswith(b"Vocaloid Motion Data 0002"):
    raise ValueError(f"{path}: not a VMD file")
  count, offset = struct.unpack_from("<I", data, 50)[0], 54
  row = np.dtype([("name", "S15"), ("frame", "<u4"), ("pos", "<f4", 3), ("quat", "<f4", 4), ("curve", "u1", 64)])
  rows = np.frombuffer(data, row, count, offset)
  offset += row.itemsize * count
  names = np.array([_decode_name(name) for name in rows["name"]])
  keys = {}
  for name in np.unique(names):
    keyed = rows[names == name]
    keyed = keyed[np.argsort(keyed["frame"], kind="stable")]
    keyed = keyed[np.r_[keyed["frame"][1:] != keyed["frame"][:-1], True]]
    keys[str(name)] = (keyed["frame"].astype(np.int64), keyed["pos"], keyed["quat"], keyed["curve"][:, :16])
  ik: dict[str, tuple[list, list]] = {}
  for size in (MORPH_KEY_BYTES, CAMERA_KEY_BYTES, LIGHT_KEY_BYTES, SHADOW_KEY_BYTES):
    if offset + 4 > len(data):
      break
    offset += 4 + size * struct.unpack_from("<I", data, offset)[0]
  if offset + 4 <= len(data):
    key_count = struct.unpack_from("<I", data, offset)[0]
    offset += 4
    for _ in range(key_count):
      frame, _, states = IK_KEY.unpack_from(data, offset)
      offset += IK_KEY.size
      for _ in range(states):
        raw_name, enabled = IK_SWITCH.unpack_from(data, offset)
        offset += IK_SWITCH.size
        times, switches = ik.setdefault(_decode_name(raw_name), ([], []))
        times.append(frame)
        switches.append(enabled)
  if not keys:
    raise ValueError(f"{path}: no bone keys")
  last = max(int(frames[-1]) for frames, *_ in keys.values())
  return Vmd(_decode_name(data[30:50]), keys, {k: (np.array(f), np.array(s)) for k, (f, s) in ik.items()}, last + 1)


def bezier(curve: np.ndarray, t: np.ndarray) -> np.ndarray:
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
  times, pos, quat, curve = keys
  if len(times) == 1:
    return np.repeat(pos.astype(np.float64), len(frames), 0), np.repeat(quat.astype(np.float64), len(frames), 0)
  segment = np.clip(np.searchsorted(times, frames, side="right") - 1, 0, len(times) - 2)
  t = np.clip((frames - times[segment]) / (times[segment + 1] - times[segment]), 0.0, 1.0)
  points = curve[segment + 1].reshape(-1, 4, 4)
  weight = np.stack([bezier(points[:, :, axis], t) for axis in range(4)], axis=1)
  start, end = pos[segment].astype(np.float64), pos[segment + 1].astype(np.float64)
  first = Rotation.from_quat(quat[segment].astype(np.float64))
  turn = (first.inv() * Rotation.from_quat(quat[segment + 1].astype(np.float64))).as_rotvec()
  rotation = first * Rotation.from_rotvec(turn * weight[:, 3:])
  return start + (end - start) * weight[:, :3], rotation.as_quat()
