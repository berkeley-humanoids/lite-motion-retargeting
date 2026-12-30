"""Clean up a fitted SMPL-X person: take out the jitter of the fit, and put the resting feet on the floor."""

from dataclasses import replace

import numpy as np
from scipy.ndimage import gaussian_filter1d, maximum_filter1d
from scipy.signal import butter, sosfiltfilt
from scipy.spatial.transform import Rotation

from .human import Human, matrices, runs, wxyz

LEGS = tuple(tuple(f"{side}_{joint}" for joint in ("hip", "knee", "ankle", "foot")) for side in ("left", "right"))
REST_WINDOW = 1 / 3
REST_SLIDE = 0.025
REST_HEIGHTS = (-0.20, 0.08)
FLAT_TILT, RAISED_TILT = np.radians(15.0), np.radians(25.0)
SMOOTH = 0.04
DROP_SMOOTH = 0.1
STEADY = 0.5
REACH = 0.998
KNEE_BIAS = 0.02


def smooth_poses(human: Human, cutoff: float) -> Human:
  """Low-pass the pelvis path and the body rotations at `cutoff` Hz without delay. The bone lengths stay."""
  low_pass = butter(2, cutoff, fs=human.fps, output="sos")
  quat = human.quat.astype(np.float64)
  signs = np.where(np.sum(quat[1:] * quat[:-1], axis=-1, keepdims=True) < 0.0, -1.0, 1.0)
  quat[1:] *= np.cumprod(signs, axis=0)
  quat = _unit(sosfiltfilt(low_pass, quat, axis=0))
  turn = matrices(quat) @ np.swapaxes(matrices(human.rest_quat), 1, 2)
  pos = human.pos.astype(np.float64)
  pos[:, 0] = sosfiltfilt(low_pass, pos[:, 0], axis=0)
  for joint in range(1, len(human.names)):
    parent = human.parents[joint]
    pos[:, joint] = pos[:, parent] + turn[:, parent] @ (human.rest_pos[joint] - human.rest_pos[parent])
  return replace(human, pos=pos, quat=quat)


def _unit(vector: np.ndarray) -> np.ndarray:
  return vector / np.linalg.norm(vector, axis=-1, keepdims=True)


def _across(vector: np.ndarray, axis: np.ndarray) -> np.ndarray:
  return vector - np.sum(vector * axis, axis=-1, keepdims=True) * axis


def _frame(along: np.ndarray, normal: np.ndarray) -> np.ndarray:
  along = _unit(along)
  normal = _unit(_across(normal, along))
  return np.stack([along, normal, np.cross(along, normal)], axis=-1)


def resting(toe: np.ndarray, rest_height: float, fps: float) -> np.ndarray:
  half = max(1, round(REST_WINDOW * fps / 2))
  padded = np.pad(toe[:, :2], ((half, half), (0, 0)), mode="edge")
  slide = np.linalg.norm(padded[2 * half :] - padded[: -2 * half], axis=1)
  height = toe[:, 2] - rest_height
  return (slide < REST_SLIDE) & (height > REST_HEIGHTS[0]) & (height < REST_HEIGHTS[1])


def _foot_target(
  ankle: np.ndarray, toe: np.ndarray, turn: np.ndarray, rest_height: float, fps: float
) -> tuple[np.ndarray, np.ndarray]:
  """The ankle position and the turn of the foot that steady it, put its toes on the floor and flatten a slight tilt."""
  up = turn[:, :, 1]
  tilt = np.arccos(np.clip(up[:, 2], -1.0, 1.0))
  axis = np.cross(up, [0.0, 0.0, 1.0])
  axis /= np.maximum(np.linalg.norm(axis, axis=1, keepdims=True), 1e-9)
  flat = np.clip((RAISED_TILT - tilt) / (RAISED_TILT - FLAT_TILT), 0.0, 1.0)
  vector = axis * (tilt * flat)[:, None]
  reach = np.einsum("tij,tj->ti", Rotation.from_rotvec(vector).as_matrix(), toe - ankle)
  still = resting(toe, rest_height, fps)
  goal = toe.copy()
  goal[:, 2] = rest_height
  for a, b in runs(still):
    goal[a:b, :2] = gaussian_filter1d(toe[a:b, :2], STEADY * fps, axis=0, mode="nearest")
  change = np.concatenate([vector, goal - reach - ankle], axis=1)

  frames, known = np.arange(len(toe)), np.flatnonzero(still)
  if len(known) == 0:
    return ankle, np.broadcast_to(np.eye(3), turn.shape)
  change = np.stack([np.interp(frames, known, change[known, column]) for column in range(6)], axis=1)
  change = gaussian_filter1d(change, SMOOTH * fps, axis=0, mode="nearest")
  return ankle + change[:, 3:], Rotation.from_rotvec(change[:, :3]).as_matrix()


def plant_feet(human: Human) -> Human:
  """Correct the place and tilt of resting feet with the legs. The upper body only sinks where a leg is too short."""
  pos, turn = human.pos.astype(np.float64), matrices(human.quat).astype(np.float64)
  legs = [[human.names.index(name) for name in leg] for leg in LEGS]
  targets, drop = [], np.zeros(len(pos))
  for hip, knee, ankle, foot in legs:
    target, change = _foot_target(pos[:, ankle], pos[:, foot], turn[:, ankle], human.rest_pos[foot, 2], human.fps)
    lengths = [np.linalg.norm(pos[0, b] - pos[0, a]) for a, b in ((hip, knee), (knee, ankle))]
    offset = pos[:, hip] - target
    height = np.sqrt(np.maximum((REACH * sum(lengths)) ** 2 - np.sum(offset[:, :2] ** 2, axis=1), 0.0))
    drop = np.maximum(drop, offset[:, 2] - height)
    targets.append((target, change, lengths))
  smooth = DROP_SMOOTH * human.fps
  drop = gaussian_filter1d(maximum_filter1d(drop, 2 * round(2 * smooth) + 1), smooth, mode="nearest")

  new_pos, new_turn = pos.copy(), turn.copy()
  new_pos[..., 2] -= drop[:, None]
  for (hip, knee, ankle, foot), (target, change, (thigh, shin)) in zip(legs, targets):
    line = _unit(pos[:, ankle] - pos[:, hip])
    # A straight leg has no bend direction, so lean on the front of the thigh.
    bend = _across(pos[:, knee] - pos[:, hip] + KNEE_BIAS * turn[:, hip, :, 2], line)
    normal = np.cross(line, _unit(bend))
    start = new_pos[:, hip]
    length = np.linalg.norm(target - start, axis=1, keepdims=True)
    line = (target - start) / length
    length = np.clip(length, abs(thigh - shin) + 1e-3, REACH * (thigh + shin))
    new_normal = _unit(_across(normal, line))
    along = (thigh**2 - shin**2 + length**2) / (2.0 * length)
    aside = np.sqrt(np.maximum(thigh**2 - along**2, 0.0))
    new_pos[:, knee] = start + along * line + aside * np.cross(new_normal, line)
    new_pos[:, ankle] = start + length * line
    new_pos[:, foot] = new_pos[:, ankle] + np.einsum("tij,tj->ti", change, pos[:, foot] - pos[:, ankle])
    for joint, child in ((hip, knee), (knee, ankle)):
      before = _frame(pos[:, child] - pos[:, joint], normal)
      after = _frame(new_pos[:, child] - new_pos[:, joint], new_normal)
      new_turn[:, joint] = after @ np.swapaxes(before, 1, 2) @ turn[:, joint]
    for joint in (ankle, foot):
      new_turn[:, joint] = change @ turn[:, joint]
  return replace(human, pos=new_pos, quat=wxyz(new_turn))
