import numpy as np
from scipy.spatial.transform import Rotation

ERRORS = np.array([[0.0, 0.0], [180.0, 180.0], [0.0, 180.0], [180.0, 0.0], [76.0, -86.0]])
STEP = 0.1
FOREARM = (8.0, 40.0)
HAND = (-10.0, 40.0)
TWIST = (-12.0, 25.0)
DEVIATION_CAP = 3.0
MIN_BEND = 35.0
STEP_WEIGHT = 0.1
CHANGE = 12.0
CHANGE_AT_JUMP = 2.0
JUMP = 100.0
JUMP_TIME = 0.05


def _unit(vectors: np.ndarray) -> np.ndarray:
  return vectors / np.maximum(np.linalg.norm(vectors, axis=-1, keepdims=True), 1e-9)


def _wrap(degrees: np.ndarray) -> np.ndarray:
  return (degrees + 180.0) % 360.0 - 180.0


def _roll(rotation: np.ndarray, hinge: np.ndarray, forearm: np.ndarray) -> np.ndarray:
  palm = -rotation[:, :, 2]
  palm = palm - np.sum(palm * forearm, axis=1, keepdims=True) * forearm
  return np.degrees(np.arctan2(np.sum(np.cross(hinge, palm) * forearm, axis=1), np.sum(hinge * palm, axis=1)))


def _turn(rotation: np.ndarray, frames: int) -> np.ndarray:
  relative = np.einsum("tji,tjk->tik", rotation[:-frames], rotation[frames:])
  cos = (np.trace(relative, axis1=1, axis2=2) - 1.0) / 2.0
  return np.r_[np.degrees(np.arccos(np.clip(cos, -1.0, 1.0))), np.zeros(frames)]


def roll_errors(
  shoulder: np.ndarray,
  elbow: np.ndarray,
  wrist: np.ndarray,
  forearm: np.ndarray,
  hand: np.ndarray,
  side: str,
  fps: float,
) -> np.ndarray:
  sign = 1.0 if side == "left" else -1.0
  upper, lower = _unit(elbow - shoulder), _unit(wrist - elbow)
  hinge = np.cross(upper, lower)
  bend = np.degrees(np.arctan2(np.linalg.norm(hinge, axis=1), np.sum(upper * lower, axis=1)))
  hinge = sign * _unit(hinge)
  twist = Rotation.from_matrix(np.swapaxes(forearm, 1, 2) @ hand).as_quat()
  angles = np.stack(
    [
      sign * _roll(forearm, hinge, lower),
      sign * _roll(hand, hinge, lower),
      np.degrees(2.0 * np.arctan2(twist[:, 1], twist[:, 3])),
    ],
    axis=1,
  )
  errors = np.column_stack([ERRORS, ERRORS[:, 1] - ERRORS[:, 0]])
  mean, width = np.transpose([FOREARM, HAND, TWIST])
  deviation = np.minimum(np.abs(_wrap(angles[:, None] - errors - mean)) / width, DEVIATION_CAP) ** 2 / 2.0
  deviation[bend < MIN_BEND, :, :2] = 0.0
  size = max(round(STEP * fps), 1)
  starts = np.arange(0, len(angles), size)
  cost = STEP_WEIGHT / size * np.add.reduceat(deviation.sum(axis=2), starts)
  frames = max(round(JUMP_TIME * fps), 1)
  turn = np.maximum(_turn(forearm, frames), _turn(hand, frames))
  jump = np.maximum.reduceat(turn, starts) > JUMP
  jump |= np.r_[False, jump[:-1]]

  total, came_from = cost[0].copy(), np.zeros(cost.shape, dtype=int)
  for step in range(1, len(cost)):
    price = CHANGE_AT_JUMP if jump[step] else CHANGE
    best = int(np.argmin(total))
    stay = total <= total[best] + price
    came_from[step] = np.where(stay, np.arange(len(ERRORS)), best)
    total = np.where(stay, total, total[best] + price) + cost[step]
  path = np.empty(len(cost), dtype=int)
  path[-1] = int(np.argmin(total))
  for step in range(len(cost) - 1, 0, -1):
    path[step - 1] = came_from[step, path[step]]
  state = np.repeat(path, size)[: len(angles)]
  fastest = np.maximum(_turn(forearm, 1), _turn(hand, 1))
  for change in np.flatnonzero(np.diff(path)) + 1:
    lo, hi = max((change - 2) * size, 0), min((change + 1) * size, len(angles))
    at = lo + int(np.argmax(fastest[lo:hi])) + 1
    state[lo:at], state[at:hi] = path[change - 1], path[change]
  return state


def undo(rotation: np.ndarray, error: np.ndarray) -> np.ndarray:
  return rotation @ Rotation.from_euler("y", -error[:, None], degrees=True).as_matrix()
