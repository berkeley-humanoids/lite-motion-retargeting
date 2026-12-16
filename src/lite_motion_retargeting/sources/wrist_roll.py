"""Undo the rolls of the forearms and hands of RoboMoCap that its markers cause.

Each wrist and each hand carries two markers, one at the thumb side and one at the little-finger side. On some recording
days an actor wore them swapped, or the capture software swapped their labels, for a whole session or for a part of it.
Nokov then solves the forearm, the hand, or both, half a turn around the axis of the forearm. On two days the markers
sat a quarter turn off, forward on the wrist and backward on the hand. The joint positions stay right.

The elbow tells the two cases apart. It is a hinge, so the shoulder, elbow and wrist of a bent arm give the plane of the
elbow without any marker of the wrist. From this plane, anatomy lets the forearm and the hand roll about a quarter turn
each way, and lets the hand twist little against the forearm. A Viterbi path over the session picks the roll error of
each instant from ERRORS. It changes the error only at a price, which is low where the hand turns faster than a person
can.
"""

import numpy as np
from scipy.spatial.transform import Rotation

# degrees. The roll errors of the (forearm, hand).
ERRORS = np.array([[0.0, 0.0], [180.0, 180.0], [0.0, 180.0], [180.0, 0.0], [76.0, -86.0]])
# s. The step of the path.
STEP = 0.1
# degrees. Mean and width of the roll of the forearm and of the hand from the elbow plane, and of the twist of the hand
# against the forearm, over the sessions without an error. 0 is the thumb up, with the forearm level.
FOREARM = (8.0, 40.0)
HAND = (-10.0, 40.0)
TWIST = (-12.0, 25.0)
# A deviation counts up to this many widths, so that a rare pose cannot outvote many common ones.
DEVIATION_CAP = 3.0
# degrees. Below this bend, the elbow plane is not known.
MIN_BEND = 35.0
# The cost of a step is this share of its squared deviation, because neighboring steps show the same pose.
STEP_WEIGHT = 0.1
# The price of a change of the error, and its price in a step where the hand or the forearm turns by JUMP degrees or
# more within JUMP_TIME s.
CHANGE = 12.0
CHANGE_AT_JUMP = 2.0
JUMP = 100.0
JUMP_TIME = 0.05


def _unit(vectors: np.ndarray) -> np.ndarray:
  return vectors / np.maximum(np.linalg.norm(vectors, axis=-1, keepdims=True), 1e-9)


def _wrap(degrees: np.ndarray) -> np.ndarray:
  return (degrees + 180.0) % 360.0 - 180.0


def _roll(rotation: np.ndarray, hinge: np.ndarray, forearm: np.ndarray) -> np.ndarray:
  """Return the (T,) roll, degrees, of the palm side of (T, 3, 3) rest-normalized rotations from the elbow hinge."""
  palm = -rotation[:, :, 2]
  palm = palm - np.sum(palm * forearm, axis=1, keepdims=True) * forearm
  return np.degrees(np.arctan2(np.sum(np.cross(hinge, palm) * forearm, axis=1), np.sum(hinge * palm, axis=1)))


def _turn(rotation: np.ndarray, frames: int) -> np.ndarray:
  """Return the (T,) turn, degrees, of (T, 3, 3) rotations from each frame to `frames` later."""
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
  """Return the (T,) index in ERRORS of the roll error of one arm in each frame.

  Args:
    shoulder, elbow, wrist: (T, 3) joint positions.
    forearm, hand: (T, 3, 3) rest-normalized world rotations.
    side: `left` or `right`.
  """
  sign = 1.0 if side == "left" else -1.0
  upper, lower = _unit(elbow - shoulder), _unit(wrist - elbow)
  hinge = np.cross(upper, lower)
  bend = np.degrees(np.arctan2(np.linalg.norm(hinge, axis=1), np.sum(upper * lower, axis=1)))
  hinge = sign * _unit(hinge)
  twist = Rotation.from_matrix(np.swapaxes(forearm, 1, 2) @ hand).as_quat()
  # One angle per frame, all about the axis that points along +y in the T-pose.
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
  # The turn of a jump can start in the step before the change.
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
  # Move each change to the frame of the fastest turn near it.
  fastest = np.maximum(_turn(forearm, 1), _turn(hand, 1))
  for change in np.flatnonzero(np.diff(path)) + 1:
    lo, hi = max((change - 2) * size, 0), min((change + 1) * size, len(angles))
    at = lo + int(np.argmax(fastest[lo:hi])) + 1
    state[lo:at], state[at:hi] = path[change - 1], path[change]
  return state


def undo(rotation: np.ndarray, error: np.ndarray) -> np.ndarray:
  """Return (T, 3, 3) rest-normalized rotations of a forearm or a hand without the (T,) roll `error`, degrees."""
  return rotation @ Rotation.from_euler("y", -error[:, None], degrees=True).as_matrix()
