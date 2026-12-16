"""Repair the object poses of a take where the tracker lost the object, from the hands that hold it.

A bad frame has no valid pose, or a pose that stays still while a hand holds the object and moves: there the tracker
froze. Each run of bad frames between two good frames is a gap, and gets one track state:

- resting: no hand held the object at either edge, and it moved at most REST_MOVE and turned at most REST_TURN. The
  pose blends between the two edges.
- pinned: a hand frame (left, right, or both hands) explains the move. The pose of the object in that frame is measured
  at both edges and blends across the gap. With a hold at one edge only, the object rests until the hand reaches it
  (pick up), or rides the hand until it reaches its new pose (put down).
- carried: no hand held the object at either edge, because its markers were hidden from before the pick up until after
  the put down. The object rests at its old pose until a hand frame reaches it, rides that frame, and rests at its new
  pose. The grasp, the pose of the object in the hand frame, must be the same at the pick up and at the put down.
- lost: nothing explains the move. The pose blends in the world.

A run of bad frames at the start or the end of a take rests at the nearest good pose if no hand holds the object near
it, and is lost if one does. On 1,468 RoboMoCap segments, hidden windows of good carries came back within 0.9 cm
(median) of the track for 1 s windows, and within 1.9 cm for 5 s windows.
"""

from dataclasses import replace

import numpy as np
from scipy.spatial.transform import Rotation, Slerp

from .human import Human, Objects, body19_joints, matrices, runs, wxyz

TRACKED, RESTING, PINNED, LOST = 0, 1, 2, 3
# The state of a carried object in the hands is PINNED, and RESTING before and after.

# s. A hold within this time of a gap edge counts for the gap.
EDGE = 0.5
# m and degrees. An object that moved and turned at most this much across a gap rests.
REST_MOVE = 0.05
REST_TURN = 15.0
# m and degrees. The pose of the object in the hand frame may change this much across a gap.
PIN_MOVE = 0.10
PIN_TURN = 45.0
# m/s, m/s and frames. A held object slower than the first while a hand moves faster than the second, for this many
# frames in a row, is frozen.
FROZEN_OBJECT = 0.02
FROZEN_HAND = 0.5
FROZEN_FRAMES = 3
# Hz and m. The search for a hidden carry tries pick ups and put downs at this rate, with the hands at most this far
# from the box around the object, or from its center if it has no box.
CARRY_RATE = 15.0
CARRY_REACH = 0.20
CARRY_REACH_NO_BOX = 0.60
# m and degrees. The grasp can change this much during a hidden carry.
CARRY_MOVE = 0.225
CARRY_TURN = 90.0
# The weights of a hidden carry: the distance of the hands from the object as a share of the reach, the speed of the
# hands (s/m), and the benefit of both hands, because they carry 93% of the objects. Set on half of 424 tracked carries
# that we hid, the rest gave a median error of 5 cm, and 3% without a carry.
CARRY_DISTANCE = 8.0
CARRY_SPEED = 4.0
CARRY_BOTH_HANDS = 2.0


def _angle(rotation_a: np.ndarray, rotation_b: np.ndarray) -> np.ndarray:
  cos = (np.trace(np.swapaxes(rotation_a, -1, -2) @ rotation_b, axis1=-2, axis2=-1) - 1.0) / 2.0
  return np.degrees(np.arccos(np.clip(cos, -1.0, 1.0)))


def _blend(rotation_a: np.ndarray, rotation_b: np.ndarray, weights: np.ndarray) -> np.ndarray:
  return Slerp([0.0, 1.0], Rotation.from_matrix(np.stack([rotation_a, rotation_b])))(weights).as_matrix()


def _relative(
  frame_pos: np.ndarray, frame_rotation: np.ndarray, pos: np.ndarray, rotation: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
  inverse = np.swapaxes(frame_rotation, -1, -2)
  return np.einsum("...ij,...j->...i", inverse, pos - frame_pos), inverse @ rotation


def hand_frames(human: Human) -> dict[int, tuple[np.ndarray, np.ndarray]]:
  """Return the frame of each `held_by` code: 1 left hand, 2 right hand, 3 both hands.

  A frame is a (T, 3) position and a (T, 3, 3) rotation. The frame of both hands does not use the hand rotations: its x
  axis points from the left hand to the right hand, and its z axis is the world z, made orthogonal to x.
  """
  hands = body19_joints(human, ("left_hand", "right_hand"))
  pos = human.pos[:, hands].astype(np.float64)
  rotation = matrices(human.quat[:, hands])
  x = pos[:, 1] - pos[:, 0]
  x /= np.linalg.norm(x, axis=-1, keepdims=True)
  y = np.cross(np.array([0.0, 0.0, 1.0]), x)
  y /= np.linalg.norm(y, axis=-1, keepdims=True)
  both = np.stack([x, y, np.cross(x, y)], axis=-1)
  return {1: (pos[:, 0], rotation[:, 0]), 2: (pos[:, 1], rotation[:, 1]), 3: (pos.mean(axis=1), both)}


def _fill_gap(
  a: int, b: int, pos: np.ndarray, rotation: np.ndarray, frames: dict, codes: tuple[int, int]
) -> tuple[np.ndarray, np.ndarray, int]:
  """Fill frames [a, b) from the good frames a - 1 and b, and return the positions, rotations and state."""
  n = b - a
  weights = (np.arange(n) + 1.0) / (n + 1.0)
  world_pos = pos[a - 1] + weights[:, None] * (pos[b] - pos[a - 1])
  world_rotation = _blend(rotation[a - 1], rotation[b], weights)
  before, after = codes
  if (
    not before
    and not after
    and np.linalg.norm(pos[b] - pos[a - 1]) <= REST_MOVE
    and _angle(rotation[a - 1], rotation[b]) <= REST_TURN
  ):
    return world_pos, world_rotation, RESTING

  def pinned(code: int) -> tuple[np.ndarray, np.ndarray, float, float]:
    frame_pos, frame_rotation = frames[code]
    pos_a, rotation_a = _relative(frame_pos[a - 1], frame_rotation[a - 1], pos[a - 1], rotation[a - 1])
    pos_b, rotation_b = _relative(frame_pos[b], frame_rotation[b], pos[b], rotation[b])
    local_pos = pos_a + weights[:, None] * (pos_b - pos_a)
    out_rotation = frame_rotation[a:b] @ _blend(rotation_a, rotation_b, weights)
    out_pos = frame_pos[a:b] + np.einsum("tij,tj->ti", frame_rotation[a:b], local_pos)
    return out_pos, out_rotation, float(np.linalg.norm(pos_b - pos_a)), float(_angle(rotation_a, rotation_b))

  if before and after:
    out_pos, out_rotation, move, turn = pinned(before | after)
    if move <= PIN_MOVE and turn <= PIN_TURN:
      return out_pos, out_rotation, PINNED
    return world_pos, world_rotation, LOST

  if before or after:
    # A pick up (held after the gap) or a put down (held before it) inside the gap.
    frame_pos, frame_rotation = frames[before or after]
    edge, rest = (b, a - 1) if after else (a - 1, b)
    local_pos, local_rotation = _relative(frame_pos[edge], frame_rotation[edge], pos[edge], rotation[edge])
    ride_pos = frame_pos[a:b] + np.einsum("tij,j->ti", frame_rotation[a:b], local_pos)
    ride_rotation = frame_rotation[a:b] @ local_rotation
    distance = np.linalg.norm(ride_pos - pos[rest], axis=-1)
    switch = int(np.argmin(distance))
    if distance[switch] > PIN_MOVE:
      return world_pos, world_rotation, LOST
    still = slice(0, switch) if after else slice(switch + 1, n)
    ride_pos[still], ride_rotation[still] = pos[rest], rotation[rest]
    return ride_pos, ride_rotation, PINNED

  return world_pos, world_rotation, LOST


def _ride(
  pick: int, put: int, old: tuple, new: tuple, frame: tuple[np.ndarray, np.ndarray]
) -> tuple[np.ndarray, np.ndarray]:
  """Return the poses in [pick, put) of an object that rides a hand frame from its old pose to its new pose."""
  frame_pos, frame_rotation = frame
  pos_a, rotation_a = _relative(frame_pos[pick], frame_rotation[pick], *old)
  pos_b, rotation_b = _relative(frame_pos[put], frame_rotation[put], *new)
  weights = np.arange(put - pick) / (put - pick)
  local = pos_a + weights[:, None] * (pos_b - pos_a)
  inside = slice(pick, put)
  out_pos = frame_pos[inside] + np.einsum("tij,tj->ti", frame_rotation[inside], local)
  return out_pos, frame_rotation[inside] @ _blend(rotation_a, rotation_b, weights)


def _carry(
  a: int, b: int, pos: np.ndarray, rotation: np.ndarray, frames: dict, reach: float, fps: float
) -> tuple[int, int, int] | None:
  """Return the pick up frame, the put down frame and the hand code of a hidden carry in [a, b), or None.

  The hands must hold the object in about the same grasp at its old pose, at the pick up, and at its new pose, at the
  put down. The best carry changes the grasp least, with the hands close to the object and slow at both frames.
  """
  tries = np.arange(a, b, max(round(fps / CARRY_RATE), 1))
  best, choice = np.inf, None
  for code, (frame_pos, frame_rotation) in frames.items():
    pos_a, rotation_a = _relative(frame_pos[tries], frame_rotation[tries], pos[a - 1], rotation[a - 1])
    pos_b, rotation_b = _relative(frame_pos[tries], frame_rotation[tries], pos[b], rotation[b])
    quat_a, quat_b = Rotation.from_matrix(rotation_a).as_quat(), Rotation.from_matrix(rotation_b).as_quat()
    move = np.linalg.norm(pos_a[:, None] - pos_b[None], axis=-1)
    turn = np.degrees(2.0 * np.arccos(np.abs(quat_a @ quat_b.T).clip(0.0, 1.0)))
    speed = np.linalg.norm(frame_pos[tries + 1] - frame_pos[tries - 1], axis=-1) * fps / 2.0
    far_a, far_b = np.linalg.norm(pos_a, axis=-1) / reach, np.linalg.norm(pos_b, axis=-1) / reach
    cost = move / PIN_MOVE + turn / PIN_TURN - CARRY_BOTH_HANDS * (code == 3)
    cost += np.add.outer(*(CARRY_DISTANCE * far / 2.0 + CARRY_SPEED * speed / 2.0 for far in (far_a, far_b)))
    cost[(move > CARRY_MOVE) | (turn > CARRY_TURN) | np.logical_or.outer(far_a > 1.0, far_b > 1.0)] = np.inf
    cost[np.tril_indices(len(tries))] = np.inf
    if cost.min() < best:
      best = cost.min()
      pick, put = np.unravel_index(int(np.argmin(cost)), cost.shape)
      choice = int(tries[pick]), int(tries[put]), code
  return choice


def repair_objects(objects: Objects, human: Human) -> Objects:
  """Return the objects with each bad pose filled, and the track state of each pose.

  A lost pose keeps the blend in the world, and its `valid` is false. An object that is never valid keeps NaN poses.
  """
  frames = hand_frames(human)
  count, length = objects.valid.shape
  hands = body19_joints(human, ("left_hand", "right_hand"))
  hand_speed = np.r_[0.0, np.linalg.norm(np.diff(human.pos[:, hands], axis=0), axis=-1).max(axis=1) * human.fps]
  edge = int(EDGE * human.fps)
  out_pos = objects.pos.astype(np.float64)
  out_rotation = np.full((count, length, 3, 3), np.nan)
  state = np.full((count, length), LOST, dtype=np.uint8)
  held_by = objects.held_by.copy()
  boxes = np.linalg.norm(objects.box_center, axis=-1) + np.linalg.norm(objects.box_size, axis=-1) / 2.0
  reach = np.where(np.isnan(boxes), CARRY_REACH_NO_BOX, boxes + CARRY_REACH)
  for k in range(count):
    valid = objects.valid[k].copy()
    held = objects.held_by[k]
    pos, rotation = out_pos[k], out_rotation[k]
    rotation[valid] = matrices(objects.quat[k][valid])
    speed = np.r_[0.0, np.linalg.norm(np.diff(pos, axis=0), axis=-1) * human.fps]
    frozen = valid & (held > 0) & (speed < FROZEN_OBJECT) & (hand_speed > FROZEN_HAND)
    for start, stop in runs(frozen):
      if stop - start >= FROZEN_FRAMES:
        valid[start:stop] = False
    if valid.sum() < 2:
      continue
    state[k, valid] = TRACKED
    for a, b in runs(~valid):
      if a == 0 or b == length:
        near = b if a == 0 else a - 1
        pos[a:b], rotation[a:b] = pos[near], rotation[near]
        if not held[max(0, near - edge) : near + edge].any():
          state[k, a:b] = RESTING
        continue
      codes = (int(np.bitwise_or.reduce(held[max(0, a - edge) : a])), int(np.bitwise_or.reduce(held[b : b + edge])))
      out = _fill_gap(a, b, pos, rotation, frames, codes)
      if out[2] == LOST and (carry := _carry(a, b, pos, rotation, frames, reach[k], human.fps)):
        pick, put, code = carry
        pos[a:pick], rotation[a:pick], state[k, a:pick] = pos[a - 1], rotation[a - 1], RESTING
        pos[put:b], rotation[put:b], state[k, put:b] = pos[b], rotation[b], RESTING
        ride = _ride(pick, put, (pos[a - 1], rotation[a - 1]), (pos[b], rotation[b]), frames[code])
        pos[pick:put], rotation[pick:put], state[k, pick:put] = *ride, PINNED
        held_by[k, pick:put] = code
        continue
      pos[a:b], rotation[a:b], state[k, a:b] = out
  quat = np.full((count, length, 4), np.nan)
  known = ~np.isnan(out_rotation[..., 0, 0])
  quat[known] = wxyz(out_rotation[known])
  return replace(objects, pos=out_pos, quat=quat, valid=state != LOST, state=state, held_by=held_by)
