"""Repair the object poses of a take where the tracker lost the object, from the hands that hold it.

A bad frame has no valid pose, or a pose that stays still while a hand holds the object and moves:
there the tracker froze. Each run of bad frames between two good frames is a gap, and gets one
track state:

* resting: no hand held the object at either edge, and it moved at most :data:`REST_MOVE` and
  turned at most :data:`REST_TURN`. The pose blends between the two edges.
* pinned: a hand frame (left, right, or both hands) explains the move. The pose of the object in
  that frame is measured at both edges and blends across the gap, so nothing jumps where the
  track resumes. With a hold at one edge only, the object rests until the hand reaches it (pick
  up), or rides the hand until it reaches its new pose (put down).
* lost: nothing explains the move. The pose blends in the world.

A run of bad frames at the start or the end of a take rests at the nearest good pose if no hand
holds the object near it, and is lost if one does. On 1,468 RoboMoCap segments, windows of good
carries that the repair had to fill came within 0.9 cm (median) of the track for 1 s windows,
and within 1.9 cm for 5 s windows.
"""

import numpy as np
from scipy.spatial.transform import Rotation, Slerp

from .human import HUMAN_BODIES, HumanClip, runs, wxyz
from .robomocap import Objects

TRACKED, RESTING, PINNED, LOST = 0, 1, 2, 3

#: s. A hold within this time of a gap edge counts for the gap.
EDGE: float = 0.5
#: m and degrees. An object that moved and turned at most this much across a gap rests.
REST_MOVE: float = 0.05
REST_TURN: float = 15.0
#: m and degrees. The pose of the object in the hand frame may change this much across a gap.
PIN_MOVE: float = 0.10
PIN_TURN: float = 45.0
#: m/s, m/s and frames. A held object slower than the first while a hand moves faster than the
#: second, for this many frames in a row, is frozen.
FROZEN_OBJECT: float = 0.02
FROZEN_HAND: float = 0.5
FROZEN_FRAMES: int = 3

_HANDS: list[int] = [HUMAN_BODIES.index("left_hand"), HUMAN_BODIES.index("right_hand")]


def _matrices(quat: np.ndarray) -> np.ndarray:
    """Convert wxyz quaternions ``(..., 4)`` to rotation matrices ``(..., 3, 3)``."""
    return Rotation.from_quat(quat[..., [1, 2, 3, 0]].reshape(-1, 4)).as_matrix().reshape(*quat.shape[:-1], 3, 3)


def _angle(rot_a: np.ndarray, rot_b: np.ndarray) -> np.ndarray:
    """Return the angle in degrees between two rotations."""
    cos = (np.trace(np.swapaxes(rot_a, -1, -2) @ rot_b, axis1=-2, axis2=-1) - 1.0) / 2.0
    return np.degrees(np.arccos(np.clip(cos, -1.0, 1.0)))


def _blend(rot_a: np.ndarray, rot_b: np.ndarray, weights: np.ndarray) -> np.ndarray:
    return Slerp([0.0, 1.0], Rotation.from_matrix(np.stack([rot_a, rot_b])))(weights).as_matrix()


def _relative(frame_pos: np.ndarray, frame_rot: np.ndarray, pos: np.ndarray, rot: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return a pose in a frame."""
    inverse = np.swapaxes(frame_rot, -1, -2)
    return np.einsum("...ij,...j->...i", inverse, pos - frame_pos), inverse @ rot


def hand_frames(clip: HumanClip) -> dict[int, tuple[np.ndarray, np.ndarray]]:
    """Return the frame of each ``held_by`` code: 1 left hand, 2 right hand, 3 both hands.

    A frame is a position ``(T, 3)`` and a rotation ``(T, 3, 3)``. The frame of both hands does
    not use the hand rotations: its x axis points from the left hand to the right hand, and its z
    axis is the world z, made orthogonal to x.
    """
    pos = clip.pos[:, _HANDS].astype(np.float64)
    rot = _matrices(clip.quat[:, _HANDS].astype(np.float64))
    x = pos[:, 1] - pos[:, 0]
    x /= np.linalg.norm(x, axis=-1, keepdims=True)
    y = np.cross(np.array([0.0, 0.0, 1.0]), x)
    y /= np.linalg.norm(y, axis=-1, keepdims=True)
    both = np.stack([x, y, np.cross(x, y)], axis=-1)
    return {1: (pos[:, 0], rot[:, 0]), 2: (pos[:, 1], rot[:, 1]), 3: (pos.mean(axis=1), both)}


def _fill_gap(
    a: int, b: int, pos: np.ndarray, rot: np.ndarray, frames: dict, codes: tuple[int, int]
) -> tuple[np.ndarray, np.ndarray, int]:
    """Fill frames ``[a, b)`` from the good frames ``a - 1`` and ``b``: positions, rotations and the state."""
    n = b - a
    weights = (np.arange(n) + 1.0) / (n + 1.0)
    world_pos = pos[a - 1] + weights[:, None] * (pos[b] - pos[a - 1])
    world_rot = _blend(rot[a - 1], rot[b], weights)
    before, after = codes
    if not before and not after and np.linalg.norm(pos[b] - pos[a - 1]) <= REST_MOVE and _angle(rot[a - 1], rot[b]) <= REST_TURN:
        return world_pos, world_rot, RESTING

    def pinned(code: int) -> tuple[np.ndarray, np.ndarray, float, float]:
        frame_pos, frame_rot = frames[code]
        pos_a, rot_a = _relative(frame_pos[a - 1], frame_rot[a - 1], pos[a - 1], rot[a - 1])
        pos_b, rot_b = _relative(frame_pos[b], frame_rot[b], pos[b], rot[b])
        local_pos = pos_a + weights[:, None] * (pos_b - pos_a)
        out_rot = frame_rot[a:b] @ _blend(rot_a, rot_b, weights)
        out_pos = frame_pos[a:b] + np.einsum("tij,tj->ti", frame_rot[a:b], local_pos)
        return out_pos, out_rot, float(np.linalg.norm(pos_b - pos_a)), float(_angle(rot_a, rot_b))

    if before and after:
        out_pos, out_rot, move, turn = pinned(before | after)
        return (out_pos, out_rot, PINNED) if move <= PIN_MOVE and turn <= PIN_TURN else (world_pos, world_rot, LOST)

    if before or after:
        # A pick up (held after the gap) or a put down (held before it) inside the gap.
        frame_pos, frame_rot = frames[before or after]
        edge, rest = (b, a - 1) if after else (a - 1, b)
        local_pos, local_rot = _relative(frame_pos[edge], frame_rot[edge], pos[edge], rot[edge])
        ride_pos = frame_pos[a:b] + np.einsum("tij,j->ti", frame_rot[a:b], local_pos)
        ride_rot = frame_rot[a:b] @ local_rot
        distance = np.linalg.norm(ride_pos - pos[rest], axis=-1)
        switch = int(np.argmin(distance))
        if distance[switch] > PIN_MOVE:
            return world_pos, world_rot, LOST
        still = slice(0, switch) if after else slice(switch + 1, n)
        ride_pos[still], ride_rot[still] = pos[rest], rot[rest]
        return ride_pos, ride_rot, PINNED

    # The object moved with no hold at either edge: try each hand frame, and keep the closest.
    fits = [pinned(code) for code in (1, 2, 3)]
    fits = [fit for fit in fits if fit[2] <= PIN_MOVE and fit[3] <= PIN_TURN]
    if fits:
        out_pos, out_rot, _, _ = min(fits, key=lambda fit: fit[2])
        return out_pos, out_rot, PINNED
    return world_pos, world_rot, LOST


def repair_objects(objects: Objects, clip: HumanClip) -> Objects:
    """Return the objects with each bad pose filled, and the track state of each pose.

    ``objects`` is on the frames of ``clip``. A lost pose keeps the blend in the world, and its
    ``valid`` is false. An object that is never valid keeps NaN poses. The markers stay in the
    base layer.
    """
    frames = hand_frames(clip)
    count, length = objects.valid.shape
    hand_speed = np.r_[0.0, np.linalg.norm(np.diff(clip.pos[:, _HANDS], axis=0), axis=-1).max(axis=1) * clip.fps]
    edge = int(EDGE * clip.fps)
    out_pos = objects.pos.astype(np.float64)
    out_rot = np.full((count, length, 3, 3), np.nan)
    state = np.full((count, length), LOST, dtype=np.uint8)
    for k in range(count):
        valid = objects.valid[k].copy()
        held = objects.held_by[k]
        pos, rot = out_pos[k], out_rot[k]
        rot[valid] = _matrices(objects.quat[k][valid].astype(np.float64))
        speed = np.r_[0.0, np.linalg.norm(np.diff(pos, axis=0), axis=-1) * clip.fps]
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
                pos[a:b], rot[a:b] = pos[near], rot[near]
                if not held[max(0, near - edge):near + edge].any():
                    state[k, a:b] = RESTING
                continue
            codes = (int(np.bitwise_or.reduce(held[max(0, a - edge):a])), int(np.bitwise_or.reduce(held[b:b + edge])))
            pos[a:b], rot[a:b], state[k, a:b] = _fill_gap(a, b, pos, rot, frames, codes)
    quat = np.full((count, length, 4), np.nan, dtype=np.float32)
    known = ~np.isnan(out_rot[..., 0, 0])
    quat[known] = wxyz(out_rot[known])
    return objects._replace(
        pos=out_pos.astype(np.float32),
        quat=quat,
        valid=state != LOST,
        markers=objects.markers[:, :, :0],
        state=state,
    )
