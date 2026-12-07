"""Reader of RoboMoCap sessions: the body of the actor, and the objects that the actor moves.

A session is one segment, in ``actions/<family>/<primitive>/session_<n>/``. Its ``meta.json``
holds the rate and the frame of the capture. ``raw/mocap/Body0.bvh`` holds the body as Nokov
solved it: 23 joints, y up, centimetres. ``motions/skeleton.npz`` holds the offsets of its
joints, which some BVH headers lost. The objects are in ``motions/objects.npz`` and
``motions/object_markers.npz``, on the frames of the BVH, in the canonical world of the
release: z up, metres, the floor at ``z = 0``. The reader puts the body into that world too,
so that the body and the objects share one frame.

Nokov leaves a frame that it did not solve as a row of zeros. About half of the sessions also
start or end with a short run of solved frames that a gap of unsolved frames cuts off, and the
pose of such a run is far from the take. :func:`read_session_bvh` marks both kinds of frame
with NaN, so the base layer keeps them out, and the loaders start at the first frame after them.
"""

import json
from functools import cache, lru_cache
from pathlib import Path
from typing import NamedTuple

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from scipy.spatial.transform import Rotation

from .. import CACHE_ROOT
from .base import Base
from .bvh import Bvh, _bvh_world, bvh_base, read_bvh
from .human import HUMAN_BODIES, HumanClip, fill_gaps, wxyz

#: Body of :data:`HUMAN_BODIES` -> the Nokov joint at the same place. No body maps to
#: ``Spine1``, ``Spine2`` or the clavicles (``LeftShoulder``, ``RightShoulder``).
ROBOMOCAP_JOINTS: dict[str, str] = {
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
}

#: The action families that the dataset holds: Locomotion Primitives, Locomotion Posture and
#: Dynamics, LocoManipulation, and Dynamic and Recovery. The others need a second person or
#: support other than the floor, or keep the feet still.
ROBOMOCAP_FAMILIES: tuple[str, ...] = (
    "locomotion_primitives", "locomotion_posture_dynamics", "locomanipulation", "dynamic_recovery",
)

#: The Hub files of :data:`ROBOMOCAP_FAMILIES` that a conversion reads: no video, sensor or
#: SMPL-X file. ``metadata/`` holds the splits, and ``objects/`` the scans.
ROBOMOCAP_PATTERNS: tuple[str, ...] = (
    *(
        f"actions/{family}/*/*/{name}"
        for family in ROBOMOCAP_FAMILIES
        for name in (
            "meta.json", "annotations.json", "raw/mocap/Body0.bvh", "raw/mocap/Body1.bvh",
            "motions/skeleton.npz", "motions/objects.npz", "motions/objects.json",
            "motions/object_markers.npz",
        )
    ),
    "metadata/**", "objects/**", "README.md",
)

#: Seconds. A run of solved frames shorter than this at either end of a session is a stray solve.
_STRAY_RUN: float = 1.0

#: Frames, and radians. A joint whose world rotation leaves the median of this many frames
#: around it by more than this angle flips in that frame: Nokov solved it wrong. Most flips
#: last one frame. In some sessions the spine alternates between two solutions frame by frame.
_FLIP_WINDOW: int = 9
_FLIP_ANGLE: float = np.radians(30.0)

#: A rotation of 90 degrees about z. In the canonical world, an actor whose BVH joints are all
#: at zero faces -y. This rotation turns that T-pose to face +x.
_FACE_X: np.ndarray = Rotation.from_euler("z", 90.0, degrees=True).as_matrix()


@cache
def session_meta(path: Path) -> dict:
    """Return the ``meta.json`` of a session. ``path`` is that file, which :func:`sources.clips` returns."""
    return json.loads(path.read_text())


def _bvh_path(path: Path) -> Path:
    """Return the BVH of the actor. A session with one actor that Nokov named ``Body1`` has no ``Body0``."""
    mocap = path.parent / "raw" / "mocap"
    return mocap / "Body0.bvh" if (mocap / "Body0.bvh").exists() else mocap / "Body1.bvh"


@lru_cache(maxsize=1)
def read_session_bvh(path: Path) -> Bvh:
    """Return the BVH of a session, with NaN in each frame that is unsolved or a stray solve.

    The frame time comes from ``meta.json``: the BVH header of some sessions gives 90 Hz for a
    capture at 120 Hz. The offsets come from ``motions/skeleton.npz``: the BVH header of 161
    sessions gives every offset as zero. In the other sessions, the two agree. The position
    channels place the root, so the FK does not use its offset.
    """
    meta = session_meta(path)
    rate = meta["time_base"]["mocap_rate_hz"]
    bvh = read_bvh(_bvh_path(path))
    skeleton = np.load(path.parent / "motions" / "skeleton.npz")
    if list(skeleton["joint_names"]) != list(bvh.names):
        raise ValueError(f"{path.parent}: skeleton.npz and the BVH name different joints.")
    bvh = bvh._replace(offsets=skeleton["offsets_m"].astype(np.float64))
    values = bvh.values.copy()
    solved = values.any(axis=1)
    edges = np.flatnonzero(np.diff(np.r_[0, solved.astype(np.int8), 0]))
    runs = list(zip(edges[::2], edges[1::2], strict=True))
    while runs and runs[0][1] - runs[0][0] < _STRAY_RUN * rate:
        solved[slice(*runs.pop(0))] = False
    while runs and runs[-1][1] - runs[-1][0] < _STRAY_RUN * rate:
        solved[slice(*runs.pop())] = False
    values[~solved] = np.nan
    return bvh._replace(values=values, frame_time=1.0 / rate)


def read_session_base(path: Path) -> Base:
    """Read the BVH of a session for the base layer."""
    return bvh_base(read_session_bvh(path))


def solved_span(path: Path) -> slice:
    """Return the frames of the BVH from the first frame that is not NaN to the last."""
    solved = np.flatnonzero(~np.isnan(read_session_bvh(path).values).any(axis=1))
    if len(solved) == 0:
        raise ValueError(f"{path.parent.name}: no run of solved frames is {_STRAY_RUN} s long.")
    return slice(solved[0], solved[-1] + 1)


def load_robomocap(path: Path) -> HumanClip:
    """Read the body of a RoboMoCap session into the canonical world, from its ``meta.json``.

    The T-pose is the pose with every BVH joint at zero: the toes stand on the floor in it.
    The loader fills the unsolved frames, and then the frames in which a joint flips, and marks
    both in ``filled``. Then :func:`_smooth` removes the alternation of the spine.
    """
    meta = session_meta(path)
    to_world = np.asarray(meta["canonical"]["R_canon_nokov"], dtype=np.float64)
    bvh = read_session_bvh(path)
    span = solved_span(path)
    values = bvh.values[span]
    rotations, positions = _bvh_world(bvh.parents, bvh.offsets, bvh.channels, np.nan_to_num(values))
    unsolved = np.isnan(values).any(axis=1)
    fill_gaps(rotations, positions, unsolved)
    flips = _flips(rotations)
    fill_gaps(rotations, positions, flips)
    rotations, positions = _smooth(rotations, positions)

    rest = _FACE_X @ to_world
    rest_pos = np.zeros((len(bvh.names), 3))
    for joint, parent in enumerate(bvh.parents):
        if parent >= 0:
            rest_pos[joint] = rest_pos[parent] + rest @ bvh.offsets[joint]
    rest_pos[:, 2] -= rest_pos[[bvh.names.index("LeftToeBase"), bvh.names.index("RightToeBase")], 2].min()

    world_rot = to_world @ rotations
    world_pos = positions @ to_world.T
    bodies = [bvh.names.index(ROBOMOCAP_JOINTS[body]) for body in HUMAN_BODIES]
    return HumanClip(
        fps=round(1.0 / bvh.frame_time),
        source_bodies=tuple(bvh.names),
        source_pos=world_pos.astype(np.float32),
        source_quat=wxyz(world_rot),
        pos=world_pos[:, bodies].astype(np.float32),
        quat=wxyz(world_rot[:, bodies] @ rest.T),
        rest=rest_pos[bodies].astype(np.float32),
        filled=unsolved | flips,
        source_parents=tuple(bvh.names[parent] if parent >= 0 else "" for parent in bvh.parents),
    )


def _flips(rotations: np.ndarray) -> np.ndarray:
    """Return the frames ``(T,)`` in which a joint flips, from the world rotations ``(T, J, 3, 3)``."""
    quat = Rotation.from_matrix(rotations.reshape(-1, 3, 3)).as_quat().reshape(*rotations.shape[:2], 4)
    half = _FLIP_WINDOW // 2
    window = sliding_window_view(np.pad(quat, ((half, half), (0, 0), (0, 0)), mode="edge"), _FLIP_WINDOW, axis=0)
    # q and -q are one rotation: turn each quaternion of the window to the side of the frame.
    window = window * np.where(np.einsum("tjcw,tjc->tjw", window, quat) < 0, -1.0, 1.0)[:, :, None]
    median = np.median(window, axis=-1)
    median /= np.linalg.norm(median, axis=-1, keepdims=True)
    angle = 2.0 * np.arccos(np.abs(np.sum(median * quat, axis=-1)).clip(0.0, 1.0))
    return (angle > _FLIP_ANGLE).any(axis=1)


def _smooth(rotations: np.ndarray, positions: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Average each frame with the frames before and after it, with weights 1/4, 1/2 and 1/4.

    Where Nokov alternates between two solutions frame by frame, each frame becomes the mean
    of the two. The filter also keeps the alternation, a signal at half the source rate, out of
    the resample to :data:`store.FPS`. At 10 Hz, it keeps 93% of the motion.
    """
    quat = Rotation.from_matrix(rotations.reshape(-1, 3, 3)).as_quat().reshape(*rotations.shape[:2], 4)
    before, after = np.concatenate([quat[:1], quat[:-1]]), np.concatenate([quat[1:], quat[-1:]])
    # q and -q are one rotation: turn the neighbours to the side of the frame.
    before *= np.where(np.sum(before * quat, axis=-1, keepdims=True) < 0, -1.0, 1.0)
    after *= np.where(np.sum(after * quat, axis=-1, keepdims=True) < 0, -1.0, 1.0)
    mean = 0.25 * before + 0.5 * quat + 0.25 * after
    rotations = Rotation.from_quat(mean.reshape(-1, 4)).as_matrix().reshape(rotations.shape)
    positions = 0.25 * np.concatenate([positions[:1], positions[:-1]]) + 0.5 * positions + 0.25 * np.concatenate(
        [positions[1:], positions[-1:]]
    )
    return rotations, positions


# ── Objects ───────────────────────────────────────────────────────────────────


class Objects(NamedTuple):
    """The objects of a session at the source rate, on the frames of its :class:`HumanClip`.

    Poses are in the canonical world, with NaN where ``valid`` is false. A ``mesh`` pose is the
    pose of the scanned mesh, and ``box_center`` and ``box_size`` give the box around that mesh
    in its frame. A ``rigid_body`` pose is the frame that Nokov fitted to the markers, with no
    aligned mesh: its box is NaN. Tables are such objects.
    """

    names: tuple[str, ...]
    types: tuple[str, ...]
    pose_frames: tuple[str, ...]
    #: ``mocap`` (object markers) or ``vision`` (tracked in the head cameras).
    sources: tuple[str, ...]
    pos: np.ndarray       # (N, T, 3)
    quat: np.ndarray      # (N, T, 4) wxyz
    valid: np.ndarray     # (N, T) bool
    #: 1 mocap verified, 2 mocap unverified, 3 vision tracked, 4 vision rest fit, 5 vision guess.
    quality: np.ndarray   # (N, T) uint8
    #: 0 none, 1 left hand, 2 right hand, 3 both hands.
    held_by: np.ndarray   # (N, T) uint8
    box_center: np.ndarray  # (N, 3)
    box_size: np.ndarray    # (N, 3)
    #: The object markers in the world, NaN where unseen, padded with NaN to the most markers.
    markers: np.ndarray   # (N, T, K, 3)
    #: The scale of each mesh, for a source that scales its meshes, such as OMOMO.
    scale: np.ndarray | None = None  # (N, T)
    #: The track state of each pose after ``object_repair.repair_objects``: 0 tracked,
    #: 1 resting, 2 pinned to the hands, 3 lost. None in the poses as published.
    state: np.ndarray | None = None  # (N, T) uint8


@cache
def _object_index() -> dict[str, dict]:
    """Return the entry of each scanned object type in ``objects/index.json``."""
    return json.loads((CACHE_ROOT / "robomocap" / "objects" / "index.json").read_text())["objects"]


def _object_boxes() -> dict[str, tuple[list[float], list[float]]]:
    """Return the centre and the extent of each scanned object type, in its mesh frame."""
    return {name: (entry["centre_m"], entry["extent_m"]) for name, entry in _object_index().items()}


def robomocap_meshes() -> dict[str, Path]:
    """Return the OBJ mesh of each scanned object type, by type."""
    folder = CACHE_ROOT / "robomocap" / "objects"
    return {name: folder / entry["mesh_obj"] for name, entry in _object_index().items()}


def load_objects(path: Path) -> Objects | None:
    """Read the objects of a session, or None if the session tracks none."""
    folder = path.parent / "motions"
    if not (folder / "objects.npz").exists():
        return None
    data = np.load(folder / "objects.npz")
    frames = len(read_session_bvh(path).values)
    if data["frame_index"].max() >= frames:
        raise ValueError(f"{path.parent.name}: objects.npz has frames past the end of the BVH.")
    span = solved_span(path)
    count = len(data["names"])

    def on_frames(array: np.ndarray, fill: float) -> np.ndarray:
        out = np.full((count, frames, *array.shape[2:]), fill, dtype=array.dtype)
        out[:, data["frame_index"]] = array
        return out[:, span]

    transform = on_frames(data["T_world_obj"], np.nan)
    valid = on_frames(data["valid"], False)
    transform[~valid] = np.nan
    boxes = _object_boxes()
    center = np.full((count, 3), np.nan, dtype=np.float32)
    size = np.full((count, 3), np.nan, dtype=np.float32)
    for index, (kind, frame) in enumerate(zip(data["object_type"], data["pose_frame"], strict=True)):
        if frame == "mesh" and kind in boxes:
            center[index], size[index] = boxes[kind]

    markers = np.full((count, span.stop - span.start, 0, 3), np.nan, dtype=np.float32)
    if (folder / "object_markers.npz").exists():
        marker_data = np.load(folder / "object_markers.npz")
        order = [list(marker_data["names"]).index(name) for name in data["names"] if name in marker_data["names"]]
        if len(order) == count:
            markers = on_frames(marker_data["markers_m"][order], np.nan)

    quat = np.full((count, transform.shape[1], 4), np.nan, dtype=np.float32)
    quat[valid] = wxyz(transform[valid][:, :3, :3])
    return Objects(
        names=tuple(str(name) for name in data["names"]),
        types=tuple(str(kind) for kind in data["object_type"]),
        pose_frames=tuple(str(frame) for frame in data["pose_frame"]),
        sources=tuple(str(source) for source in data["source"]),
        pos=transform[..., :3, 3].astype(np.float32),
        quat=quat,
        valid=valid,
        quality=on_frames(data["quality"], 0),
        held_by=on_frames(data["held_by"], 0),
        box_center=center,
        box_size=size,
        markers=markers.astype(np.float32),
    )
