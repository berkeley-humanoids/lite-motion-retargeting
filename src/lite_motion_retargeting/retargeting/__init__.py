"""Retarget motion to the Berkeley Lite humanoid.

* ``mesh/``: the interaction mesh with rotation goals, the default for human sources.
* ``ik/``: rotation-copy IK for human sources (``ik/human.py``), and the IK of the G1 sources
  (``ik/g1.py``).
* ``reactor/``: ReActor, which tracks the goals of the IK store with a policy in physics.
  ``uv run reactor`` trains it, and exports a new store.
* ``umr/``: UMR, an outside kinematic retargeter, which runs in an environment of its own.
  ``umr/`` holds its config for Lite Pro, and the scripts that prepare its input.

``metrics.py`` measures a motion of any method, and ``uv run compare`` measures the methods
on the same frames.

:func:`retarget_clip` retargets one clip. A human clip gets the T-pose calibration of its
source (``tpose.py``), and then the interaction mesh.
"""

from pathlib import Path
from typing import Literal, NamedTuple

import mujoco
import numpy as np
from scipy.ndimage import binary_dilation, uniform_filter1d

from ..kinematics import (
    planted,
    quat_matrices,
    quat_mul,
    resample_motion,
    resample_poses,
    sole,
    sole_points,
    world_poses,
)
from ..robots import (
    FEET,
    G1_JOINT_NAMES,
    body_joint_names,
    joint_names,
    joint_qpos_addr,
    load_g1_model,
    load_lite_model,
)
from ..sources import SOURCES
from ..sources.g1 import G1Clip
from ..sources.human import HUMAN_BODIES, HumanClip, fill_gaps, wxyz
from ..sources.robomocap import Objects
from ..store import FPS
from .ik.g1 import (
    G1_DRIVEN,
    ROBOT_BODIES,
    SOURCE_BODIES,
    goal_conversions,
    step1_direct_remap,
    step2_ik_refine,
)
from .ik.human import (
    LITE_PAIRS,
    ROOM_LEAK,
    calibrate,
    driven_joints,
    goals,
    hold,
    load_floating_model,
    plant,
    solve_ik,
)
from .mesh.solver import MeshObject
from .mesh.solver import solve as solve_mesh
from .metrics import motion_metrics
from .tpose import TPOSES, correct


class Models(NamedTuple):
    """Both robots, and the constants that a retarget derives from them."""

    g1: mujoco.MjModel
    lite: mujoco.MjModel
    floating: mujoco.MjModel
    g1_addrs: np.ndarray
    joint_addrs: np.ndarray
    joint_names: tuple[str, ...]
    goal_conv: np.ndarray


def load_models() -> Models:
    """Compile both robots, and Lite again with a free base for the human IK."""
    g1 = load_g1_model()
    lite = load_lite_model()
    names = joint_names(lite)
    return Models(
        g1=g1,
        lite=lite,
        floating=load_floating_model(),
        g1_addrs=np.asarray([joint_qpos_addr(g1, n) for n in G1_JOINT_NAMES], dtype=np.int32),
        joint_addrs=np.asarray([joint_qpos_addr(lite, n) for n in names], dtype=np.int32),
        joint_names=names,
        goal_conv=goal_conversions(g1, lite),
    )


# ── Grounding ─────────────────────────────────────────────────────────────────

def ground_height(
    models: Models, joint_pos: np.ndarray, base_pos: np.ndarray, base_quat: np.ndarray
) -> float:
    """Return the pelvis-z shift that puts the lowest sole point of Lite on the floor.

    A source puts the base at its own height, AMASS at the floor, and Lite stands on shorter
    legs and thicker soles than the G1. Thus no constant offset grounds every clip. The
    shift comes from the Lite result instead, in the median frame. A single frame would let
    one sole that dips through the floor lift the whole clip, and a foot is on the floor in
    most frames of a clip.
    """
    soles = sole_points(models.lite, models.joint_addrs, joint_pos, base_pos, base_quat, FEET)
    return -float(np.median(soles[:, :, 2].min(axis=1)))


# ── One clip ──────────────────────────────────────────────────────────────────


class Clip(NamedTuple):
    """One retargeted clip: the arrays that the two layers of its motion come from.

    The ``source_*`` arrays are the clip as published, at ``source_fps``: the joints of the
    source, if it has joint angles to keep, and the world pose of its bodies. The other
    arrays are the retarget, at :data:`store.FPS`. ``goal_sources`` names the source body that
    each goal follows. ``active_joints`` are the joints that the source drives. Every other
    joint holds 0.
    """

    source_fps: int
    source_joint_names: tuple[str, ...]
    source_joint_pos: np.ndarray
    source_bodies: tuple[str, ...]
    source_pos: np.ndarray
    source_quat: np.ndarray
    joint_pos: np.ndarray
    goal_links: tuple[str, ...]
    goal_sources: tuple[str, ...]
    goal_pos: np.ndarray
    goal_quat: np.ndarray
    metrics: dict[str, float]
    active_joints: tuple[str, ...]
    #: The source moves into the world of the robot as ``scale * position + (0, 0, lift)``. The
    #: objects of a source in a room take the same map.
    scale: float
    lift: float


def retarget_clip(models: Models, source: str, path: Path) -> Clip:
    """Load one clip of ``source``, and retarget it with :func:`retarget_loaded`."""
    return retarget_loaded(models, source, SOURCES[source].load(path))


def retarget_loaded(
    models: Models,
    source: str,
    loaded: HumanClip | G1Clip,
    holding: np.ndarray | None = None,
    objects: Objects | None = None,
    method: Literal["ik", "mesh"] = "mesh",
) -> Clip:
    """Run every step on one loaded clip, and pose the bodies that each layer holds.

    The base layer keeps the source as it is, at its own rate and in its own frame
    convention. The robot layer holds the goal of each link in the convention of that link,
    so the goal compares directly against the link. The goal of the root is where the
    retarget put the base, so the robot and its goals share one root.

    A human clip first gets the T-pose calibration of ``source`` (``tpose.py``). ``method`` then
    picks the retargeter: ``ik`` for rotation-copy IK (``ik/human.py``), and ``mesh`` for the
    interaction mesh with rotation goals (``mesh/``).

    ``holding`` ``(T, 2)`` tells, at the source rate, whether the left and the right hand of a
    human clip hold an object. With it, the IK retargets the clip into the room of its capture,
    and the metrics add the hold gap. The mesh method keeps the room in any case, and keeps the
    hands on the ``objects`` that have a mesh.
    """
    if isinstance(loaded, G1Clip):
        return _retarget_g1(models, loaded)
    if source not in TPOSES:
        raise ValueError(f"{source} has no T-pose constants in retargeting.tpose.TPOSES. Measure them with fit_tpose.")
    loaded = correct(models.lite, calibrate(models.lite, loaded.rest).joints, loaded, TPOSES[source])
    if method == "mesh":
        meshes = SOURCES[source].object_meshes() if objects is not None else {}
        return _retarget_mesh(models, loaded, holding, _mesh_objects(objects, meshes, loaded.fps) if meshes else [])
    return _retarget_human(models, loaded, holding)


def _retarget_g1(models: Models, clip: G1Clip) -> Clip:
    """Retarget one G1 clip: the joint copy of ``ik/g1.py``, then the IK that refines it."""
    source_pos, source_quat = world_poses(
        models.g1, models.g1_addrs, clip.joint_pos, clip.base_pos, clip.base_quat, SOURCE_BODIES[1:]
    )

    base_pos, base_quat, g1_joint_pos = resample_motion(clip.base_pos, clip.base_quat, clip.joint_pos, clip.fps, FPS)
    joint_pos = step1_direct_remap(g1_joint_pos, models.joint_names)
    joint_pos = step2_ik_refine(models, g1_joint_pos, joint_pos)
    joint_pos[:, [name not in G1_DRIVEN for name in models.joint_names]] = 0.0

    base_pos = base_pos.astype(np.float32)
    base_quat = base_quat.astype(np.float32)
    base_pos[:, 2] += ground_height(models, joint_pos, base_pos, base_quat)

    # The goal rides the base trajectory of the retarget, not that of the source, so it
    # sits where the Lite pelvis sits and the two are directly comparable.
    goal_pos, goal_quat = world_poses(
        models.g1, models.g1_addrs, g1_joint_pos, base_pos, base_quat, SOURCE_BODIES[1:]
    )
    goal_quat = quat_mul(goal_quat, models.goal_conv).astype(np.float32)
    feet_planted = planted(goal_pos[:, [ROBOT_BODIES.index(foot) for foot in FEET], None], FPS)
    return Clip(
        source_fps=clip.fps,
        source_joint_names=G1_JOINT_NAMES,
        source_joint_pos=clip.joint_pos,
        source_bodies=SOURCE_BODIES,
        source_pos=source_pos,
        source_quat=source_quat,
        joint_pos=joint_pos,
        goal_links=ROBOT_BODIES,
        goal_sources=SOURCE_BODIES,
        goal_pos=goal_pos,
        goal_quat=goal_quat,
        metrics=motion_metrics(
            models, base_pos, base_quat, joint_pos, ROBOT_BODIES, goal_pos, goal_quat, feet_planted
        ),
        active_joints=G1_DRIVEN,
        scale=1.0,
        lift=0.0,
    )


def human_planted(pos: np.ndarray) -> np.ndarray:
    """Return which feet of a human clip stand on the floor, ``(T, 2)``, left first.

    ``pos`` holds the world positions of :data:`HUMAN_BODIES` at :data:`store.FPS`. A foot is
    planted while its ankle or its toe is, as :func:`kinematics.planted` decides.
    """
    points = [[HUMAN_BODIES.index(f"{side}_{point}") for point in ("foot", "toe")] for side in ("left", "right")]
    return planted(pos[:, points], FPS)


#: Seconds. A hand starts to move to its place on an object this long before it holds it, and
#: leaves it this long after. The weight of :func:`ik.human.hold` ramps over the same time.
HOLD_RAMP: float = 0.5


def hold_weights(holding: np.ndarray, fps: float, frames: int) -> np.ndarray:
    """Return the weight ``(frames, 2)`` of :func:`ik.human.hold` at :data:`store.FPS` from ``holding`` at ``fps``."""
    index = np.clip(np.round(np.arange(frames) / FPS * fps).astype(int), 0, len(holding) - 1)
    ramp = round(HOLD_RAMP * FPS)
    near = binary_dilation(holding[index], structure=np.ones((2 * ramp + 1, 1), dtype=bool))
    return uniform_filter1d(near.astype(np.float64), ramp, axis=0, mode="nearest")


def _retarget_human(models: Models, clip: HumanClip, holding: np.ndarray | None) -> Clip:
    """Retarget one human clip: the planted goals of ``ik/human.py``, then the floating-base IK."""
    pos, quat = resample_poses(clip.pos, clip.quat, clip.fps, FPS)
    feet_planted = human_planted(pos)
    calibration = calibrate(models.lite, clip.rest)
    goal_pos, goal_quat = goals(pos, quat, calibration)
    foot_sole = sole(models.lite, FEET)
    weight = None
    if holding is None:
        goal_pos = plant(goal_pos, goal_quat, feet_planted, foot_sole)
    else:
        weight = hold_weights(holding, clip.fps, len(pos))
        goal_pos = plant(goal_pos, goal_quat, feet_planted, foot_sole, leak=ROOM_LEAK)
        goal_pos = hold(goal_pos, pos, quat, calibration, weight)
    base_pos, base_quat, joint_pos = solve_ik(models.floating, models.joint_names, goal_pos, goal_quat)
    active = driven_joints(models.lite)
    joint_pos[:, [name not in active for name in models.joint_names]] = 0.0

    # The planted goals stand on the floor, and the IK leaves the soles within a few
    # millimetres of them. Thus the shift is small, and it moves the goals with the robot.
    shift = ground_height(models, joint_pos, base_pos, base_quat)
    base_pos[:, 2] += shift
    goal_pos[:, :, 2] += shift

    goal_pos[:, 0], goal_quat[:, 0] = base_pos, base_quat
    links = tuple(LITE_PAIRS)
    metrics = motion_metrics(models, base_pos, base_quat, joint_pos, links, goal_pos, goal_quat, feet_planted)
    if weight is not None:
        metrics["hold_gap_cm"] = _hold_gap(models, base_pos, base_quat, joint_pos, goal_pos, weight)
    return Clip(
        source_fps=clip.fps,
        source_joint_names=(),
        source_joint_pos=np.zeros((clip.pos.shape[0], 0), dtype=np.float32),
        source_bodies=clip.source_bodies,
        source_pos=clip.source_pos,
        source_quat=clip.source_quat,
        joint_pos=joint_pos,
        goal_links=links,
        goal_sources=tuple(pair.human for pair in LITE_PAIRS.values()),
        goal_pos=goal_pos,
        goal_quat=goal_quat,
        metrics=metrics,
        active_joints=active,
        scale=calibration.scale,
        lift=shift,
    )


def _retarget_mesh(models: Models, clip: HumanClip, holding: np.ndarray | None, objects: list[MeshObject]) -> Clip:
    """Retarget one human clip by the interaction mesh with rotation goals.

    The goal of each link puts its joint at the scaled human joint, and turns the link as the
    human body turns. The metrics measure the motion against these goals.
    """
    pos, quat = resample_poses(clip.pos, clip.quat, clip.fps, FPS)
    feet_planted = human_planted(pos)
    calibration = calibrate(models.lite, clip.rest)
    base_pos, base_quat, joint_pos, lift = solve_mesh(
        models.joint_names, pos, quat, objects, feet_planted, calibration.scale, FPS
    )

    bodies = [HUMAN_BODIES.index(pair.human) for pair in LITE_PAIRS.values()]
    rotation = quat_matrices(quat[:, bodies])
    offset = calibration.rest_pos - np.stack([calibration.joints[pair.human] for pair in LITE_PAIRS.values()])
    goal_pos = calibration.scale * pos[:, bodies] + (rotation @ offset[..., None])[..., 0]
    goal_pos[..., 2] += lift
    goal_quat = quat_mul(quat[:, bodies], calibration.rest_quat)
    goal_pos[:, 0], goal_quat[:, 0] = base_pos, base_quat
    links = tuple(LITE_PAIRS)
    metrics = motion_metrics(models, base_pos, base_quat, joint_pos, links, goal_pos, goal_quat, feet_planted)
    if holding is not None:
        weight = hold_weights(holding, clip.fps, len(pos))
        metrics["hold_gap_cm"] = _hold_gap(models, base_pos, base_quat, joint_pos, goal_pos, weight)
    return Clip(
        source_fps=clip.fps,
        source_joint_names=(),
        source_joint_pos=np.zeros((clip.pos.shape[0], 0), dtype=np.float32),
        source_bodies=clip.source_bodies,
        source_pos=clip.source_pos,
        source_quat=clip.source_quat,
        joint_pos=joint_pos,
        goal_links=links,
        goal_sources=tuple(pair.human for pair in LITE_PAIRS.values()),
        goal_pos=goal_pos.astype(np.float32),
        goal_quat=goal_quat.astype(np.float32),
        metrics=metrics,
        active_joints=tuple(sorted(body_joint_names(models.lite))),
        scale=calibration.scale,
        lift=lift,
    )


def _mesh_objects(objects: Objects, meshes: dict[str, Path], fps: float) -> list[MeshObject]:
    """Return the objects of a clip that have a mesh, at :data:`store.FPS`, for the mesh method.

    An object with no mesh, such as a table that only a rigid body tracks, or with no pose in any
    frame, is left out. A frame with no pose gets one from the frames around it.
    """
    out = []
    for index, kind in enumerate(objects.types):
        known = np.isfinite(objects.pos[index]).all(axis=-1) & np.isfinite(objects.quat[index]).all(axis=-1)
        if kind not in meshes or objects.pose_frames[index] != "mesh" or not known.any():
            continue
        pos = np.nan_to_num(objects.pos[index][:, None].astype(np.float64))
        rotation = quat_matrices(np.where(known[:, None], objects.quat[index], [1.0, 0.0, 0.0, 0.0]))[:, None]
        fill_gaps(rotation, pos, ~known)
        pos, quat = resample_poses(pos, wxyz(rotation), fps, FPS)
        scale = 1.0 if objects.scale is None else float(np.median(objects.scale[index][known]))
        out.append(MeshObject(mesh=meshes[kind], scale=scale, pos=pos[:, 0], quat=quat[:, 0]))
    return out


def _hold_gap(
    models: Models, base_pos: np.ndarray, base_quat: np.ndarray, joint_pos: np.ndarray, goal_pos: np.ndarray,
    weight: np.ndarray,
) -> float:
    """Return how far, in cm, a hand that holds an object stays from its place on the object.

    The place is the hand goal of :func:`ik.human.hold` at full weight: the scaled human hand.
    The result is the median over the frames where a hand holds, and NaN if no hand holds.
    """
    hands = ("left_hand", "right_hand")
    reached, _ = world_poses(models.lite, models.joint_addrs, joint_pos, base_pos, base_quat, hands)
    links = list(LITE_PAIRS)
    gap = np.linalg.norm(reached[:, -2:] - goal_pos[:, [links.index(hand) for hand in hands]], axis=-1)
    held = weight > 1.0 - 1e-6
    return float(np.median(gap[held]) * 100.0) if held.any() else float("nan")
