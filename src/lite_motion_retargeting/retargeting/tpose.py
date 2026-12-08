"""T-pose calibration: turn the rest frame of each human body onto the frame of its Lite link.

A rest-normalized rotation ``q`` is identity in the T-pose of the source. A method that copies
rotations puts a Lite link at ``q`` times the rotation of the link in the Lite zero pose, so the two
T-poses must agree. They do not quite: a human elbow or knee bends about an axis that differs from
the Lite joint axis, and a human foot stands flat at a tilt. The correction ``D`` of each body turns
the source rest frame onto the Lite one, and the corrected rotation is ``q D^-1``:

* upper arm, forearm, thigh and shin: ``D`` turns the rest segment onto the Lite segment, and the
  elbow or knee axis of the source as close as it can onto the Lite joint axis. A Lite limb then
  points where the human limb points, and bends about its own joint where the human bends.
* hand: the ``D`` of its forearm, so that the wrist keeps its rest angle.
* foot and toe: a turn about z that points the rest toe forward, then the median tilt of the foot
  while it stands flat. A flat human foot then gives a flat Lite foot.
* pelvis, waist, chest, neck and head: no correction.

The hinge axes and the foot tilts are constants of a source. :func:`fit_tpose` measures them from
clips of the source. :data:`TPOSES` holds them for the sources of the motion dataset, fit on the
segments of the retargeting comparison.
"""

from collections.abc import Iterable
from typing import NamedTuple

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from ..sources.human import HUMAN_BODIES, HumanClip

SIDES: tuple[str, str] = ("left", "right")

#: Limb body -> the two bodies at the ends of its segment.
LIMBS: dict[str, tuple[str, str]] = {
    f"{side}_{body}": (f"{side}_{body}", f"{side}_{child}")
    for side in SIDES
    for body, child in (("shoulder", "elbow"), ("elbow", "hand"), ("hip", "knee"), ("knee", "foot"))
}

#: Limb body -> the hinge of its limb: the parent body, the child body and the Lite joint.
HINGES: dict[str, tuple[str, str, str]] = {
    f"{side}_{body}": (f"{side}_{parent}", f"{side}_{child}", f"{side}_{joint}")
    for side in SIDES
    for body, parent, child, joint in (
        ("shoulder", "shoulder", "elbow", "elbow_pitch"),
        ("elbow", "shoulder", "elbow", "elbow_pitch"),
        ("hip", "hip", "knee", "knee_pitch"),
        ("knee", "hip", "knee", "knee_pitch"),
    )
}

#: Radians. :func:`fit_tpose` fits a hinge axis on the frames where the joint bends more than this.
HINGE_MIN_BEND: float = np.radians(20.0)


class TPose(NamedTuple):
    """The T-pose constants of one source."""

    #: Side -> the tilt of the flat foot, wxyz, after the turn that points the rest toe forward.
    feet: dict[str, tuple[float, float, float, float]]
    #: Lite elbow or knee joint -> the main bend axis of that joint, in the source rest frame.
    hinges: dict[str, tuple[float, float, float]]


TPOSES: dict[str, TPose] = {
    "lafan1bvh": TPose(
        feet={"left": (0.999975, -0.001567, 0.006941, -0.000089), "right": (0.999955, 0.007414, -0.005844, 0.000209)},
        hinges={
            "left_elbow_pitch": (-0.165105, 0.034290, 0.985680),
            "right_elbow_pitch": (0.174131, 0.037250, -0.984018),
            "left_knee_pitch": (0.014337, 0.999890, -0.003815),
            "right_knee_pitch": (-0.064025, 0.996901, -0.045700),
        },
    ),
    "seed": TPose(
        feet={"left": (0.995960, -0.011249, -0.089090, -0.000971), "right": (0.995981, 0.010545, -0.088932, 0.000903)},
        hinges={
            "left_elbow_pitch": (0.027711, 0.016335, 0.999483),
            "right_elbow_pitch": (-0.027861, 0.021895, -0.999372),
            "left_knee_pitch": (-0.000009, 1.000000, -0.000004),
            "right_knee_pitch": (0.000010, 1.000000, -0.000001),
        },
    ),
    "robomocap": TPose(
        feet={"left": (0.999589, 0.028651, 0.001307, -0.000200), "right": (0.999986, -0.002415, -0.004632, -0.000297)},
        hinges={
            "left_elbow_pitch": (0.071815, 0.046061, 0.996354),
            "right_elbow_pitch": (0.129686, 0.078674, -0.988429),
            "left_knee_pitch": (-0.007462, 0.999292, 0.036863),
            "right_knee_pitch": (0.006963, 0.999710, 0.023039),
        },
    ),
    "omomo": TPose(
        feet={"left": (0.998402, -0.007284, -0.056034, -0.000419), "right": (0.999648, 0.008304, -0.025178, 0.000209)},
        hinges={
            "left_elbow_pitch": (-0.177196, 0.216874, 0.959983),
            "right_elbow_pitch": (0.335392, 0.234057, -0.912540),
            "left_knee_pitch": (-0.231046, 0.968898, -0.088625),
            "right_knee_pitch": (0.101927, 0.992952, -0.060477),
        },
    ),
}


def correct(
    lite: mujoco.MjModel, joints: dict[str, np.ndarray], clip: HumanClip, tpose: TPose
) -> HumanClip:
    """Return ``clip`` with the corrected rotation ``q D^-1`` of each body.

    ``lite`` is the model with the pelvis welded to the origin, and ``joints`` holds the Lite joint
    of each human body in the zero pose, as ``ik.human.calibrate`` measures it.
    """
    corrections = _corrections(lite, joints, clip.rest, tpose)
    quat = np.empty_like(clip.quat)
    for body in range(len(HUMAN_BODIES)):
        quat[:, body] = _wxyz(_rotation(clip.quat[:, body]) * corrections[body].inv())
    return clip._replace(quat=quat)


def fit_tpose(lite: mujoco.MjModel, clips: Iterable[HumanClip]) -> TPose:
    """Measure the T-pose constants of a source from its ``clips``.

    The foot tilt is the mean rotation of each foot over the frames where it stands flat and still,
    with the pelvis up. The hinge axis is the main axis of the bend of each elbow and knee, signed
    like the Lite joint axis.
    """
    axes = _lite_axes(lite)
    tilts: dict[str, list[np.ndarray]] = {side: [] for side in SIDES}
    bends: dict[str, list[np.ndarray]] = {}
    for clip in clips:
        for side in SIDES:
            step, flat = _standing(clip, side)
            if flat.any():
                foot = _rotation(clip.quat[::step][flat, HUMAN_BODIES.index(f"{side}_foot")])
                foot = foot * _toe_yaw(clip.rest, side).inv()
                forward = foot.apply([1.0, 0.0, 0.0])
                heading = Rotation.from_euler("z", np.arctan2(forward[:, 1], forward[:, 0]))
                tilts[side].append((heading.inv() * foot).as_quat())
        quat = clip.quat[::4]
        for parent, child, joint in set(HINGES.values()):
            turn = _rotation(quat[:, HUMAN_BODIES.index(parent)]).inv() * _rotation(quat[:, HUMAN_BODIES.index(child)])
            bends.setdefault(joint, []).append(turn.as_rotvec())
    hinges = {}
    for joint, rotvecs in bends.items():
        rotvec = np.concatenate(rotvecs)
        angle = np.linalg.norm(rotvec, axis=1)
        keep = angle > HINGE_MIN_BEND
        direction = rotvec[keep] / angle[keep, None]
        main = np.linalg.eigh((direction * angle[keep, None]).T @ direction)[1][:, -1]
        hinges[joint] = tuple((main * np.sign(main @ axes[joint])).tolist())
    feet = {side: tuple(_wxyz(Rotation.from_quat(np.concatenate(tilts[side])).mean()).tolist()) for side in SIDES}
    return TPose(feet=feet, hinges=hinges)


def _corrections(lite: mujoco.MjModel, joints: dict[str, np.ndarray], rest: np.ndarray, tpose: TPose) -> Rotation:
    """Return the correction ``D`` of each body of :data:`HUMAN_BODIES`, as one stack."""
    axes = _lite_axes(lite)
    index = HUMAN_BODIES.index
    out = [Rotation.identity()] * len(HUMAN_BODIES)
    for body, (start, end) in LIMBS.items():
        joint = HINGES[body][2]
        out[index(body)] = _align(
            rest[index(end)] - rest[index(start)], np.asarray(tpose.hinges[joint]), joints[end] - joints[start], axes[joint]
        )
    for side in SIDES:
        out[index(f"{side}_hand")] = out[index(f"{side}_elbow")]
        foot = _rotation(np.asarray(tpose.feet[side])) * _toe_yaw(rest, side)
        out[index(f"{side}_foot")] = out[index(f"{side}_toe")] = foot
    return Rotation.concatenate(out)


def _align(bone_from: np.ndarray, hinge_from: np.ndarray, bone_to: np.ndarray, hinge_to: np.ndarray) -> Rotation:
    """Return the rotation that turns ``bone_from`` onto ``bone_to``, and the hinge as close as it can."""

    def frame(bone: np.ndarray, hinge: np.ndarray) -> np.ndarray:
        bone = bone / np.linalg.norm(bone)
        normal = hinge - bone * (hinge @ bone)
        normal /= np.linalg.norm(normal)
        return np.stack([bone, normal, np.cross(bone, normal)], axis=1)

    return Rotation.from_matrix(frame(bone_to, hinge_to) @ frame(bone_from, hinge_from).T)


def _toe_yaw(rest: np.ndarray, side: str) -> Rotation:
    """Return the turn about z that points the rest toe of ``side`` along +x."""
    toe = rest[HUMAN_BODIES.index(f"{side}_toe")] - rest[HUMAN_BODIES.index(f"{side}_foot")]
    return Rotation.from_euler("z", -np.arctan2(toe[1], toe[0]))


def _standing(clip: HumanClip, side: str) -> tuple[int, np.ndarray]:
    """Return the frame step to about 30 Hz, and the frames at that step where the foot stands flat.

    A foot stands flat while the pelvis is above 0.85 of its rest height, the foot is within 2 cm
    of its rest height, and the foot moves slower than 0.1 m/s.
    """
    step = max(1, round(clip.fps / 30))
    foot = HUMAN_BODIES.index(f"{side}_foot")
    pos = clip.pos[::step]
    speed = np.r_[np.inf, np.linalg.norm(np.diff(pos[:, foot], axis=0), axis=1) * clip.fps / step]
    pelvis_up = pos[:, 0, 2] > 0.85 * clip.rest[0, 2]
    return step, pelvis_up & (pos[:, foot, 2] < clip.rest[foot, 2] + 0.02) & (speed < 0.1)


def _lite_axes(lite: mujoco.MjModel) -> dict[str, np.ndarray]:
    """Return the world axis of each Lite joint in the zero pose."""
    data = mujoco.MjData(lite)
    mujoco.mj_kinematics(lite, data)
    return {lite.joint(joint).name: data.xaxis[joint].copy() for joint in range(lite.njnt)}


def _rotation(quat: np.ndarray) -> Rotation:
    """Convert wxyz quaternions to a Rotation."""
    return Rotation.from_quat(np.asarray(quat, dtype=np.float64)[..., [1, 2, 3, 0]])


def _wxyz(rotation: Rotation) -> np.ndarray:
    """Convert a Rotation to wxyz quaternions with ``w >= 0``."""
    xyzw = rotation.as_quat()
    xyzw = np.where(xyzw[..., 3:] < 0, -xyzw, xyzw)
    return xyzw[..., [3, 0, 1, 2]]
