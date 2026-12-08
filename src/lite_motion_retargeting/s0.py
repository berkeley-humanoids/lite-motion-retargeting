"""The System 0 fields of a retargeted motion at 50 Hz: velocities, key bodies, velocity labels and masks.

Each field follows ``Fluctlight/docs/s0-spec.md``:

* **Velocities** are central differences, as mjlab's ``csv_to_npz.py`` computes them:
  ``np.gradient`` for the root position and the joints, and the rotation from frame t - 1 to
  frame t + 1 for the angular velocity. At the first and last frame, ``np.gradient`` takes the
  one-sided difference, and the angular velocity copies its neighbour, as mjlab does. Both
  root velocities are in the world frame.
* **Key bodies** (spec §4.1): the six-point bodies, then the elbows and knees. A key body takes
  its position from one MJCF body and its rotation from another, then turns by a fixed
  offset. The offset puts the key body on the world axes in the zero pose, which is the T-pose
  of Lite Pro, with the pelvis at the origin.
* **Velocity labels** (spec §4.3 and §7): vx and vy in the heading frame of each frame, the yaw
  rate, and the pelvis height above the lower sole. Each is averaged over ±0.5 s inside the
  motion.
* **Masks**: ``velocity_valid`` holds where the pelvis tilts less than 30° and the averaged
  height is at least 0.4 m. ``flat_ground`` holds where the robot rests on the floor: the
  lowest body origin stays at most :data:`feasibility.ELEVATED` above z = 0, by its median over
  ±0.5 s. This is the height of the elevated-support check of SuperMimic's filter, so lying on
  the floor counts as flat, and standing on a box does not. A foot contact is
  :func:`kinematics.planted` of the lowest sole point.
"""

from typing import NamedTuple

import mujoco
import numpy as np
from scipy.ndimage import median_filter

from .feasibility import ELEVATED
from .kinematics import planted, quat_mul, sole_points, world_poses
from .robots import FEET, body_id, body_ids

#: Key body -> the MJCF body of its position, and the MJCF body of its rotation. The elbow and
#: the knee sit at their joint, and turn with the upper arm and the thigh (spec §4.1).
KEY_BODIES: dict[str, tuple[str, str]] = {
    "pelvis": ("pelvis", "pelvis"),
    "head": ("head", "head"),
    "left_hand": ("left_hand", "left_hand"),
    "right_hand": ("right_hand", "right_hand"),
    "left_foot": ("left_foot", "left_foot"),
    "right_foot": ("right_foot", "right_foot"),
    "left_elbow": ("left_elbow_pitch", "left_shoulder_yaw"),
    "right_elbow": ("right_elbow_pitch", "right_shoulder_yaw"),
    "left_knee": ("left_knee_pitch", "left_hip_yaw"),
    "right_knee": ("right_knee_pitch", "right_hip_yaw"),
}

VELOCITY_LABELS: tuple[str, ...] = ("vx", "vy", "yaw_rate", "height")
MASKS: tuple[str, ...] = ("velocity_valid", "flat_ground", "left_foot_contact", "right_foot_contact")

#: s. The half width of the window that averages the labels, about one stride.
LABEL_WINDOW: float = 0.5
#: m. Below this averaged pelvis height, a step has no velocity label.
MIN_HEIGHT: float = 0.4
#: rad. Above this pelvis tilt, a step has no velocity label.
MAX_TILT: float = np.radians(30.0)


class S0Fields(NamedTuple):
    #: ``(T, 6)``: the world linear velocity of the root, then its world angular velocity.
    root_velocity: np.ndarray
    #: ``(T, J)``.
    joint_velocity: np.ndarray
    #: ``(T, K, 3)`` and wxyz ``(T, K, 4)``, world, in the order of :data:`KEY_BODIES`.
    key_pos: np.ndarray
    key_quat: np.ndarray
    #: ``(T, 4)``, in the order of :data:`VELOCITY_LABELS`.
    velocity_labels: np.ndarray
    #: ``(T, 4)`` bool, in the order of :data:`MASKS`.
    masks: np.ndarray
    #: ``(T, 2, 3)``: the lowest sole point of each foot of :data:`robots.FEET`.
    soles: np.ndarray
    #: ``(T,)``: the height of the lowest body origin.
    lowest: np.ndarray


def key_body_offsets(lite: mujoco.MjModel) -> np.ndarray:
    """Return the wxyz rotation offset of each key body, ``(K, 4)``.

    ``lite`` is the model with the pelvis welded to the origin, so its zero pose stands at the
    origin, facing +x.
    """
    data = mujoco.MjData(lite)
    mujoco.mj_kinematics(lite, data)
    rest = np.stack([data.xquat[body_id(lite, rotation)] for _, rotation in KEY_BODIES.values()])
    return (rest * (1.0, -1.0, -1.0, -1.0)).astype(np.float32)


def angular_velocity(quat: np.ndarray, fps: int) -> np.ndarray:
    """Return the world angular velocity of a wxyz rotation track ``(T, 4)``, ``(T, 3)``.

    The rotation from frame t - 1 to frame t + 1, over two frame periods, as mjlab's
    ``_so3_derivative``. The rotation takes the short way, because a quaternion can flip sign
    between frames.
    """
    step = quat_mul(quat[2:], quat[:-2] * (1.0, -1.0, -1.0, -1.0))
    step = np.where(step[..., :1] < 0.0, -step, step)
    sin_half = np.linalg.norm(step[..., 1:], axis=-1)
    angle = 2.0 * np.arctan2(sin_half, step[..., 0])
    # As the step goes to zero, angle / sin_half goes to 2, which is the value to use there.
    scale = np.divide(angle, sin_half, out=np.full_like(angle, 2.0), where=sin_half > 1e-12)
    omega = step[..., 1:] * (scale * fps / 2.0)[..., None]
    return np.concatenate([omega[:1], omega, omega[-1:]])


def lowest_origin(
    lite: mujoco.MjModel, joint_addrs: np.ndarray, joint_pos: np.ndarray, base_pos: np.ndarray, base_quat: np.ndarray
) -> np.ndarray:
    """Return the world height of the lowest body origin of the robot in each frame, ``(T,)``.

    The bodies are those of :func:`robots.body_ids`, without the fingers.
    """
    data = mujoco.MjData(lite)
    bodies = list(body_ids(lite))
    origins = np.empty((len(joint_pos), len(bodies), 3))
    for t in range(len(joint_pos)):
        data.qpos[joint_addrs] = joint_pos[t]
        mujoco.mj_kinematics(lite, data)
        origins[t] = data.xpos[bodies]
    w, x, y, z = base_quat.astype(np.float64).T
    # The third row of the base rotation matrix turns a pelvis-frame point into a world height.
    up = np.stack([2.0 * (x * z - w * y), 2.0 * (y * z + w * x), 1.0 - 2.0 * (x * x + y * y)], axis=1)
    return (base_pos[:, 2, None] + np.einsum("tj,tbj->tb", up, origins)).min(axis=1)


def window_mean(values: np.ndarray, half: int) -> np.ndarray:
    """Return the mean of ``values`` ``(T, N)`` over ``±half`` frames, cut at the ends of the motion."""
    total = np.concatenate([np.zeros((1, values.shape[1])), np.cumsum(values, axis=0)])
    frames = np.arange(len(values))
    lo, hi = np.maximum(frames - half, 0), np.minimum(frames + half, len(values) - 1)
    return (total[hi + 1] - total[lo]) / (hi - lo + 1)[:, None]


def s0_fields(
    lite: mujoco.MjModel,
    joint_addrs: np.ndarray,
    joint_pos: np.ndarray,
    base_pos: np.ndarray,
    base_quat: np.ndarray,
    body_joints: np.ndarray,
    fps: int,
) -> S0Fields:
    """Compute the System 0 fields of one retargeted motion.

    ``lite``, ``joint_addrs`` and ``joint_pos`` are as :func:`kinematics.world_poses` takes them,
    with every joint of the model. ``body_joints`` indexes the columns of ``joint_pos`` that
    System 0 moves.
    """
    if len(joint_pos) < 3:
        raise ValueError(f"{len(joint_pos)} frames: a central difference needs at least 3.")
    linear = np.gradient(base_pos.astype(np.float64), 1.0 / fps, axis=0)
    angular = angular_velocity(base_quat.astype(np.float64), fps)
    joint_velocity = np.gradient(joint_pos[:, body_joints].astype(np.float64), 1.0 / fps, axis=0)

    bodies = sorted({body for pair in KEY_BODIES.values() for body in pair})
    pos, quat = world_poses(lite, joint_addrs, joint_pos, base_pos, base_quat, tuple(bodies))
    at = {body: index + 1 for index, body in enumerate(bodies)}
    key_pos = pos[:, [at[position] for position, _ in KEY_BODIES.values()]]
    key_quat = quat_mul(quat[:, [at[rotation] for _, rotation in KEY_BODIES.values()]], key_body_offsets(lite))
    key_quat = np.where(key_quat[..., :1] < 0.0, -key_quat, key_quat)

    soles = sole_points(lite, joint_addrs, joint_pos, base_pos, base_quat, FEET)
    ground = soles[..., 2].min(axis=1)
    w, x, y, z = base_quat.astype(np.float64).T
    yaw = np.arctan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))
    cos, sin = np.cos(yaw), np.sin(yaw)
    half = round(LABEL_WINDOW * fps)
    labels = window_mean(np.stack([
        cos * linear[:, 0] + sin * linear[:, 1],
        -sin * linear[:, 0] + cos * linear[:, 1],
        angular[:, 2],
        base_pos[:, 2] - ground,
    ], axis=1), half)

    tilt = np.arccos(np.clip(1.0 - 2.0 * (x * x + y * y), -1.0, 1.0))
    lowest = lowest_origin(lite, joint_addrs, joint_pos, base_pos, base_quat)
    masks = np.stack([
        (tilt < MAX_TILT) & (labels[:, 3] >= MIN_HEIGHT),
        median_filter(lowest, size=2 * half + 1, mode="nearest") <= ELEVATED,
        *planted(soles[:, :, None], fps).T,
    ], axis=1)
    return S0Fields(
        root_velocity=np.concatenate([linear, angular], axis=1),
        joint_velocity=joint_velocity,
        key_pos=key_pos,
        key_quat=key_quat.astype(np.float32),
        velocity_labels=labels,
        masks=masks,
        soles=soles,
        lowest=lowest,
    )
