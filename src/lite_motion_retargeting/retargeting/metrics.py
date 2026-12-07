from typing import TYPE_CHECKING

import numpy as np
from scipy.spatial.transform import Rotation

from ..kinematics import lowest_points, sole, world_poses
from ..robots import FEET
from ..store import FPS

if TYPE_CHECKING:
    from . import Models

CONTACT_GAP: float = 0.01  # m

SUMMARY: dict[str, tuple[str, str]] = {
    "foot_error_cm": ("foot_error_cm", "mean"),
    "foot_angle_deg": ("foot_angle_deg", "mean"),
    "hand_error_cm": ("hand_error_cm", "mean"),
    "hand_angle_deg": ("hand_angle_deg", "mean"),
    "foot_slide_cm_s": ("foot_slide_cm_s", "mean"),
    "foot_slide_median_cm_s": ("foot_slide_cm_s", "median"),
    "near_floor_slide_cm_s": ("near_floor_slide_cm_s", "mean"),
    "near_floor_slide_median_cm_s": ("near_floor_slide_cm_s", "median"),
    "planted_gap_cm": ("planted_gap_cm", "mean"),
    "penetration_cm": ("penetration_cm", "p95"),
    "joint_speed_max": ("joint_speed", "max"),
}

LIMBS: tuple[tuple[str, str], ...] = (
    ("left_hip_yaw", "left_knee_pitch"),
    ("left_knee_pitch", "left_foot"),
    ("right_hip_yaw", "right_knee_pitch"),
    ("right_knee_pitch", "right_foot"),
    ("left_shoulder_yaw", "left_elbow_pitch"),
    ("left_elbow_pitch", "left_hand"),
    ("right_shoulder_yaw", "right_elbow_pitch"),
    ("right_elbow_pitch", "right_hand"),
)

ROOT_WINDOW: float = 1.0  # s


def motion_samples(
    models: "Models",
    base_pos: np.ndarray,
    base_quat: np.ndarray,
    joint_pos: np.ndarray,
    goal_links: tuple[str, ...],
    goal_pos: np.ndarray,
    goal_quat: np.ndarray,
    feet_planted: np.ndarray,
) -> dict[str, np.ndarray]:
    reached_pos, reached_quat = world_poses(
        models.lite, models.joint_addrs, joint_pos, base_pos, base_quat, goal_links[1:]
    )
    error = np.linalg.norm(reached_pos - goal_pos, axis=-1) * 100.0
    dot = np.abs(np.sum(reached_quat * goal_quat, axis=-1))
    angle = np.degrees(2.0 * np.arccos(np.clip(dot, 0.0, 1.0)))
    feet = [goal_links.index(link) for link in FEET]
    hands = [goal_links.index(link) for link in ("left_hand", "right_hand")]

    both = feet_planted[1:] & feet_planted[:-1]
    foot_pos = reached_pos[:, feet]
    foot_rot = Rotation.from_quat(reached_quat[:, feet].reshape(-1, 4)[:, [1, 2, 3, 0]])
    foot_rot = foot_rot.as_matrix().reshape(*foot_pos.shape[:2], 3, 3)
    soles = lowest_points(sole(models.lite, FEET), foot_pos, foot_rot)
    # Follow the frame-t sole point as a point of the foot, so a foot that rolls does not slide.
    local = np.einsum("tfji,tfj->tfi", foot_rot[:-1], soles[:-1] - foot_pos[:-1])
    moved = foot_pos[1:] + np.einsum("tfij,tfj->tfi", foot_rot[1:], local)
    speed = np.linalg.norm(moved[..., :2] - soles[:-1, :, :2], axis=-1) * FPS * 100.0
    near = soles[..., 2] < CONTACT_GAP
    return {
        "foot_error_cm": error[:, feet],
        "foot_angle_deg": angle[:, feet],
        "hand_error_cm": error[:, hands],
        "hand_angle_deg": angle[:, hands],
        "foot_slide_cm_s": speed[both],
        "near_floor_slide_cm_s": speed[near[1:] & near[:-1]],
        "planted_gap_cm": np.abs(soles[..., 2][feet_planted]) * 100.0,
        "penetration_cm": np.maximum(-soles[:, :, 2].min(axis=1), 0.0) * 100.0,
        "joint_speed": np.abs(np.diff(joint_pos, axis=0)).max(axis=1) * FPS,
        "near_floor": near,
        "link_pos": reached_pos,
    }


def summarize(samples: dict[str, np.ndarray]) -> dict[str, float]:
    # UMR samples have no goal errors.
    return {metric: statistic(samples.get(key, np.zeros(0)), how) for metric, (key, how) in SUMMARY.items()}


def motion_metrics(
    models: "Models",
    base_pos: np.ndarray,
    base_quat: np.ndarray,
    joint_pos: np.ndarray,
    goal_links: tuple[str, ...],
    goal_pos: np.ndarray,
    goal_quat: np.ndarray,
    feet_planted: np.ndarray,
) -> dict[str, float]:
    return summarize(motion_samples(
        models, base_pos, base_quat, joint_pos, goal_links, goal_pos, goal_quat, feet_planted
    ))


def statistic(values: np.ndarray, how: str) -> float:
    if values.size == 0:
        return float("nan")
    if how == "mean":
        return float(values.mean())
    if how == "median":
        return float(np.median(values))
    if how == "max":
        return float(values.max())
    return float(np.percentile(values, int(how[1:])))


def contact_iou(near: np.ndarray, planted: np.ndarray) -> float:
    union = (near | planted).sum()
    return float((near & planted).sum() / union * 100.0) if union else float("nan")


def fidelity(
    link_pos: np.ndarray, base_pos: np.ndarray, links: tuple[str, ...], ref_pos: np.ndarray | None
) -> dict[str, np.ndarray]:
    # ref_pos holds the goals before plant moves them, or None for a G1 source.
    if ref_pos is None:
        return {"limb_angle_deg": np.zeros(0), "root_error_cm": np.zeros(0)}
    pairs = [(links.index(a), links.index(b)) for a, b in LIMBS if a in links and b in links]
    robot = np.stack([link_pos[:, b] - link_pos[:, a] for a, b in pairs], axis=1)
    source = np.stack([ref_pos[:, b] - ref_pos[:, a] for a, b in pairs], axis=1)
    cos = np.sum(robot * source, axis=-1) / (
        np.linalg.norm(robot, axis=-1) * np.linalg.norm(source, axis=-1)
    )
    window = round(ROOT_WINDOW * FPS)
    move = base_pos[window:, :2] - base_pos[:-window, :2]
    ref_move = ref_pos[window:, 0, :2] - ref_pos[:-window, 0, :2]
    return {
        "limb_angle_deg": np.degrees(np.arccos(np.clip(cos, -1.0, 1.0))).ravel(),
        "root_error_cm": np.linalg.norm(move - ref_move, axis=-1) * 100.0,
    }
