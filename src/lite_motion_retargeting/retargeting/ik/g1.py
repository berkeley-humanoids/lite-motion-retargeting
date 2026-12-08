from typing import TYPE_CHECKING

import mujoco
import numpy as np

from ...robots import BASE_BODY, G1_JOINT_NAMES, body_id, joint_qpos_addr

if TYPE_CHECKING:
    from .. import Models

# MuJoCo fuses the fixed G1 link *_rubber_hand into *_wrist_yaw_link.
IK_BODY_PAIRS: dict[str, str] = {
    "left_foot": "left_ankle_roll_link",
    "right_foot": "right_ankle_roll_link",
    "left_hand": "left_wrist_yaw_link",
    "right_hand": "right_wrist_yaw_link",
}

ROBOT_BODIES: tuple[str, ...] = (BASE_BODY, *IK_BODY_PAIRS)
SOURCE_BODIES: tuple[str, ...] = (BASE_BODY, *IK_BODY_PAIRS.values())

# The waist and wrist chains order their joints differently on the two robots. The waist
# maps by name, which is approximate when two or more waist joints are not zero. The waist
# pitch turns the opposite way: +0.3 rad bends the G1 torso 17° forward and the Lite chest
# 17° back. The wrists map by position in the chain, and the two URDFs turn the first wrist
# joint in opposite directions.
# The shoulder roll and elbow offsets turn the G1 rest pose, arms down, into the Lite T-pose.
G1_TO_LITE: dict[str, tuple[str, int, float]] = {
    "left_hip_pitch_joint":      ("left_hip_pitch",      +1, 0.0),
    "left_hip_roll_joint":       ("left_hip_roll",       +1, 0.0),
    "left_hip_yaw_joint":        ("left_hip_yaw",        +1, 0.0),
    "left_knee_joint":           ("left_knee_pitch",     +1, 0.0),
    "left_ankle_pitch_joint":    ("left_ankle_pitch",    +1, 0.0),
    "left_ankle_roll_joint":     ("left_ankle_roll",     +1, 0.0),
    "right_hip_pitch_joint":     ("right_hip_pitch",     +1, 0.0),
    "right_hip_roll_joint":      ("right_hip_roll",      +1, 0.0),
    "right_hip_yaw_joint":       ("right_hip_yaw",       +1, 0.0),
    "right_knee_joint":          ("right_knee_pitch",    +1, 0.0),
    "right_ankle_pitch_joint":   ("right_ankle_pitch",   +1, 0.0),
    "right_ankle_roll_joint":    ("right_ankle_roll",    +1, 0.0),
    "waist_yaw_joint":           ("waist_yaw",           +1, 0.0),
    "waist_roll_joint":          ("waist_roll",          +1, 0.0),
    "waist_pitch_joint":         ("waist_pitch",         -1, 0.0),
    "left_shoulder_pitch_joint": ("left_shoulder_pitch", +1, 0.0),
    "left_shoulder_roll_joint":  ("left_shoulder_roll",  +1, -1.5708),
    "left_shoulder_yaw_joint":   ("left_shoulder_yaw",   +1, 0.0),
    "left_elbow_joint":          ("left_elbow_pitch",    +1, -1.5708),
    "left_wrist_roll_joint":     ("left_wrist_yaw",      -1, 0.0),
    "left_wrist_pitch_joint":    ("left_wrist_roll",     +1, 0.0),
    "left_wrist_yaw_joint":      ("left_wrist_pitch",    +1, 0.0),
    "right_shoulder_pitch_joint":("right_shoulder_pitch",+1, 0.0),
    "right_shoulder_roll_joint": ("right_shoulder_roll", +1, +1.5708),
    "right_shoulder_yaw_joint":  ("right_shoulder_yaw",  +1, 0.0),
    "right_elbow_joint":         ("right_elbow_pitch",   +1, -1.5708),
    "right_wrist_roll_joint":    ("right_wrist_yaw",     -1, 0.0),
    "right_wrist_pitch_joint":   ("right_wrist_roll",    +1, 0.0),
    "right_wrist_yaw_joint":     ("right_wrist_pitch",   +1, 0.0),
}

G1_DRIVEN: tuple[str, ...] = tuple(lite for lite, _, _ in G1_TO_LITE.values())

_NEWTON_STEPS: int = 15


def _rest_frame_conversions(g1: mujoco.MjModel, lite: mujoco.MjModel) -> dict[str, np.ndarray]:
    # With R_target = R_g1 @ R_conv, a Lite link turns from its rest as its G1 link turns from
    # the G1 rest. The Lite rest is the step-1 copy of the G1 rest.
    g1_data = mujoco.MjData(g1)
    mujoco.mj_kinematics(g1, g1_data)
    lite_data = mujoco.MjData(lite)
    for lite_name, _, offset in G1_TO_LITE.values():
        lite_data.qpos[joint_qpos_addr(lite, lite_name)] = offset
    mujoco.mj_kinematics(lite, lite_data)

    out: dict[str, np.ndarray] = {}
    for lite_name, g1_name in IK_BODY_PAIRS.items():
        R_g1 = g1_data.xmat[body_id(g1, g1_name)].reshape(3, 3)
        R_lite = lite_data.xmat[body_id(lite, lite_name)].reshape(3, 3)
        out[lite_name] = R_g1.T @ R_lite
    return out


def goal_conversions(g1: mujoco.MjModel, lite: mujoco.MjModel) -> np.ndarray:
    """Return the wxyz rotation of each body of ``ROBOT_BODIES`` from the G1 frame convention to Lite."""
    conversions = _rest_frame_conversions(g1, lite)
    quats = np.zeros((len(ROBOT_BODIES), 4))
    quats[0] = (1.0, 0.0, 0.0, 0.0)
    for index, lite_name in enumerate(IK_BODY_PAIRS, start=1):
        mujoco.mju_mat2Quat(quats[index], conversions[lite_name].reshape(9))
    return quats


def step1_direct_remap(g1_joint_pos: np.ndarray, joint_names: tuple[str, ...]) -> np.ndarray:
    lite_names, signs, offsets = zip(*(G1_TO_LITE[name] for name in G1_JOINT_NAMES), strict=True)
    joint_pos = np.zeros((g1_joint_pos.shape[0], len(joint_names)), dtype=np.float32)
    joint_pos[:, [joint_names.index(name) for name in lite_names]] = (
        np.asarray(signs, dtype=np.float32) * g1_joint_pos + np.asarray(offsets, dtype=np.float32)
    )
    return joint_pos


def _posture_cost(lite: mujoco.MjModel) -> np.ndarray:
    cost = np.full(lite.nv, 1e3, dtype=np.float64)
    for jid in range(lite.njnt):
        name = mujoco.mj_id2name(lite, mujoco.mjtObj.mjOBJ_JOINT, jid)
        if name not in G1_DRIVEN:
            continue
        dof = int(lite.jnt_dofadr[jid])
        if any(limb in name for limb in ("hip", "knee", "ankle", "shoulder", "elbow", "wrist")):
            cost[dof] = 1.0
        elif "waist" in name:
            # A stiff waist makes the IK reach a hand goal with the arm, not by turning the torso.
            cost[dof] = 10.0
    return cost


def step2_ik_refine(models: "Models", g1_joint_pos: np.ndarray, step1_joint_pos: np.ndarray) -> np.ndarray:
    import mink

    g1_data = mujoco.MjData(models.g1)
    conversions = _rest_frame_conversions(models.g1, models.lite)
    configuration = mink.Configuration(models.lite)
    frame_tasks = {
        name: mink.FrameTask(name, "body", position_cost=1.0, orientation_cost=1.0, lm_damping=1.0)
        for name in IK_BODY_PAIRS
    }
    posture_task = mink.PostureTask(models.lite, cost=_posture_cost(models.lite))
    tasks = [*frame_tasks.values(), posture_task]
    limits = [mink.ConfigurationLimit(models.lite)]

    out = step1_joint_pos.copy()
    seed = np.zeros(models.lite.nq, dtype=np.float64)
    for t in range(step1_joint_pos.shape[0]):
        # Both models have a fixed base, so the goals are relative to the pelvis.
        g1_data.qpos[models.g1_addrs] = g1_joint_pos[t]
        mujoco.mj_kinematics(models.g1, g1_data)
        for lite_name, g1_name in IK_BODY_PAIRS.items():
            bid = body_id(models.g1, g1_name)
            target = np.eye(4)
            target[:3, :3] = g1_data.xmat[bid].reshape(3, 3) @ conversions[lite_name]
            target[:3, 3] = g1_data.xpos[bid]
            frame_tasks[lite_name].set_target(mink.SE3.from_matrix(target))

        seed[models.joint_addrs] = step1_joint_pos[t]
        configuration.q[:] = seed
        posture_task.set_target(seed.copy())
        for _ in range(_NEWTON_STEPS):
            vel = mink.solve_ik(
                configuration, tasks, 1.0, solver="daqp", damping=1e-1, limits=limits
            )
            configuration.integrate_inplace(vel, 1.0)
        out[t] = configuration.q[models.joint_addrs]
    return out
