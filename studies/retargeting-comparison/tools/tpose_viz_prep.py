"""Arrays for the T-pose check recordings: each source's T-pose against the Lite zero pose.

Run from $RETARGET_CMP: envs/score/bin/python tools/tpose_viz_prep.py <source>=<segment> ...
One segment per source, for example lafan1bvh=walk1_subject1 robomocap=LM73_session_018.
Writes viz/tpose/<name>.npz and viz/tpose/info.json; tools/tpose_viz_write.py turns them into recordings.

Per source (one segment's rest pose):
* the Lite zero pose (capsules) and its joint skeleton;
* the human T-pose (``rest``), scaled by our pelvis-height ratio;
* our IK for that T-pose as it runs now (rest-normalized identity, thus the Lite zero pose), and with
  the T-pose calibration of tools/tcal.py (the robot copies the human limb directions);
* the elbow and knee axes: Lite joint axis, and the axis that the human motion shows.
Per LAFAN1 take start (a real T-pose): frame 0 of the human and of each method's output.
"""
import json
import os
import sys
from pathlib import Path

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).parent))
from tcal import B, I, LIMBS, corrections, lite_axes, lite_joints, rot, wxyz  # noqa: E402

from lite_motion_retargeting.retargeting import load_models  # noqa: E402
from lite_motion_retargeting.retargeting.ik.human import calibrate, driven_joints, goals, solve_ik  # noqa: E402
from lite_motion_retargeting.robots import joint_qpos_addr  # noqa: E402

ROOT = Path(os.environ.get("RETARGET_CMP", "."))
OUT = ROOT / "viz" / "tpose"
TCAL = json.loads((ROOT / "tcal.json").read_text())
SEGMENTS = dict(arg.split("=", 1) for arg in sys.argv[1:])
FRAME0 = ("lafan1bvh", "dance2_subject1")
METHODS = ("ours", "ours_tcal", "gmr", "gmr_tcal", "mesh")
HINGES = {"left_elbow_pitch": "left_elbow", "right_elbow_pitch": "right_elbow",
          "left_knee_pitch": "left_knee", "right_knee_pitch": "right_knee"}


def capsules(model, data):
    """Return the ends (G, 2, 3) and radii (G,) of the collision capsules and spheres."""
    ends, radii = [], []
    for g in range(model.ngeom):
        if model.geom_contype[g] == 0 and model.geom_conaffinity[g] == 0:
            continue
        if model.geom_type[g] == mujoco.mjtGeom.mjGEOM_CAPSULE:
            axis = data.geom_xmat[g].reshape(3, 3)[:, 2] * model.geom_size[g][1]
            ends.append([data.geom_xpos[g] - axis, data.geom_xpos[g] + axis])
            radii.append(model.geom_size[g][0])
        elif model.geom_type[g] == mujoco.mjtGeom.mjGEOM_SPHERE:
            ends.append([data.geom_xpos[g], data.geom_xpos[g]])
            radii.append(model.geom_size[g][0])
    return np.array(ends), np.array(radii)


def pose_capsules(model, joint_names, base_pos, base_quat, joint_pos):
    data = mujoco.MjData(model)
    data.qpos[:3], data.qpos[3:7] = base_pos, base_quat
    for name, value in zip(joint_names, joint_pos):
        data.qpos[joint_qpos_addr(model, name)] = value
    mujoco.mj_kinematics(model, data)
    ends, radii = capsules(model, data)
    hinges = {j: (data.xaxis[model.joint(j).id].copy(), data.xanchor[model.joint(j).id].copy()) for j in HINGES}
    return ends, radii, hinges


def skeleton(pos, quat, calibration):
    """Our goal skeleton: each joint hangs off its parent by the Lite segment turned by the human rotation."""
    from lite_motion_retargeting.retargeting.ik.human import ANCHORS
    from lite_motion_retargeting.sources.human import HUMAN_PARENTS
    r = rot(quat).as_matrix()
    joints = {"pelvis": calibration.scale * pos[0]}
    for body, parent in HUMAN_PARENTS.items():
        if body in ANCHORS:
            joints[body] = joints[parent] + r[I[parent]] @ (calibration.joints[body] - calibration.joints[parent])
    return np.array([joints.get(b, np.full(3, np.nan)) for b in B])


def solve(models, rest, quat, calibration):
    goal_pos, goal_quat = goals(rest[None], quat[None], calibration)
    base_pos, base_quat, joint_pos = solve_ik(models.floating, models.joint_names, goal_pos, goal_quat)
    active = driven_joints(models.lite)
    joint_pos[:, [n not in active for n in models.joint_names]] = 0.0
    return base_pos[0], base_quat[0], joint_pos[0]


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    models = load_models()
    joints = lite_joints()
    axes = lite_axes()
    info = {}
    for source, seg in SEGMENTS.items():
        d = np.load(ROOT / "inputs" / source / f"{seg}.npz")
        rest = d["rest"].astype(np.float64)
        calibration = calibrate(models.lite, rest)
        ident = np.tile([1.0, 0, 0, 0], (len(B), 1))
        fixed = wxyz(Rotation.concatenate([c.inv() for c in corrections(rest, source, joints)]))
        arrays = {"human": rest * calibration.scale, "lite_joints": skeleton(rest, ident, calibration),
                  "fixed_joints": skeleton(rest, fixed, calibration)}
        for label, q in (("before", ident), ("after", fixed)):
            base_pos, base_quat, joint_pos = solve(models, rest, q, calibration)
            arrays[f"{label}_ends"], arrays["radii"], hinges = pose_capsules(models.floating, models.joint_names, base_pos, base_quat, joint_pos)
            arrays[f"{label}_joint_pos"] = joint_pos
            for j, (axis, anchor) in hinges.items():
                arrays[f"{label}_axis/{j}"], arrays[f"{label}_anchor/{j}"] = axis, anchor
        fix = corrections(rest, source, joints)
        for j, body in HINGES.items():
            parent = {"elbow": "shoulder", "knee": "hip"}[body.split("_")[1]]
            h = np.array(TCAL[source]["hinges"][j])
            arrays[f"axis_lite/{j}"] = axes[j]
            arrays[f"axis_human/{j}"] = h
            arrays[f"axis_fixed/{j}"] = fix[I[f"{body.split('_')[0]}_{parent}"]].apply(h)
        # Limb angles between the human T-pose and Lite, and the joints our IK bends for it after the calibration.
        limbs = {}
        for body, (a, b) in LIMBS.items():
            hv, lv = rest[I[b]] - rest[I[a]], joints[b] - joints[a]
            limbs[f"{a}->{b}"] = float(np.degrees(np.arccos(np.clip(hv @ lv / np.linalg.norm(hv) / np.linalg.norm(lv), -1, 1))))
        moved = {n: round(float(np.degrees(v)), 1) for n, v in zip(models.joint_names, arrays["after_joint_pos"]) if abs(v) > np.radians(3)}
        info[source] = {"segment": seg, "limbs_deg": limbs, "after_joints_deg": moved,
                        "foot_tilt_deg": {s: np.degrees(Rotation.from_quat(TCAL[source][s]).as_rotvec()).round(1).tolist() for s in ("left", "right")},
                        "hinge_deg": {j: [float(np.degrees(np.arccos(min(1, abs(arrays[f"axis_{k}/{j}"] @ axes[j]))))) for k in ("human", "fixed")] for j in HINGES}}
        np.savez(OUT / f"{source}.npz", **arrays)

    # Frame 0 of a LAFAN1 take, a real T-pose: the human and each method.
    source, seg = FRAME0
    d = np.load(ROOT / "inputs" / source / f"{seg}.npz")
    arrays = {"human_pos": d["pos"][0]}
    frame0 = {}
    for m in METHODS:
        f = ROOT / "outputs" / m / source / f"{seg}.npz"
        if not f.exists():
            continue
        o = np.load(f)
        names = [str(n) for n in o["joint_names"]]
        ends, radii, _ = pose_capsules(models.floating, names, o["base_pos"][0], o["base_quat"][0], o["joint_pos"][0])
        arrays[f"{m}/ends"], arrays["radii"] = ends, radii
        arrays[f"{m}/base_pos"] = o["base_pos"][0]
        arrays[f"{m}/scale"] = float(o["world_scale"]) if "world_scale" in o.files else float(d["room_scale"])
        frame0[m] = {n: round(float(np.degrees(v)), 1) for n, v in zip(names, o["joint_pos"][0]) if abs(v) > np.radians(5) and "finger" not in n}
    np.savez(OUT / "frame0.npz", **arrays)
    info["frame0"] = {"source": source, "segment": seg, "joints_over_5_deg": frame0}
    (OUT / "info.json").write_text(json.dumps(info, indent=1))
    print(json.dumps(info, indent=1))


if __name__ == "__main__":
    main()
