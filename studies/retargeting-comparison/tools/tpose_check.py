"""Compare the T-pose of each source with the Lite Pro zero pose, body by body.

Run with the LMR venv: python tools/tpose_check.py > tpose_check.json

Our IK and GMR take a rest-normalized human rotation (identity = the source T-pose) onto the
Lite zero pose. This holds only if the two T-poses agree. The checks:

* ``limbs``: the direction of each segment in the source T-pose (``rest``) against the same
  segment of Lite in its zero pose. Our IK turns the Lite segment with the human rotation, so the
  angle between them stays in every frame.
* ``hinges``: the axis of the elbow, knee, ankle and wrist, from the motion. The relative rotation
  of child to parent, both rest-normalized, is the joint motion in T-pose world axes. For Lite, the
  same rotation turns about the joint axis in the zero pose.
* ``standing``: the tilt of the rest-normalized foot while the foot stands flat. With a flat
  rest foot it is 0.
* ``palm``: the palm normal in the T-pose, for the sources with fingers, and for Lite.
"""
import json
import os
import sys
from pathlib import Path

import mujoco
import numpy as np
from lite_description import get_mjcf_path
from scipy.spatial.transform import Rotation

ROOT = Path(os.environ.get("RETARGET_CMP", "."))
CACHE = Path(os.environ.get("LMR_CACHE", ".cache"))
B = ["pelvis", "left_hip", "left_knee", "left_foot", "left_toe", "right_hip", "right_knee", "right_foot", "right_toe",
     "waist", "chest", "neck", "head", "left_shoulder", "left_elbow", "left_hand", "right_shoulder", "right_elbow", "right_hand"]
ANCHORS = {
    "pelvis": "pelvis", "left_hip": "left_hip_pitch", "left_knee": "left_knee_pitch", "left_foot": "left_foot",
    "right_hip": "right_hip_pitch", "right_knee": "right_knee_pitch", "right_foot": "right_foot",
    "waist": "waist_yaw", "chest": "chest", "neck": "neck_yaw", "head": "head",
    "left_shoulder": "left_shoulder_pitch", "left_elbow": "left_elbow_pitch", "left_hand": "left_hand",
    "right_shoulder": "right_shoulder_pitch", "right_elbow": "right_elbow_pitch", "right_hand": "right_hand",
}
SEGMENTS = [
    ("left_hip", "left_knee"), ("left_knee", "left_foot"), ("left_foot", "left_toe"),
    ("right_hip", "right_knee"), ("right_knee", "right_foot"), ("right_foot", "right_toe"),
    ("left_shoulder", "left_elbow"), ("left_elbow", "left_hand"),
    ("right_shoulder", "right_elbow"), ("right_elbow", "right_hand"),
    ("pelvis", "waist"), ("waist", "chest"), ("chest", "neck"), ("neck", "head"), ("pelvis", "neck"),
    ("pelvis", "left_hip"), ("chest", "left_shoulder"),
]
#: (parent body, child body, Lite joints between the two links, in chain order).
HINGES = [
    ("left_shoulder", "left_elbow", ["left_elbow_pitch"]),
    ("right_shoulder", "right_elbow", ["right_elbow_pitch"]),
    ("left_hip", "left_knee", ["left_knee_pitch"]),
    ("right_hip", "right_knee", ["right_knee_pitch"]),
    ("left_knee", "left_foot", ["left_ankle_yaw", "left_ankle_pitch", "left_ankle_roll"]),
    ("right_knee", "right_foot", ["right_ankle_yaw", "right_ankle_pitch", "right_ankle_roll"]),
    ("left_elbow", "left_hand", ["left_wrist_yaw", "left_wrist_roll", "left_wrist_pitch"]),
    ("right_elbow", "right_hand", ["right_wrist_yaw", "right_wrist_roll", "right_wrist_pitch"]),
]
#: SMPL-X joint indexes of the wrist and the first joints of index and pinky, per side.
SMPLX_HAND = {"left": (20, 25, 31), "right": (21, 40, 46)}
SMPLX_TO_WORLD = np.array([[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])


def unit(v):
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


def angles(v):
    """Return elevation (deg above horizontal) and azimuth (deg from +x toward +y) of a direction."""
    v = unit(v)
    return float(np.degrees(np.arcsin(np.clip(v[2], -1, 1)))), float(np.degrees(np.arctan2(v[1], v[0])))


def lite_zero():
    model = mujoco.MjModel.from_xml_path(str(get_mjcf_path("lite_pro")))
    data = mujoco.MjData(model)
    mujoco.mj_kinematics(model, data)
    pos = {b: data.xpos[model.body(l).id].copy() for b, l in ANCHORS.items()}
    sole = []
    for side in ("left", "right"):
        body = model.body(f"{side}_foot").id
        ends = []
        for g in range(model.ngeom):
            if model.geom_bodyid[g] == body and model.geom_type[g] == mujoco.mjtGeom.mjGEOM_CAPSULE:
                axis = data.geom_xmat[g].reshape(3, 3)[:, 2] * model.geom_size[g][1]
                ends += [(data.geom_xpos[g] - axis, model.geom_size[g][0]), (data.geom_xpos[g] + axis, model.geom_size[g][0])]
        pts = np.array([p for p, _ in ends])
        radius = ends[0][1]
        heel, toe = pts[:, 0].min() - radius, pts[:, 0].max() + radius
        bottom = (pts[:, 2] - np.array([r for _, r in ends])).min()
        sole.append(bottom)
        # The ball of the foot: where a human toe joint sits, at 75 % of the sole from the heel, 2 cm up.
        pos[f"{side}_toe"] = np.array([heel + 0.75 * (toe - heel), pts[:, 1].mean(), bottom + 0.02])
    axes = {mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, j): data.xaxis[j].copy() for j in range(model.njnt)}
    # Palm normal: the way the fingertips move when the middle finger flexes.
    palm = {}
    for side in ("left", "right"):
        tip = model.body(f"{side}_finger3_j4").id
        before = data.xpos[tip].copy()
        flexed = mujoco.MjData(model)
        for j in (2, 3, 4):
            flexed.qpos[model.jnt_qposadr[model.joint(f"{side}_finger3_j{j}").id]] = 0.5
        mujoco.mj_kinematics(model, flexed)
        move = flexed.xpos[tip] - before
        hand = data.xpos[model.body(f"{side}_hand").id]
        along = unit(before - hand)
        palm[side] = unit(move - along * (move @ along))
        thumb = data.xpos[model.body(f"{side}_finger1_j1").id] - hand if f"{side}_finger1_j1" in [model.body(i).name for i in range(model.nbody)] else None
        palm[f"{side}_thumb_side"] = None if thumb is None else unit(thumb - along * (thumb @ along))
    lift = -min(sole)
    for b in pos:
        pos[b] = pos[b] + np.array([0, 0, lift])
    return pos, axes, palm


def relative_axis(qp, qc, min_deg):
    """Fit the main rotation axes of the child against the parent, in T-pose world axes."""
    rel = Rotation.from_quat(qp[:, [1, 2, 3, 0]]).inv() * Rotation.from_quat(qc[:, [1, 2, 3, 0]])
    rv = rel.as_rotvec()
    ang = np.linalg.norm(rv, axis=1)
    keep = ang > np.radians(min_deg)
    if keep.sum() < 20:
        return None
    w = rv[keep] / ang[keep, None]
    m = (w * ang[keep, None]).T @ w / ang[keep].sum()
    vals, vecs = np.linalg.eigh(m)
    order = np.argsort(vals)[::-1]
    return {"axes": vecs[:, order].T, "share": vals[order] / vals.sum(), "frames": int(keep.sum()),
            "median_deg": float(np.degrees(np.median(ang[keep])))}


def smplx_palms():
    out = {}
    for gender in ("MALE", "FEMALE", "NEUTRAL"):
        path = CACHE / "smplx" / f"SMPLX_{gender}.npz"
        if not path.exists():
            continue
        with np.load(path) as m:
            joints = m["J_regressor"] @ m["v_template"]
        joints = joints @ SMPLX_TO_WORLD.T
        res = {}
        for side, (w, i, p) in SMPLX_HAND.items():
            back = np.cross(joints[i] - joints[w], joints[p] - joints[w])
            res[side] = unit(-back if side == "left" else back)
            res[f"{side}_arm_elevation_deg"] = angles(joints[18 if side == "left" else 19] - joints[16 if side == "left" else 17])[0]
            res[f"{side}_forearm_elevation_deg"] = angles(joints[w] - joints[18 if side == "left" else 19])[0]
        out[gender] = res
    return out


def seed_palms():
    sys.path.insert(0, os.environ.get("LMR_SRC", "src"))
    from lite_motion_retargeting.sources.bvh import _seed_rest, read_bvh, SEED_RIG
    rest = _seed_rest()
    rig = read_bvh(SEED_RIG)
    pos = np.zeros((len(rig.names), 3))
    for j, p in enumerate(rig.parents):
        if p >= 0:
            pos[j] = pos[p] + rest[rig.names[p]] @ rig.offsets[j]
    idx = {n: k for k, n in enumerate(rig.names)}
    res = {}
    for side, s in (("left", "Left"), ("right", "Right")):
        w, i, p = pos[idx[f"{s}Hand"]], pos[idx[f"{s}HandIndex1"]], pos[idx[f"{s}HandPinky1"]]
        back = np.cross(i - w, p - w)
        res[side] = unit(-back if side == "left" else back)
        res[f"{side}_thumb_side"] = unit(pos[idx[f"{s}HandThumb1"]] - w)
    return res


def main():
    lite, axes, lite_palm = lite_zero()
    out = {"lite": {"palm": {k: None if v is None else v.round(3).tolist() for k, v in lite_palm.items()},
                    "axes": {j: axes[j].round(3).tolist() for _, _, js in HINGES for j in js}},
           "sources": {}}
    for source in ("omomo", "lafan1bvh", "robomocap", "seed"):
        files = sorted((ROOT / "inputs" / source).glob("*.npz"))
        limb = {f"{a}->{b}": [] for a, b in SEGMENTS}
        rel = {f"{a}->{b}": ([], []) for a, b, _ in HINGES}
        tilt = {"left_foot": [], "right_foot": [], "pelvis": [], "chest": [], "head": []}
        for f in files:
            d = np.load(f)
            rest, pos, quat, fps = d["rest"], d["pos"], d["quat"], float(d["fps"])
            for a, b in SEGMENTS:
                limb[f"{a}->{b}"].append(rest[B.index(b)] - rest[B.index(a)])
            for a, b, _ in HINGES:
                rel[f"{a}->{b}"][0].append(quat[:, B.index(a)])
                rel[f"{a}->{b}"][1].append(quat[:, B.index(b)])
            # Standing: pelvis near its rest height, and per foot: near its rest height and slow.
            step = max(1, round(fps / 30))
            p, q = pos[::step], quat[::step]
            upright = p[:, 0, 2] > 0.85 * rest[0, 2]
            for side in ("left", "right"):
                k = B.index(f"{side}_foot")
                speed = np.r_[np.inf, np.linalg.norm(np.diff(p[:, k], axis=0), axis=1) * fps / step]
                flat = upright & (p[:, k, 2] < rest[k, 2] + 0.02) & (speed < 0.1)
                tilt[f"{side}_foot"].append(q[flat, k])
            for body in ("pelvis", "chest", "head"):
                tilt[body].append(q[upright, B.index(body)])
        src = {"segments": len(files), "limbs": {}, "hinges": {}, "standing": {}}
        for (a, b), (key, vs) in zip(SEGMENTS, limb.items()):
            v = unit(np.array(vs))
            mean = unit(v.mean(axis=0))
            lv = lite[b] - lite[a]
            src["limbs"][key] = {
                "human_elev_az": angles(mean), "lite_elev_az": angles(lv),
                "angle_deg": float(np.degrees(np.arccos(np.clip(mean @ unit(lv), -1, 1)))),
                "angle_deg_p5_p95": np.percentile(np.degrees(np.arccos(np.clip(v @ unit(lv), -1, 1))), [5, 95]).round(1).tolist(),
            }
        for a, b, joints in HINGES:
            key = f"{a}->{b}"
            fit = relative_axis(np.concatenate(rel[key][0]), np.concatenate(rel[key][1]), 15 if "hand" in b else 20)
            if fit is None:
                continue
            entry = {"frames": fit["frames"], "median_deg": fit["median_deg"], "share": fit["share"].round(3).tolist(), "axes": []}
            for ax in fit["axes"][:2]:
                best = max(joints, key=lambda j: abs(ax @ axes[j]))
                cos = ax @ axes[best]
                entry["axes"].append({"axis": (np.sign(cos) * ax).round(3).tolist(), "closest_lite_joint": best,
                                      "angle_deg": float(np.degrees(np.arccos(min(1.0, abs(cos)))))})
            src["hinges"][key] = entry
        for body, qs in tilt.items():
            q = np.concatenate(qs)
            if len(q) < 10:
                continue
            r = Rotation.from_quat(q[:, [1, 2, 3, 0]])
            fwd, left = r.apply([1.0, 0, 0]), r.apply([0, 1.0, 0])
            pitch_up = np.degrees(np.arcsin(np.clip(fwd[:, 2], -1, 1)))
            roll = np.degrees(np.arcsin(np.clip(-left[:, 2], -1, 1)))  # + : left side up... sign below
            src["standing"][body] = {"frames": len(q), "toes_up_deg_p25_50_75": np.percentile(pitch_up, [25, 50, 75]).round(1).tolist(),
                                     "left_side_down_deg_p25_50_75": np.percentile(roll, [25, 50, 75]).round(1).tolist()}
        out["sources"][source] = src
    out["palms"] = {"smplx": {g: {k: (v.round(3).tolist() if isinstance(v, np.ndarray) else round(v, 1)) for k, v in r.items()} for g, r in smplx_palms().items()},
                    "seed": {k: v.round(3).tolist() for k, v in seed_palms().items()}}
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
