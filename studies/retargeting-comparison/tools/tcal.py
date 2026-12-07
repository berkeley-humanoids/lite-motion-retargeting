"""T-pose calibration: turn each source's rest frames so that its T-pose matches the Lite zero pose.

Run from $RETARGET_CMP:
    envs/score/bin/python tools/tcal.py calibrate                 # foot tilt per source -> tcal.json
    envs/score/bin/python tools/tcal.py inputs <list> [--workers N]  # corrected inputs -> tcal_inputs/
    envs/score/bin/python tools/tcal.py ours <list> [--workers N] # our IK on corrected clips -> outputs/ours_tcal/
    envs/score/bin/python tools/tcal.py hinges <list>             # elbow and knee axes before and after

``<list>`` holds ``<source>/<segment>`` lines.

A rest-normalized rotation ``q`` is identity in the source T-pose. Our IK and GMR put a Lite link at
``q R_lite_zero``, so they need the two T-poses to agree. The correction ``D`` per body turns the source
rest frame onto the Lite one, and the corrected rotation is ``q D^-1``:

* upper arm, forearm, thigh, shin: ``D`` turns the rest segment onto the Lite segment, and the elbow or
  knee axis that the motion shows as close as it can onto the Lite joint axis. A Lite limb then points
  where the human limb points, in every frame, and bends about its own joint where the human bends.
* hand: the ``D`` of its forearm, so that the wrist keeps its rest angle.
* foot and toe: a turn about z that points the rest toe forward, then the median tilt of the foot while
  it stands flat (per source and side, from all inputs). A flat human foot then gives a flat Lite foot.
* pelvis, waist, chest, neck, head: no correction.
"""
import json
import os
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

ROOT = Path(os.environ.get("RETARGET_CMP", "."))
B = ["pelvis", "left_hip", "left_knee", "left_foot", "left_toe", "right_hip", "right_knee", "right_foot", "right_toe",
     "waist", "chest", "neck", "head", "left_shoulder", "left_elbow", "left_hand", "right_shoulder", "right_elbow", "right_hand"]
I = {b: k for k, b in enumerate(B)}
LIMBS = {f"{s}_{a}": (f"{s}_{a}", f"{s}_{b}") for s in ("left", "right")
         for a, b in (("shoulder", "elbow"), ("elbow", "hand"), ("hip", "knee"), ("knee", "foot"))}
TCAL = ROOT / "tcal.json"
MODELS = None
JOINTS = None


def unit(v):
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


def arc(a, b):
    """Return the shortest rotation that turns direction ``a`` onto ``b``."""
    a, b = unit(a), unit(b)
    axis = np.cross(a, b)
    s = np.linalg.norm(axis)
    if s < 1e-9:
        return Rotation.identity()
    return Rotation.from_rotvec(axis / s * np.arctan2(s, a @ b))


def lite_joints():
    from lite_motion_retargeting.retargeting import load_models
    from lite_motion_retargeting.retargeting.ik.human import calibrate
    models = load_models()
    rest = np.zeros((len(B), 3))
    rest[0, 2] = 1.0
    return calibrate(models.lite, rest).joints


def rot(q):
    return Rotation.from_quat(np.asarray(q)[..., [1, 2, 3, 0]])


def wxyz(r):
    x = r.as_quat()
    x = x[..., [3, 0, 1, 2]]
    return np.where(x[..., :1] < 0, -x, x).astype(np.float32)


def toe_yaw(rest, side):
    v = rest[I[f"{side}_toe"]] - rest[I[f"{side}_foot"]]
    return Rotation.from_euler("z", -np.arctan2(v[1], v[0]))


def standing(pos, rest, fps, side):
    step = max(1, round(fps / 30))
    k = I[f"{side}_foot"]
    p = pos[::step]
    speed = np.r_[np.inf, np.linalg.norm(np.diff(p[:, k], axis=0), axis=1) * fps / step]
    return step, (p[:, 0, 2] > 0.85 * rest[0, 2]) & (p[:, k, 2] < rest[k, 2] + 0.02) & (speed < 0.1)


def calibrate_feet():
    """Median tilt of each foot while it stands flat, after the toe yaw, per source and side."""
    out = {}
    for source in ("omomo", "lafan1bvh", "robomocap", "seed"):
        tilts = {"left": [], "right": []}
        for f in sorted((ROOT / "inputs" / source).glob("*.npz")):
            d = np.load(f)
            for side in tilts:
                step, flat = standing(d["pos"], d["rest"], float(d["fps"]), side)
                if not flat.any():
                    continue
                q = rot(d["quat"][::step][flat, I[f"{side}_foot"]]) * toe_yaw(d["rest"], side).inv()
                fwd = q.apply([1.0, 0, 0])
                heading = Rotation.from_euler("z", np.arctan2(fwd[:, 1], fwd[:, 0])[:, None])
                tilts[side].append((heading.inv() * q).as_quat())
        out[source] = {side: Rotation.from_quat(np.concatenate(v)).mean().as_quat().tolist() for side, v in tilts.items()}
        for side in ("left", "right"):
            r = Rotation.from_quat(out[source][side])
            print(source, side, "foot tilt rotvec deg", np.degrees(r.as_rotvec()).round(1))
        out[source]["hinges"] = fit_hinges(source)
        for k, v in out[source]["hinges"].items():
            print(source, k, "hinge", np.round(v, 3))
    TCAL.write_text(json.dumps(out, indent=1))


#: Limb body -> the hinge at one of its ends: (parent body, child body, Lite joint).
HINGE_OF = {f"{s}_{body}": (f"{s}_{a}", f"{s}_{b}", f"{s}_{j}") for s in ("left", "right") for body, a, b, j in (
    ("shoulder", "shoulder", "elbow", "elbow_pitch"), ("elbow", "shoulder", "elbow", "elbow_pitch"),
    ("hip", "hip", "knee", "knee_pitch"), ("knee", "hip", "knee", "knee_pitch"))}


def lite_axes():
    import mujoco
    from lite_description import get_mjcf_path
    model = mujoco.MjModel.from_xml_path(str(get_mjcf_path("lite_pro")))
    data = mujoco.MjData(model)
    mujoco.mj_kinematics(model, data)
    return {model.joint(j).name: data.xaxis[j].copy() for j in range(model.njnt)}


def fit_hinges(source):
    """The main axis of each elbow and knee in the source rest frame, signed like the Lite joint axis."""
    axes = lite_axes()
    rvs = {}
    for f in sorted((ROOT / "inputs" / source).glob("*.npz")):
        q = np.load(f)["quat"][::4]
        for a, b, j in set(HINGE_OF.values()):
            rvs.setdefault(j, []).append((rot(q[:, I[a]]).inv() * rot(q[:, I[b]])).as_rotvec())
    out = {}
    for j, v in rvs.items():
        rv = np.concatenate(v)
        ang = np.linalg.norm(rv, axis=1)
        keep = ang > np.radians(20)
        w = rv[keep] / ang[keep, None]
        main = np.linalg.eigh((w * ang[keep, None]).T @ w)[1][:, -1]
        out[j] = (main * np.sign(main @ axes[j])).tolist()
    return out


def align(bone_from, hinge_from, bone_to, hinge_to):
    """Return the rotation that turns ``bone_from`` onto ``bone_to`` and the hinge as close as it can."""
    def frame(b, h):
        b = unit(b)
        n = unit(h - b * (h @ b))
        return np.stack([b, n, np.cross(b, n)], axis=1)
    return Rotation.from_matrix(frame(bone_to, hinge_to) @ frame(bone_from, hinge_from).T)


LITE_AXES = None


def corrections(rest, source, joints):
    """Return the correction ``D`` of each body (19 Rotations as one stack)."""
    global LITE_AXES
    if LITE_AXES is None:
        LITE_AXES = lite_axes()
    feet = json.loads(TCAL.read_text())[source]
    d = [Rotation.identity()] * len(B)
    for body, (a, b) in LIMBS.items():
        hinge = HINGE_OF[body][2]
        d[I[body]] = align(rest[I[b]] - rest[I[a]], np.array(feet["hinges"][hinge]), joints[b] - joints[a], LITE_AXES[hinge])
    for side in ("left", "right"):
        d[I[f"{side}_hand"]] = d[I[f"{side}_elbow"]]
        foot = Rotation.from_quat(feet[side]) * toe_yaw(rest, side)
        d[I[f"{side}_foot"]] = d[I[f"{side}_toe"]] = foot
    return Rotation.concatenate(d)


def correct(quat, rest, source, joints):
    """Return ``quat`` (T, 19, 4) wxyz with the T-pose correction: ``q D^-1`` per body."""
    d = corrections(rest, source, joints)
    out = np.empty_like(quat)
    for k in range(len(B)):
        out[:, k] = wxyz(rot(quat[:, k]) * d[k].inv())
    return out


def segments(path):
    return [line.split("/") for line in Path(path).read_text().split()]


def write_input(job):
    """Write the corrected input, with ``tcal_D`` (19, 4) wxyz: the correction of each body."""
    global JOINTS
    if JOINTS is None:
        JOINTS = lite_joints()
    source, seg = job
    d = dict(np.load(ROOT / "inputs" / source / f"{seg}.npz"))
    d["quat"] = correct(d["quat"], d["rest"], source, JOINTS)
    d["tcal_D"] = wxyz(corrections(d["rest"], source, JOINTS))
    target = ROOT / "tcal_inputs" / source / f"{seg}.npz"
    target.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(target, **d)


def write_inputs(listing, workers):
    jobs = segments(listing)
    with Pool(workers) as pool:
        for _ in pool.imap_unordered(write_input, jobs, chunksize=4):
            pass
    print(f"{len(jobs)} inputs written")


def run_ours(job):
    global MODELS, JOINTS
    source, seg = job
    sys.path.insert(0, str(ROOT / "tools"))
    from score import holds
    from lite_motion_retargeting.layers import room_objects
    from lite_motion_retargeting.retargeting import load_models, retarget_loaded
    from lite_motion_retargeting.sources import SOURCES
    from lite_motion_retargeting.sources.object_repair import repair_objects
    from lite_motion_retargeting.store import FPS
    if MODELS is None:
        MODELS = load_models()
        JOINTS = lite_joints()
    try:
        path = ROOT / "inputs" / source / f"{seg}.npz"
        inp = dict(np.load(path))
        clip = SOURCES[source].load(Path(str(inp["source_path"])))
        clip = clip._replace(quat=correct(clip.quat, clip.rest, source, JOINTS))
        holding, objects = None, None
        if "obj_names" in inp:
            objects = repair_objects(SOURCES[source].load_objects(Path(str(inp["source_path"]))), clip)
            if source != "omomo":
                holding = np.stack([(inp["obj_held_by"] & bit).any(axis=0) for bit in (1, 2)], axis=1)
            else:
                holding = holds(inp, np.arange(len(inp["pos"]), dtype=float)).any(axis=0)
        start = time.perf_counter()
        result = retarget_loaded(MODELS, clip, holding)
        seconds = time.perf_counter() - start
        frames = len(result.joint_pos)
        arrays = {
            "fps": FPS, "base_pos": result.goal_pos[:, 0], "base_quat": result.goal_quat[:, 0],
            "joint_names": np.array(MODELS.joint_names), "joint_pos": result.joint_pos,
            "seconds": seconds, "device": "cpu", "world_scale": result.scale,
            "world_offset": np.array([0.0, 0.0, result.lift]),
        }
        if objects is not None:
            room = room_objects(objects, result.scale, result.lift, clip.fps, frames)
            scale = np.ones(room.pos.shape[:2]) if objects.scale is None else room.scale / result.scale
            arrays |= {"obj_pos": room.pos, "obj_quat": room.quat, "obj_scale": result.scale * scale}
        target = ROOT / "outputs" / "ours_tcal" / source / f"{seg}.npz"
        target.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(target, **arrays)
        return None
    except Exception as error:  # noqa: BLE001
        return f"{source} {seg}: {type(error).__name__}: {error}"


def hinges(listing):
    """Main axis of the elbow and knee motion, before and after the correction, against Lite."""
    import mujoco
    from lite_description import get_mjcf_path
    model = mujoco.MjModel.from_xml_path(str(get_mjcf_path("lite_pro")))
    data = mujoco.MjData(model)
    mujoco.mj_kinematics(model, data)
    joints = lite_joints()
    pairs = [("left_shoulder", "left_elbow", "left_elbow_pitch"), ("right_shoulder", "right_elbow", "right_elbow_pitch"),
             ("left_hip", "left_knee", "left_knee_pitch"), ("right_hip", "right_knee", "right_knee_pitch")]
    by_source = {}
    for source, seg in segments(listing):
        d = np.load(ROOT / "inputs" / source / f"{seg}.npz")
        q, fix = d["quat"], corrections(d["rest"], source, joints)
        acc = by_source.setdefault(source, {p[0]: ([], []) for p in pairs})
        for a, b, _ in pairs:
            # The joint turns about h in the source rest frame of the parent, and about D_parent h
            # once the parent's correction applies.
            rv = (rot(q[:, I[a]]).inv() * rot(q[:, I[b]])).as_rotvec()
            acc[a][0].append(rv)
            acc[a][1].append(fix[I[a]].apply(rv))
    for source, acc in by_source.items():
        for a, b, j in pairs:
            axis = data.xaxis[model.joint(j).id]
            res = []
            for k in range(2):
                rv = np.concatenate(acc[a][k])
                ang = np.linalg.norm(rv, axis=1)
                keep = ang > np.radians(20)
                w = rv[keep] / ang[keep, None]
                vals, vecs = np.linalg.eigh((w * ang[keep, None]).T @ w)
                main = vecs[:, -1]
                res.append(np.degrees(np.arccos(min(1.0, abs(main @ axis)))))
            print(f"{source:10s} {a:15s} hinge vs {j}: before {res[0]:5.1f} deg, after {res[1]:5.1f} deg")


def main():
    mode, args = sys.argv[1], sys.argv[2:]
    if mode == "calibrate":
        calibrate_feet()
    elif mode == "inputs":
        write_inputs(args[0], int(args[args.index("--workers") + 1]) if "--workers" in args else 32)
    elif mode == "hinges":
        hinges(args[0])
    elif mode == "ours":
        workers = int(args[args.index("--workers") + 1]) if "--workers" in args else 32
        jobs = segments(args[0])
        with Pool(workers) as pool:
            errors = [e for e in pool.imap_unordered(run_ours, jobs, chunksize=1) if e]
        print(f"ours_tcal: {len(jobs) - len(errors)} done, {len(errors)} failed")
        for e in errors[:20]:
            print(e)


if __name__ == "__main__":
    main()
