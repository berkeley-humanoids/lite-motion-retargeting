"""Score the robot motions of every retargeting method on the robot side.

Run with the scoring venv:
    envs/score/bin/python tools/score.py <method> [<source> ...] [--workers N]

For each segment of ``outputs/<method>/<source>/`` this writes ``scores/<method>/<source>/<segment>.npz``
with per-frame samples, at 30 Hz for every method:

* ``slide``: cm/s, the horizontal speed of the lowest sole point, taken as a point of the foot,
  while that point is within 1 cm of the floor in two frames in a row (the robot's own contact).
  ``slide_level`` is the same with contact within 1 cm of the segment's sole level (``sole_level``, cm:
  the 5th percentile of the lowest sole point), so a constant height offset does not change it.
* ``floor``: cm, per frame, how deep the lowest point of any collision geom is below the floor.
* ``self``: cm, per frame, the deepest overlap of two collision geoms that may not touch.
* ``speed``: rad/s, per frame pair, the fastest joint (fingers left out).
* ``limb``: degrees, per frame and limb, the angle between a robot limb and its human limb.
* ``hold_signed``: cm, per hold frame and hand, the signed distance from the robot hand geoms to the held object
  (negative inside the object). ``hold_gap`` is the same value clipped at 0.
* ``object``: cm, per frame, the deepest penetration of any collision geom into any object.
And ``seconds_per_min``: the solve time per minute of motion.
"""

import json
import os
import sys
from functools import cache
from multiprocessing import Pool
from pathlib import Path

import mujoco
import numpy as np
import trimesh
from pysdf import SDF
from scipy.ndimage import binary_closing, uniform_filter1d
from scipy.spatial.transform import Rotation, Slerp

from lite_motion_retargeting.retargeting.ik.human import load_floating_model
from lite_motion_retargeting.sources.human import HUMAN_BODIES

ROOT = Path(os.environ.get("RETARGET_CMP", "."))
RATE = 30
MESHES = json.loads((ROOT / "meshes.json").read_text())
CONTACT = 0.01

#: Robot link -> human body, for the limb angles: (robot from, robot to, human from, human to).
LIMBS = (
    ("left_hip_roll", "left_knee_pitch", "left_hip", "left_knee"),
    ("left_knee_pitch", "left_foot", "left_knee", "left_foot"),
    ("right_hip_roll", "right_knee_pitch", "right_hip", "right_knee"),
    ("right_knee_pitch", "right_foot", "right_knee", "right_foot"),
    ("left_shoulder_pitch", "left_elbow_pitch", "left_shoulder", "left_elbow"),
    ("left_elbow_pitch", "left_hand", "left_elbow", "left_hand"),
    ("right_shoulder_pitch", "right_elbow_pitch", "right_shoulder", "right_elbow"),
    ("right_elbow_pitch", "right_hand", "right_elbow", "right_hand"),
    ("pelvis", "neck_yaw", "pelvis", "neck"),
)

#: The hold rule, calibrated on RoboMoCap labels (F1 0.88): a hand point within HOLD_START of the
#: object while it moves faster than HOLD_MOVING starts a hold, which lasts while the hand stays
#: within HOLD_KEEP. Gaps up to HOLD_GAP close.
HOLD_START, HOLD_KEEP, HOLD_MOVING, HOLD_GAP = 0.10, 0.16, 0.02, 0.5
HAND_OFFSETS = {"left_hand": np.array([0.0, 0.08, 0.0]), "right_hand": np.array([0.0, -0.08, 0.0])}


# ── Robot ─────────────────────────────────────────────────────────────────────

class Robot:
    def __init__(self):
        self.model = load_floating_model()
        self.data = mujoco.MjData(self.model)
        m = self.model
        self.geoms = [g for g in range(m.ngeom) if m.geom_contype[g] or m.geom_conaffinity[g]]
        self.radius = m.geom_size[self.geoms, 0].copy()
        capsule = m.geom_type[self.geoms] == mujoco.mjtGeom.mjGEOM_CAPSULE
        self.half = np.where(capsule, m.geom_size[self.geoms, 1], 0.0)
        self.body = m.geom_bodyid[self.geoms]
        self.hand = {name: [i for i, g in enumerate(self.geoms) if m.geom_bodyid[g] == m.body(name).id] for name in HAND_OFFSETS}
        self.feet = {name: [i for i, g in enumerate(self.geoms) if m.geom_bodyid[g] == m.body(name).id] for name in ("left_foot", "right_foot")}
        names = [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, j) for j in range(m.njnt)]
        self.joint_names = [n for n in names if n and m.jnt_type[m.joint(n).id] == mujoco.mjtJoint.mjJNT_HINGE]
        self.addr = np.array([m.jnt_qposadr[m.joint(n).id] for n in self.joint_names])
        self.limb_bodies = [(m.body(a).id, m.body(b).id) for a, b, _, _ in LIMBS]
        # Pairs that may touch: other bodies, not parent and child, and apart in the zero pose.
        q0 = np.zeros(m.nq)
        q0[2], q0[3] = 1.0, 1.0
        a, b = self.segments(q0)
        rest = self.pair_distance(a[None], b[None])[0]
        n = len(self.geoms)
        allowed = np.zeros((n, n), bool)
        for i in range(n):
            for j in range(i + 1, n):
                bi, bj = self.body[i], self.body[j]
                if bi == bj or m.body_parentid[bi] == bj or m.body_parentid[bj] == bi or rest[i, j] < 0.005:
                    continue
                allowed[i, j] = True
        self.pairs = np.argwhere(allowed)

    def segments(self, qpos):
        """Return the two axis ends of each collision geom, ``(G, 3)`` each, for one qpos."""
        self.data.qpos[:] = qpos
        mujoco.mj_kinematics(self.model, self.data)
        pos = self.data.geom_xpos[self.geoms]
        axis = self.data.geom_xmat[self.geoms].reshape(-1, 3, 3)[:, :, 2]
        return pos - axis * self.half[:, None], pos + axis * self.half[:, None]

    def pair_distance(self, a, b):
        """Return the surface distance of every geom pair, ``(T, G, G)``, from axis ends ``(T, G, 3)``."""
        d = _segment_distance(a[:, :, None], b[:, :, None], a[:, None], b[:, None])
        return d - self.radius[:, None] - self.radius[None]


def _segment_distance(p1, q1, p2, q2):
    """Return the distance between segments p1-q1 and p2-q2, broadcast over leading axes."""
    d1, d2, r = q1 - p1, q2 - p2, p1 - p2
    a, e, f = (d1 * d1).sum(-1), (d2 * d2).sum(-1), (d2 * r).sum(-1)
    c, b = (d1 * r).sum(-1), (d1 * d2).sum(-1)
    denom = a * e - b * b
    s = np.where(denom > 1e-12, np.clip((b * f - c * e) / np.where(denom > 1e-12, denom, 1), 0, 1), 0.0)
    t = np.where(e > 1e-12, (b * s + f) / np.where(e > 1e-12, e, 1), 0.0)
    s = np.where(t < 0, np.where(a > 1e-12, np.clip(-c / np.where(a > 1e-12, a, 1), 0, 1), 0), np.where(t > 1, np.where(a > 1e-12, np.clip((b - c) / np.where(a > 1e-12, a, 1), 0, 1), 0), s))
    t = np.clip(t, 0, 1)
    return np.linalg.norm(p1 + d1 * s[..., None] - p2 - d2 * t[..., None], axis=-1)


# ── Objects ───────────────────────────────────────────────────────────────────

@cache
def sdf(source: str, kind: str):
    """Return the signed distance function of a mesh in its own frame and units (positive inside).

    pysdf signs by ray casting. On the object scans its sign agreed with the generalized winding
    number on every test point, also for the scans that are not watertight.
    """
    mesh = trimesh.load(MESHES[source][kind], force="mesh")
    return SDF(np.asarray(mesh.vertices, np.float32), np.asarray(mesh.faces, np.uint32))


def object_distance(source, kind, pos, quat, scale, points):
    """Return the signed distance ``(T, K)`` of world points ``(T, K, 3)`` to an object (negative inside), per frame."""
    rot = Rotation.from_quat(quat[:, [1, 2, 3, 0]])
    local = np.einsum("tji,tkj->tki", rot.as_matrix(), points - pos[:, None]) / scale[:, None, None]
    value = -sdf(source, kind)(local.reshape(-1, 3).astype(np.float32))
    return value.reshape(points.shape[:2]) * scale[:, None]


# ── Per segment ───────────────────────────────────────────────────────────────

def resample(fps, frames, rate=RATE):
    """Return the source frame positions of the output frames at ``rate``."""
    duration = (frames - 1) / fps
    return np.arange(0, duration + 1e-9, 1 / rate) * fps


def lerp(values, x):
    i = np.clip(np.floor(x).astype(int), 0, len(values) - 2)
    w = (x - i).reshape(-1, *([1] * (values.ndim - 1)))
    return (1 - w) * values[i] + w * values[i + 1]


def slerp(quat, x):
    times = np.arange(len(quat))
    out = Slerp(times, Rotation.from_quat(quat[:, [1, 2, 3, 0]]))(np.clip(x, 0, len(quat) - 1)).as_quat()
    return out[:, [3, 0, 1, 2]]


def holds(inp, x):
    """Return the hold mask ``(N, T, 2)`` of each object and hand on output frames ``x`` (source frame units)."""
    n = len(inp["obj_names"])
    frames = np.clip(np.round(x).astype(int), 0, inp["obj_pos"].shape[1] - 1)
    if str(inp["source"]) != "omomo":
        held = inp["obj_held_by"][:, frames]
        return np.stack([(held & 1) > 0, (held & 2) > 0], axis=-1)
    pos, quat = inp["pos"][frames], inp["quat"][frames]
    hands = np.stack([pos[:, HUMAN_BODIES.index(h)] + Rotation.from_quat(quat[:, HUMAN_BODIES.index(h)][:, [1, 2, 3, 0]]).apply(o)
                      for h, o in HAND_OFFSETS.items()], axis=1)
    out = np.zeros((n, len(frames), 2), bool)
    for k in range(n):
        kind = str(inp["obj_types"][k])
        if kind not in MESHES[str(inp["source"])]:
            continue
        ok = inp["obj_valid"][k, frames] & (inp["obj_state"][k, frames] != 3)
        scale = inp["obj_scale"][k, frames] if "obj_scale" in inp else np.ones(len(frames))
        ok &= scale > 1e-3
        p = np.nan_to_num(inp["obj_pos"][k, frames])
        q = np.nan_to_num(inp["obj_quat"][k, frames]) + np.array([1e-9, 0, 0, 0])
        dist = np.abs(object_distance(str(inp["source"]), kind, p, q / np.linalg.norm(q, axis=1, keepdims=True), np.maximum(scale, 1e-3), hands))
        speed = np.r_[0.0, np.linalg.norm(np.diff(p, axis=0), axis=1) * RATE]
        speed = uniform_filter1d(speed, 7)
        start = (dist < HOLD_START) & (speed[:, None] > HOLD_MOVING)
        keep = dist < HOLD_KEEP
        for h in range(2):
            on = False
            for t in range(len(frames)):
                on = bool(start[t, h] or (on and keep[t, h]))
                out[k, t, h] = on
            out[k, :, h] = binary_closing(out[k, :, h], np.ones(round(HOLD_GAP * RATE))) & ok
    return out


ROBOT: Robot | None = None


def score(job):
    global ROBOT
    method, source, path = job
    if ROBOT is None:
        ROBOT = Robot()
    robot = ROBOT
    try:
        out = np.load(path)
        inp = dict(np.load(ROOT / "inputs" / source / path.name))
        fps = float(out["fps"])
        x = resample(fps, len(out["base_pos"]))
        base_pos, base_quat = lerp(out["base_pos"].astype(np.float64), x), slerp(out["base_quat"].astype(np.float64), x)
        names = [str(n) for n in out["joint_names"]]
        joints = lerp(out["joint_pos"].astype(np.float64), x)
        column = {n: i for i, n in enumerate(names)}
        frames = len(x)

        qpos = np.zeros((frames, robot.model.nq))
        qpos[:, :3], qpos[:, 3:7] = base_pos, base_quat
        for n, a in zip(robot.joint_names, robot.addr):
            if n in column:
                qpos[:, a] = joints[:, column[n]]
        ends_a = np.empty((frames, len(robot.geoms), 3))
        ends_b = np.empty_like(ends_a)
        limb = np.empty((frames, len(LIMBS), 3))
        foot_frames = {}
        for t in range(frames):
            ends_a[t], ends_b[t] = robot.segments(qpos[t])
            xpos = robot.data.xpos
            limb[t] = np.array([xpos[b] - xpos[a] for a, b in robot.limb_bodies])
            for f in robot.feet:
                body = robot.model.body(f).id
                foot_frames.setdefault(f, []).append((xpos[body].copy(), robot.data.xmat[body].reshape(3, 3).copy()))

        # Floor: lowest point of every geom.
        low = np.minimum(ends_a[..., 2], ends_b[..., 2]) - robot.radius
        floor = np.maximum(-low.min(axis=1), 0.0) * 100.0

        # Slide: the lowest sole point of each foot, as a point of the foot. ``slide`` takes contact
        # within 1 cm of the floor. ``slide_level`` takes contact within 1 cm of the segment's own sole
        # level (5th percentile of the lowest sole point), so a constant height offset does not change it.
        lows, speeds = [], []
        for f, geoms in robot.feet.items():
            pts = np.concatenate([ends_a[:, geoms], ends_b[:, geoms]], axis=1)
            rad = np.concatenate([robot.radius[geoms], robot.radius[geoms]])
            z = pts[..., 2] - rad
            k = np.argmin(z, axis=1)
            lowest = pts[np.arange(frames), k] - np.array([0, 0, 1.0]) * rad[k][:, None]
            fpos = np.array([p for p, _ in foot_frames[f]])
            frot = np.array([r for _, r in foot_frames[f]])
            local = np.einsum("tji,tj->ti", frot[:-1], lowest[:-1] - fpos[:-1])
            moved = fpos[1:] + np.einsum("tij,tj->ti", frot[1:], local)
            lows.append(lowest[:, 2])
            speeds.append(np.linalg.norm(moved[:, :2] - lowest[:-1, :2], axis=1) * RATE * 100.0)
        level = np.percentile(np.minimum(*lows), 5)
        slide = np.concatenate([s[(z[1:] < CONTACT) & (z[:-1] < CONTACT)] for z, s in zip(lows, speeds)])
        slide_level = np.concatenate([s[(z[1:] < level + CONTACT) & (z[:-1] < level + CONTACT)] for z, s in zip(lows, speeds)])

        # Self-collision.
        i, j = robot.pairs.T
        d = _segment_distance(ends_a[:, i], ends_b[:, i], ends_a[:, j], ends_b[:, j]) - robot.radius[i] - robot.radius[j]
        self_depth = np.maximum(-d.min(axis=1), 0.0) * 100.0

        # Joint speed, fingers out.
        driven = [k for k, n in enumerate(names) if "finger" not in n]
        speed = np.abs(np.diff(joints[:, driven], axis=0)).max(axis=1) * RATE

        # Limb directions against the human.
        human = lerp(inp["pos"].astype(np.float64), resample(float(inp["fps"]), len(inp["pos"]))[: frames])
        frames_h = min(frames, len(human))
        hv = np.stack([human[:frames_h, HUMAN_BODIES.index(b)] - human[:frames_h, HUMAN_BODIES.index(a)] for _, _, a, b in LIMBS], axis=1)
        rv = limb[:frames_h]
        cos = (hv * rv).sum(-1) / (np.linalg.norm(hv, axis=-1) * np.linalg.norm(rv, axis=-1) + 1e-9)
        limb_deg = np.degrees(np.arccos(np.clip(cos, -1, 1)))

        result = {"slide": slide, "slide_level": slide_level, "sole_level": level * 100.0, "floor": floor, "self": self_depth, "speed": speed, "limb": limb_deg,
                  "seconds_per_min": float(out["seconds"]) / ((len(out["base_pos"]) - 1) / fps / 60.0) if "seconds" in out.files else np.nan,
                  "minutes": (frames - 1) / RATE / 60.0}

        # Objects: gap of the holding hand, and penetration of every geom.
        if "obj_pos" in out.files and "obj_names" in inp:
            xs = x * float(inp["fps"]) / fps
            hold = holds(inp, xs)[:, :frames]
            ox = np.clip(np.round(x).astype(int), 0, out["obj_pos"].shape[1] - 1)
            gaps, depth = [], np.zeros(frames)
            hand_geoms = sorted(sum(robot.hand.values(), []))
            foot_geoms = sorted(sum(robot.feet.values(), []))
            rest_geoms = [g for g in range(len(robot.geoms)) if g not in hand_geoms + foot_geoms]
            by_group = np.zeros((frames, 3))
            by_type = {}
            axis_points = np.linspace(0, 1, 5)
            pts = ends_a[:, :, None] + (ends_b - ends_a)[:, :, None] * axis_points[None, None, :, None]  # (T, G, 5, 3)
            for k in range(len(inp["obj_names"])):
                kind = str(inp["obj_types"][k])
                if kind not in MESHES[source]:
                    continue
                p, q, s = out["obj_pos"][k, ox].astype(np.float64), out["obj_quat"][k, ox].astype(np.float64), out["obj_scale"][k, ox].astype(np.float64)
                ok = np.isfinite(p).all(axis=1) & np.isfinite(q).all(axis=1) & (s > 1e-3)
                if not ok.any():
                    continue
                qn = np.nan_to_num(q) + np.array([1e-9, 0, 0, 0])
                dist = object_distance(source, kind, np.nan_to_num(p), qn / np.linalg.norm(qn, axis=1, keepdims=True),
                                       np.maximum(np.nan_to_num(s), 1e-3), pts.reshape(frames, -1, 3)).reshape(frames, len(robot.geoms), 5)
                surface = dist.min(axis=2) - robot.radius[None]
                depth = np.maximum(depth, np.where(ok, np.maximum(-surface.min(axis=1), 0.0), 0.0))
                for g, geoms in enumerate((hand_geoms, foot_geoms, rest_geoms)):
                    by_group[:, g] = np.maximum(by_group[:, g], np.where(ok, np.maximum(-surface[:, geoms].min(axis=1), 0.0), 0.0))
                by_type[kind] = np.maximum(by_type.get(kind, np.zeros(frames)), np.where(ok, np.maximum(-surface.min(axis=1), 0.0), 0.0))
                for h, name in enumerate(HAND_OFFSETS):
                    mask = hold[k, :, h] & ok
                    if mask.any():
                        gaps.append(surface[mask][:, robot.hand[name]].min(axis=1) * 100.0)
            result["object"] = depth * 100.0
            result["object_groups"] = by_group * 100.0
            result["object_types"] = np.array(list(by_type))
            result["object_by_type"] = np.array(list(by_type.values())).reshape(len(by_type), frames) * 100.0
            result["hold_signed"] = np.concatenate(gaps) if gaps else np.zeros(0)
            result["hold_gap"] = np.maximum(result["hold_signed"], 0.0)
        target = ROOT / "scores" / method / source / path.name
        target.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(target, **result)
        return None
    except Exception as error:  # noqa: BLE001
        return f"{method} {source} {path.name}: {type(error).__name__}: {error}"


def main():
    args = sys.argv[1:]
    workers = 16
    if "--workers" in args:
        k = args.index("--workers")
        workers = int(args[k + 1])
        del args[k:k + 2]
    method, sources = args[0], args[1:] or ["omomo", "lafan1bvh", "robomocap", "seed"]
    jobs = [(method, s, p) for s in sources for p in sorted((ROOT / "outputs" / method / s).glob("*.npz"))]
    with Pool(workers) as pool:
        errors = [e for e in pool.imap_unordered(score, jobs, chunksize=1) if e]
    print(f"{method}: {len(jobs) - len(errors)} scored, {len(errors)} failed")
    for e in errors[:20]:
        print(e)


if __name__ == "__main__":
    main()
