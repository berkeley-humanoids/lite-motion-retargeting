"""Compute the per-frame arrays that the comparison recordings draw, for a few showcase segments.

Run with the scoring venv:
    envs/score/bin/python tools/viz_prep.py
Writes viz/data/<source>__<segment>.npz: for each method the capsule ends, the per-capsule flags
(floor, self, object, hold contact), the per-frame measures and the object poses; and the human
source at 30 Hz. viz/data/meshes/<source>__<type>.npz holds the object meshes.
"""
import json
import sys
from pathlib import Path

import numpy as np
import trimesh
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).parent))
import score as S
from summarize import subsets

ROOT = S.ROOT
OUT = ROOT / "viz" / "data"
METHODS = {"omomo": ("ours", "gmr", "hoi_retarget", "umr", "mesh")}
DEFAULT_METHODS = ("ours", "gmr", "mesh")
#: The comparison set uses the T-pose calibrated runs of the methods that copy rotations (tools/tcal.py).
RUNS = {"ours": "ours_tcal", "gmr": "gmr_tcal", "hoi_retarget": "hoi_retarget_tcal"}
WINDOW = 30.0  # seconds kept around the chosen moment of a long segment


def load_scores(method, source, segment):
    return np.load(ROOT / "scores" / RUNS.get(method, method) / source / f"{segment}.npz")


def pick() -> list[tuple[str, str, str]]:
    """Return (source, segment, reason) for the showcase segments, chosen from the scores."""
    def stat(method, source, names, f):
        return {n: f(load_scores(method, source, n)) for n in names}

    chosen = []
    names = sorted(p.stem for p in (ROOT / "scores" / "mesh" / "omomo").glob("*.npz"))
    inside = stat("ours", "omomo", names, lambda d: float((d["hold_signed"] < -1).sum()))
    by_type = {}
    for n in sorted(names, key=lambda n: -inside[n]):
        kind = str(load_scores("ours", "omomo", n)["object_types"][0])
        if kind not in by_type and len(by_type) < 3:
            by_type[kind] = n
    chosen += [("omomo", n, f"hands inside the {k} with ours") for k, n in by_type.items()]
    gmr_floor = stat("gmr", "omomo", names, lambda d: float(np.median(d["floor"])))
    chosen.append(("omomo", max(gmr_floor, key=gmr_floor.get), "GMR soles under the floor"))

    names = sorted(p.stem for p in (ROOT / "scores" / RUNS["ours"] / "lafan1bvh").glob("*.npz"))
    chosen.append(("lafan1bvh", "walk1_subject1", "swing feet with ours (low before the T-pose calibration)"))
    floor = stat("ours", "lafan1bvh", names, lambda d: float((d["floor"] > 1).mean()))
    chosen.append(("lafan1bvh", max(floor, key=floor.get), "ours under the floor"))
    spike = stat("gmr", "lafan1bvh", names, lambda d: float(d["speed"].max()))
    chosen.append(("lafan1bvh", max(spike, key=spike.get), "GMR joint speed spike"))

    carries = sorted(subsets("robomocap")["carries"])
    self_share = stat("ours", "robomocap", carries, lambda d: float((d["self"] > 1).mean()))
    chosen.append(("robomocap", max(self_share, key=self_share.get), "ours self-collision on a carry"))
    hands = stat("ours", "robomocap", carries, lambda d: float((d["hold_signed"] < -1).mean()) if len(d["hold_signed"]) > 300 else 0.0)
    chosen.append(("robomocap", max(hands, key=hands.get), "hands inside the carried object"))

    parts = subsets("seed")
    floor = stat("ours", "seed", sorted(parts["floor work"]), lambda d: float(np.median(d["floor"])))
    chosen.append(("seed", max(floor, key=floor.get), "ours under the floor in floor work"))
    crawls = {n: v for n, v in floor.items() if "crawl" in n}
    chosen.append(("seed", max(crawls, key=crawls.get), "ours under the floor in a crawl"))
    floor = stat("gmr", "seed", sorted(parts["standing"]), lambda d: float(np.median(d["floor"])))
    chosen.append(("seed", max(floor, key=floor.get), "GMR soles under the floor while standing"))
    return chosen


def robot_frames(robot, out, x):
    fps = float(out["fps"])
    base_pos, base_quat = S.lerp(out["base_pos"].astype(np.float64), x), S.slerp(out["base_quat"].astype(np.float64), x)
    names = [str(n) for n in out["joint_names"]]
    joints = S.lerp(out["joint_pos"].astype(np.float64), x)
    column = {n: i for i, n in enumerate(names)}
    frames = len(x)
    qpos = np.zeros((frames, robot.model.nq))
    qpos[:, :3], qpos[:, 3:7] = base_pos, base_quat
    for n, a in zip(robot.joint_names, robot.addr):
        if n in column:
            qpos[:, a] = joints[:, column[n]]
    ends_a = np.empty((frames, len(robot.geoms), 3))
    ends_b = np.empty_like(ends_a)
    limb = np.empty((frames, len(S.LIMBS), 3))
    feet = {f: ([], []) for f in robot.feet}
    for t in range(frames):
        ends_a[t], ends_b[t] = robot.segments(qpos[t])
        xpos = robot.data.xpos
        limb[t] = np.array([xpos[b] - xpos[a] for a, b in robot.limb_bodies])
        for f in robot.feet:
            body = robot.model.body(f).id
            feet[f][0].append(xpos[body].copy())
            feet[f][1].append(robot.data.xmat[body].reshape(3, 3).copy())
    driven = [k for k, n in enumerate(names) if "finger" not in n]
    speed = np.r_[0.0, np.abs(np.diff(joints[:, driven], axis=0)).max(axis=1) * S.RATE]
    return base_pos, ends_a, ends_b, limb, feet, speed


def method_arrays(robot, method, source, segment, inp, frames):
    out = np.load(ROOT / "outputs" / RUNS.get(method, method) / source / f"{segment}.npz")
    fps = float(out["fps"])
    x = S.resample(fps, len(out["base_pos"]))[:frames]
    base_pos, a, b, limb, feet, speed = robot_frames(robot, out, x)
    r = robot.radius
    G = len(robot.geoms)

    low = np.minimum(a[..., 2], b[..., 2]) - r
    floor_flag = low < -0.01
    floor = np.maximum(-low.min(axis=1), 0.0) * 100

    i, j = robot.pairs.T
    d = S._segment_distance(a[:, i], b[:, i], a[:, j], b[:, j]) - r[i] - r[j]
    self_flag = np.zeros((frames, G), bool)
    deep = d < -0.01
    for k in range(len(i)):
        self_flag[:, i[k]] |= deep[:, k]
        self_flag[:, j[k]] |= deep[:, k]
    self_depth = np.maximum(-d.min(axis=1), 0.0) * 100

    # Foot slide with contact at the segment's own sole level, as in score.py.
    lows, speeds = [], []
    for f, geoms in robot.feet.items():
        pts = np.concatenate([a[:, geoms], b[:, geoms]], axis=1)
        rad = np.concatenate([r[geoms], r[geoms]])
        k = np.argmin(pts[..., 2] - rad, axis=1)
        lowest = pts[np.arange(frames), k] - np.array([0, 0, 1.0]) * rad[k][:, None]
        fpos, frot = np.array(feet[f][0]), np.array(feet[f][1])
        local = np.einsum("tji,tj->ti", frot[:-1], lowest[:-1] - fpos[:-1])
        moved = fpos[1:] + np.einsum("tij,tj->ti", frot[1:], local)
        lows.append(lowest[:, 2])
        speeds.append(np.r_[np.nan, np.linalg.norm(moved[:, :2] - lowest[:-1, :2], axis=1) * S.RATE * 100])
    level = np.percentile(np.minimum(*lows), 5)
    slide = np.stack([np.where((z < level + S.CONTACT) & np.r_[False, z[:-1] < level + S.CONTACT], s, np.nan) for z, s in zip(lows, speeds)], axis=1)

    human = S.lerp(inp["pos"].astype(np.float64), x * float(inp["fps"]) / fps)
    hv = np.stack([human[:, S.HUMAN_BODIES.index(hb)] - human[:, S.HUMAN_BODIES.index(ha)] for _, _, ha, hb in S.LIMBS], axis=1)
    cos = (hv * limb).sum(-1) / (np.linalg.norm(hv, axis=-1) * np.linalg.norm(limb, axis=-1) + 1e-9)
    limb_err = np.degrees(np.arccos(np.clip(cos, -1, 1))).mean(axis=1)

    result = dict(base_pos=base_pos, ends_a=a.astype(np.float32), ends_b=b.astype(np.float32), floor=floor,
                  self=self_depth, slide=slide, speed=speed, limb=limb_err)
    flags = np.zeros((frames, G), np.uint8)  # 0 none, 1 floor, 2 self, 3 object, 4 hand touching while holding
    flags[floor_flag] = 1
    flags[self_flag] = 2
    if "obj_names" in inp and "obj_pos" in out.files:
        hold = S.holds(inp, x * float(inp["fps"]) / fps)[:, :frames]
        ox = np.clip(np.round(x).astype(int), 0, out["obj_pos"].shape[1] - 1)
        pts = a[:, :, None] + (b - a)[:, :, None] * np.linspace(0, 1, 5)[None, None, :, None]
        surface_all = np.full((frames, G), np.inf)
        hand_signed = np.full((frames, 2), np.nan)
        touching = np.zeros((frames, G), bool)
        for k in range(len(inp["obj_names"])):
            kind = str(inp["obj_types"][k])
            if kind not in S.MESHES[source]:
                continue
            p, q, s = out["obj_pos"][k, ox].astype(np.float64), out["obj_quat"][k, ox].astype(np.float64), out["obj_scale"][k, ox].astype(np.float64)
            ok = np.isfinite(p).all(axis=1) & np.isfinite(q).all(axis=1) & (s > 1e-3)
            if not ok.any():
                continue
            qn = np.nan_to_num(q) + np.array([1e-9, 0, 0, 0])
            dist = S.object_distance(source, kind, np.nan_to_num(p), qn / np.linalg.norm(qn, axis=1, keepdims=True),
                                     np.maximum(np.nan_to_num(s), 1e-3), pts.reshape(frames, -1, 3)).reshape(frames, G, 5)
            surface = np.where(ok[:, None], dist.min(axis=2) - r[None], np.inf)
            surface_all = np.minimum(surface_all, surface)
            for h, name in enumerate(S.HAND_OFFSETS):
                geoms = robot.hand[name]
                mask = hold[k, :, h] & ok
                gap = surface[:, geoms].min(axis=1)
                hand_signed[mask, h] = np.fmin(hand_signed[mask, h], gap[mask] * 100)
                for g in geoms:
                    touching[:, g] |= mask & (surface[:, g] >= -0.01) & (surface[:, g] <= 0.02)
        flags[touching] = 4
        flags[surface_all < -0.01] = 3
        result.update(hand_signed=hand_signed, object=np.maximum(-np.where(np.isfinite(surface_all), surface_all, 0).min(axis=1), 0) * 100,
                      obj_pos=out["obj_pos"][:, ox].astype(np.float32), obj_quat=out["obj_quat"][:, ox].astype(np.float32),
                      obj_scale=out["obj_scale"][:, ox].astype(np.float32))
    result["flags"] = flags
    return result


def human_arrays(inp, frames):
    x = np.arange(frames) * float(inp["fps"]) / S.RATE
    fr = np.clip(np.round(x).astype(int), 0, len(inp["pos"]) - 1)
    result = dict(pos=S.lerp(inp["pos"].astype(np.float64), np.minimum(x, len(inp["pos"]) - 1)).astype(np.float32))
    if "obj_names" in inp:
        result["hold"] = S.holds(inp, x)
        result["obj_pos"] = inp["obj_pos"][:, fr].astype(np.float32)
        result["obj_quat"] = inp["obj_quat"][:, fr].astype(np.float32)
        scale = inp["obj_scale"][:, fr] if "obj_scale" in inp else np.ones(inp["obj_pos"].shape[:1] + (len(fr),))
        result["obj_scale"] = np.where(inp["obj_valid"][:, fr], scale, 0).astype(np.float32)
        quat = inp["quat"][fr]
        result["hand_points"] = np.stack([inp["pos"][fr, S.HUMAN_BODIES.index(h)] + Rotation.from_quat(quat[:, S.HUMAN_BODIES.index(h)][:, [1, 2, 3, 0]]).apply(o)
                                          for h, o in S.HAND_OFFSETS.items()], axis=1).astype(np.float32)
    return result


def window(source, segment, methods, frames, reason):
    """Return the first and last frame to keep: the whole segment, or WINDOW seconds around its worst moment."""
    keep = int(WINDOW * S.RATE)
    if frames <= keep:
        return 0, frames
    method = "gmr" if reason.startswith("GMR") else "ours"
    d = load_scores(method, source, segment)
    if "speed" in reason:
        center = int(np.argmax(d["speed"]))
    elif "self" in reason:
        center = int(np.argmax(np.convolve(d["self"] > 1, np.ones(keep), "same")))
    elif "floor" in reason:
        center = int(np.argmax(np.convolve(d["floor"] > 1, np.ones(keep), "same")))
    else:
        center = frames // 2
    start = int(np.clip(center - keep // 2, 0, frames - keep))
    return start, start + keep


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "meshes").mkdir(exist_ok=True)
    robot = S.Robot()
    chosen = pick()
    (OUT / "chosen.json").write_text(json.dumps(chosen, indent=1))
    for source, segment, reason in chosen:
        methods = METHODS.get(source, DEFAULT_METHODS)
        inp = dict(np.load(ROOT / "inputs" / source / f"{segment}.npz"))
        outs = [np.load(ROOT / "outputs" / RUNS.get(m, m) / source / f"{segment}.npz") for m in methods]
        frames = min(len(S.resample(float(o["fps"]), len(o["base_pos"]))) for o in outs)
        frames = min(frames, int((len(inp["pos"]) - 1) / float(inp["fps"]) * S.RATE) + 1)
        start, stop = window(source, segment, methods, frames, reason)
        data = {"reason": reason, "source": source, "segment": segment, "methods": np.array(methods), "start": start,
                "radius": robot.radius.astype(np.float32), "geom_names": np.array([robot.model.geom(g).name or robot.model.body(robot.body[i]).name for i, g in enumerate(robot.geoms)]),
                "human_bodies": np.array(S.HUMAN_BODIES), "room_scale": float(inp["room_scale"])}
        for k, v in human_arrays(inp, frames).items():
            data[f"human/{k}"] = v[:, start:stop] if k == "hold" or k.startswith("obj_") else v[start:stop]
        if "obj_names" in inp:
            data["obj_names"], data["obj_types"] = inp["obj_names"], inp["obj_types"]
            data["obj_box_center"], data["obj_box_size"] = inp["obj_box_center"], inp["obj_box_size"]
            for kind in set(map(str, inp["obj_types"])):
                target = OUT / "meshes" / f"{source}__{kind}.npz"
                if kind in S.MESHES[source] and not target.exists():
                    mesh = trimesh.load(S.MESHES[source][kind], force="mesh")
                    np.savez_compressed(target, vertices=np.asarray(mesh.vertices, np.float32), faces=np.asarray(mesh.faces, np.uint32))
        for m in methods:
            for k, v in method_arrays(robot, m, source, segment, inp, frames).items():
                data[f"{m}/{k}"] = v[:, start:stop] if k.startswith("obj_") else v[start:stop]
        np.savez_compressed(OUT / f"{source}__{segment}.npz", **data)
        print(source, segment, reason, f"frames {start}-{stop}", flush=True)


if __name__ == "__main__":
    main()
