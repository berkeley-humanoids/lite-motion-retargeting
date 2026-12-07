"""Calibrate a hand-object hold rule on RoboMoCap labels, then apply it to OMOMO.

Run from $RETARGET_CMP: envs/score/bin/python tools/hold_rule.py <out.json>
Prints aggregate numbers only.

Hand point: the wrist plus 8 cm along the hand (the T-pose hand points along +y for the left
hand and -y for the right hand). Distance: unsigned, from the hand point to the object mesh.
"""
import json
import os
import random
import sys
from functools import cache
from multiprocessing import Pool

import numpy as np
import trimesh
from scipy.ndimage import binary_closing, uniform_filter1d
from scipy.spatial.transform import Rotation

from lite_motion_retargeting.sources import SOURCES, clips
from lite_motion_retargeting.sources.human import HUMAN_BODIES
from lite_motion_retargeting.sources.labels import LABELS
from lite_motion_retargeting.sources.object_repair import LOST, repair_objects

MESHES = json.load(open(os.path.join(os.environ.get("RETARGET_CMP", "."), "meshes.json")))
RATE = 30
HANDS = [(HUMAN_BODIES.index("left_hand"), np.array([0.0, 0.08, 0.0])), (HUMAN_BODIES.index("right_hand"), np.array([0.0, -0.08, 0.0]))]
DISTANCES = (0.03, 0.05, 0.08, 0.10)
MOVING = 0.02  # m/s
GAP = 0.5  # s


@cache
def mesh(source, kind):
    return trimesh.load(MESHES[source][kind], force="mesh")


def hand_points(clip, index):
    points = []
    for body, offset in HANDS:
        rot = Rotation.from_quat(clip.quat[index, body][:, [1, 2, 3, 0]])
        points.append(clip.pos[index, body] + rot.apply(offset))
    return np.stack(points, axis=1)  # (t, 2, 3)


def distances(source, path):
    clip = SOURCES[source].load(path)
    objects = repair_objects(SOURCES[source].load_objects(path), clip)
    step = max(1, round(clip.fps / RATE))
    index = np.arange(0, len(clip.pos), step)
    hands = hand_points(clip, index)
    rows = []
    for n, kind in enumerate(objects.types):
        if kind not in MESHES[source] or objects.pose_frames[n] != "mesh":
            continue
        pos, quat = objects.pos[n, index], objects.quat[n, index]
        ok = objects.valid[n, index] & (objects.state[n, index] != LOST) & np.isfinite(pos).all(axis=1)
        if ok.sum() < 10:
            continue
        scale = np.ones(len(index)) if objects.scale is None else objects.scale[n, index]
        ok &= scale > 1e-3
        rot = Rotation.from_quat(np.nan_to_num(quat)[:, [1, 2, 3, 0]] + np.array([0, 0, 0, 1e-9]))
        local = np.stack([rot.inv().apply(hands[:, h] - np.nan_to_num(pos)) / scale[:, None].clip(1e-3) for h in range(2)], axis=1)
        dist = np.full((len(index), 2), np.inf)
        if ok.any():
            _, d, _ = trimesh.proximity.closest_point(mesh(source, kind), local[ok].reshape(-1, 3))
            dist[ok] = d.reshape(-1, 2) * scale[ok, None]
        speed = np.full(len(index), 0.0)
        p = np.nan_to_num(pos)
        speed[1:] = np.linalg.norm(np.diff(p, axis=0), axis=1) * RATE
        speed = uniform_filter1d(speed, 7)
        held = objects.held_by[n, index]
        rows.append({"dist": dist, "speed": speed, "ok": ok,
                     "label": np.stack([(held & 1) > 0, (held & 2) > 0], axis=1)})
    return rows


def rule(dist, speed, ok, d, moving, hysteresis):
    contact = dist < d
    hold = contact & (speed[:, None] > moving) if moving else contact.copy()
    if hysteresis:
        # Once a hold starts, it lasts while the hand stays within 1.6 d of the object.
        near = dist < 1.6 * d
        for h in range(2):
            on = False
            for t in range(len(hold)):
                on = hold[t, h] or (on and near[t, h])
                hold[t, h] = on
    gap = round(GAP * RATE)
    for h in range(2):
        hold[:, h] = binary_closing(hold[:, h], np.ones(gap))
    return hold & ok[:, None]


def score(rows, **kw):
    tp = fp = fn = 0
    for r in rows:
        pred = rule(r["dist"], r["speed"], r["ok"], **kw)
        lab = r["label"] & r["ok"][:, None]
        tp += (pred & lab).sum(); fp += (pred & ~lab).sum(); fn += (~pred & lab).sum()
    p = tp / max(tp + fp, 1); rc = tp / max(tp + fn, 1)
    return {"precision": p, "recall": rc, "f1": 2 * p * rc / max(p + rc, 1e-9)}


def job(args):
    try:
        return distances(*args)
    except Exception as error:  # noqa: BLE001
        return []


def main():
    random.seed(0)
    rmc = [p for p in clips("robomocap") if "/locomanipulation/" in str(p)]
    rmc = random.sample(rmc, min(240, len(rmc)))
    with Pool(32) as pool:
        rows = [r for rs in pool.map(job, [("robomocap", p) for p in rmc], chunksize=1) for r in rs]
    labeled = [r for r in rows if r["label"].any()]
    out = {"robomocap_objects": len(rows), "with_labels": len(labeled), "rules": []}
    for d in DISTANCES:
        for moving in (0.0, MOVING):
            for hysteresis in (False, True):
                s = score(labeled, d=d, moving=moving, hysteresis=hysteresis)
                out["rules"].append({"d": d, "moving": moving, "hysteresis": hysteresis, **s})
                print(d, moving, hysteresis, {k: round(v, 3) for k, v in s.items()}, flush=True)
    # Distance of the hand during labeled holds.
    held_d = np.concatenate([r["dist"][r["label"] & r["ok"][:, None]] for r in labeled])
    out["labeled_hold_dist_pct"] = {p: float(np.percentile(held_d[np.isfinite(held_d)], p)) for p in (50, 75, 90, 95)}
    best = max(out["rules"], key=lambda r: r["f1"])
    out["best"] = best
    print("best", best, "labeled hold dist", out["labeled_hold_dist_pct"])

    omomo = random.sample(clips("omomo"), 1500)
    with Pool(32) as pool:
        rows = [r for rs in pool.map(job, [("omomo", p) for p in omomo], chunksize=2) for r in rs]
    held = sum(rule(r["dist"], r["speed"], r["ok"], d=best["d"], moving=best["moving"], hysteresis=best["hysteresis"]).any(axis=1).sum() for r in rows)
    frames = sum(len(r["ok"]) for r in rows)
    either = [rule(r["dist"], r["speed"], r["ok"], d=best["d"], moving=best["moving"], hysteresis=best["hysteresis"]) for r in rows]
    out["omomo"] = {"objects": len(rows), "hold_share": held / frames,
                    "both_hands_share_of_hold": sum((e.all(axis=1)).sum() for e in either) / max(held, 1),
                    "objects_never_held": sum(1 for e in either if not e.any())}
    print("omomo", out["omomo"])
    json.dump(out, open(sys.argv[1], "w"), indent=1, default=float)


if __name__ == "__main__":
    main()
