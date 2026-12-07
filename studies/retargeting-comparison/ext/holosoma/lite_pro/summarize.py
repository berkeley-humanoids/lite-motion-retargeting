"""Per-source totals over the written outputs: time, relaxed and failed QPs, skipped objects."""
import collections
import glob
import json
import os

import numpy as np

ROOT = os.path.join(os.environ.get("RETARGET_CMP", "."), "outputs", "mesh")
for source in ("omomo", "lafan1bvh", "seed", "robomocap"):
    files = sorted(glob.glob(f"{ROOT}/{source}/*.npz"))
    if not files:
        continue
    frames = seconds = solves = 0
    relaxed_self = relaxed_all = failed = 0
    seg_relaxed = seg_failed = 0
    skipped = collections.Counter()
    modes = collections.Counter()
    worst = []
    for f in files:
        o = np.load(f)
        n = json.loads(str(o["notes"]))
        T = len(o["base_pos"])
        frames += T
        seconds += float(o["seconds"])
        solves += n["qp_solves"]
        a, b, c = len(n["relaxed_frames_no_self_collision"]), len(n["relaxed_frames_no_collision"]), len(n["failed_frames"])
        relaxed_self += a
        relaxed_all += b
        failed += c
        seg_relaxed += bool(a or b)
        seg_failed += bool(c)
        modes[n["mode"]] += 1
        for k, why in n["objects_skipped"].items():
            skipped[why] += 1
        worst.append((c, b, a, f.split("/")[-1][:-4]))
    worst.sort(reverse=True)
    print(json.dumps({
        "source": source, "segments": len(files), "modes": dict(modes), "frames_30hz": frames,
        "motion_min": round(frames / 30 / 60, 1), "cpu_s": round(seconds), "s_per_frame": round(seconds / frames, 3),
        "s_per_motion_min": round(seconds / (frames / 30 / 60)), "qp_per_frame": round(solves / frames, 2),
        "frames_relaxed_no_self": relaxed_self, "frames_relaxed_no_collision": relaxed_all, "frames_failed": failed,
        "segments_relaxed": seg_relaxed, "segments_failed": seg_failed, "objects_skipped": dict(skipped),
        "worst": worst[:4],
    }))
