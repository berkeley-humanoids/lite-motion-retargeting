"""Summarize checks.json of the export: one line per check over all segments.

Usage: summarize_checks.py <checks json>
"""

import collections
import json
import sys

import numpy as np

data = json.load(open(sys.argv[1]))
c = data["checks"]
print(f"segments {len(c)}, missing {len(data['missing'])}: {data['missing']}")
frames = sum(r["frames"] for r in c.values())
seconds = np.array([r["seconds"] for r in c.values()])
print(f"frames {frames} ({frames / 30 / 60:.2f} min of motion), solve seconds sum {seconds.sum():.0f} s, "
      f"per segment median {np.median(seconds):.1f} s, max {seconds.max():.1f} s, missing seconds {int(np.isnan(seconds).sum())}")
print(f"seconds per frame: median {np.median([r['seconds'] / r['frames'] for r in c.values()]) * 1000:.1f} ms")
print("all finite:", all(r["finite"] for r in c.values()))
print("max limit violation after clip (rad):", max(r["limit_violation_rad"] for r in c.values()),
      "max float32 step before clip:", max(r["limit_step_before_clip_rad"] for r in c.values()))
print("finger |q| max before zeroing:", max(r["finger_abs_max_rad"] for r in c.values()))
med = np.array([r["sole_stand_mm"]["median"] for r in c.values() if r["sole_stand_mm"]])
p5 = np.array([r["sole_stand_mm"]["p5"] for r in c.values() if r["sole_stand_mm"]])
p95 = np.array([r["sole_stand_mm"]["p95"] for r in c.values() if r["sole_stand_mm"]])
print(f"segments with standing frames: {len(med)}; standing frames {sum(r['stand_frames'] for r in c.values())}")
print(f"lowest sole while human stands, per-segment median: median {np.median(med):.1f} mm, p5 {np.percentile(med, 5):.1f}, "
      f"p95 {np.percentile(med, 95):.1f}, max {med.max():.1f}; |median|<5 mm in {np.mean(abs(med) < 5) * 100:.1f}% of segments")
print(f"  per-segment p5 (min over segments) {p5.min():.1f} mm, per-segment p95 (max over segments) {p95.max():.1f} mm")
smin = np.array([r["sole_min_mm"] for r in c.values()])
print(f"lowest sole over all frames, per segment: median {np.median(smin):.1f} mm, min {smin.min():.1f} mm")
for key in ("pelvis_lag_frames", "pelvis_velocity_lag_frames"):
    print(key, sorted(collections.Counter(r[key] for r in c.values()).items()))
corr = np.array([r["pelvis_corr"] for r in c.values()])
print(f"pelvis height corr at lag 0: median {np.median(corr):.3f}, p5 {np.percentile(corr, 5):.3f}")
xy = np.array([r["pelvis_xy_vs_scaled_human_mm"] for r in c.values()])
print(f"robot pelvis xy vs scaled human pelvis xy: median {np.median(xy):.0f} mm, p95 {np.percentile(xy, 95):.0f} mm")
scales = collections.Counter(round(r["world_scale"], 6) for r in c.values())
print("world_scale values:", dict(scales))
