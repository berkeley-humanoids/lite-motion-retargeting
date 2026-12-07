"""Print the floor shifts of convert_omomo.py per subject, and of the listed segments.

Usage: shift_summary.py <segment> ...
"""
import json
import sys

import numpy as np

s = json.load(open("smplx_in/omomo/shifts.json"))
for subj in ("sub16", "sub17"):
    for key in ("shift_m", "end_frames_shift_m", "stance_spread_m"):
        v = np.array([r[key] for k, r in s.items() if k.startswith(subj)]) * 1000
        print(subj, key, "median %.1f mm, p5 %.1f, p95 %.1f, min %.1f, max %.1f" % (np.median(v), *np.percentile(v, [5, 95]), v.min(), v.max()))
v = np.array([r["shift_m"] - r["end_frames_shift_m"] for r in s.values()]) * 1000
print("stance rule minus end-frame rule: median %.1f, p5 %.1f, p95 %.1f, |d|>15mm: %d" % (np.median(v), *np.percentile(v, [5, 95]), (abs(v) > 15).sum()))
for k in sys.argv[1:]:
    print(k, {a: round(b * 1000, 1) for a, b in s[k].items()})
