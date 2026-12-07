"""Pool the scores of each method over every listed segment, all sources together.

Run: envs/score/bin/python tools/pool_all.py <list.txt> <method> [<method> ...] > pooled.json
"""
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

import summarize

listing, methods = Path(sys.argv[1]), sys.argv[2:]
by_source = defaultdict(set)
for line in listing.read_text().split():
    source, segment = line.split("/")
    by_source[source].add(segment)


table = {}
for method in methods:
    samples = defaultdict(list)
    keys = ("slide_level", "floor", "self", "speed", "limb", "hold_signed")
    cost, minutes = 0.0, 0.0
    for source, segments in by_source.items():
        for name in sorted(segments):
            d = np.load(summarize.ROOT / "scores" / method / source / f"{name}.npz")
            for k in keys:
                if k in d.files:
                    samples[k].append(d[k].reshape(-1))
            cost += float(d["seconds_per_min"]) * float(d["minutes"])
            minutes += float(d["minutes"])
    s = {k: np.concatenate(v) for k, v in samples.items()}
    table[method] = {
        "segments": sum(len(v) for v in by_source.values()), "minutes": minutes,
        "slide_level_p95_cm_s": float(np.percentile(s["slide_level"], 95)),
        "floor_frames_over_1cm": float(np.mean(s["floor"] > 1.0)),
        "self_frames_over_1cm": float(np.mean(s["self"] > 1.0)),
        "speed_p99_rad_s": float(np.percentile(s["speed"], 99)),
        "limb_median_deg": float(np.median(s["limb"])), "limb_p90_deg": float(np.percentile(s["limb"], 90)),
        "hold_contact": float(np.mean((s["hold_signed"] >= -1.0) & (s["hold_signed"] <= 2.0))),
        "hold_inside_over_1cm": float(np.mean(-s["hold_signed"] > 1.0)),
        "seconds_per_min": cost / minutes,
    }
print(json.dumps(table, indent=1))
