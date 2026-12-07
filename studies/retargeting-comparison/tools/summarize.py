"""Pool the scores of every method on the segments that all of them finished, per source and subset.

Run: envs/score/bin/python tools/summarize.py <method> [<method> ...] > summary.json
Prints a JSON table: method -> source/subset -> measure -> value.
"""
import json
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(os.environ.get("RETARGET_CMP", "."))
CACHE = Path(os.environ.get("LMR_CACHE", ".cache"))


def subsets(source: str) -> dict[str, set[str]]:
    """Return the subsets of a source by segment: carries and others, floor work and standing."""
    paths = json.loads((ROOT / "sets.json").read_text())[source]
    segment = {str(np.load(f)["source_path"]): f.stem for f in (ROOT / "inputs" / source).glob("*.npz")}
    ids = [segment[str((CACHE / p).resolve())] for p in paths]
    if source == "robomocap":
        return {"carries": set(ids[:60]), "other": set(ids[60:])}
    if source == "seed":
        return {"floor work": set(ids[:456]), "standing": set(ids[456:])}
    return {}


def pool(method: str, source: str, segments: set[str]) -> dict[str, float]:
    keys = ("slide", "slide_level", "sole_level", "floor", "self", "speed", "limb", "hold_gap", "hold_signed", "object", "object_groups")
    samples = {k: [] for k in keys}
    cost, minutes = [], 0.0
    for name in sorted(segments):
        d = np.load(ROOT / "scores" / method / source / f"{name}.npz")
        for k in keys:
            if k in d.files:
                samples[k].append(d[k][:, 0] if k == "object_groups" else d[k].reshape(-1))
        cost.append(float(d["seconds_per_min"]) * float(d["minutes"]))
        minutes += float(d["minutes"])
    s = {k: np.concatenate(v) if v else np.zeros(0) for k, v in samples.items()}
    pct = lambda a, p: float(np.percentile(a, p)) if len(a) else None
    share = lambda a, t: float(np.mean(a > t)) if len(a) else None
    return {
        "segments": len(segments), "minutes": minutes,
        "slide_median_cm_s": pct(s["slide"], 50), "slide_p95_cm_s": pct(s["slide"], 95),
        "slide_level_median_cm_s": pct(s["slide_level"], 50), "slide_level_p95_cm_s": pct(s["slide_level"], 95),
        "sole_level_median_cm": pct(s["sole_level"], 50),
        "floor_frames_over_1cm": share(s["floor"], 1.0), "floor_p99_cm": pct(s["floor"], 99),
        "self_frames_over_1cm": share(s["self"], 1.0), "self_p99_cm": pct(s["self"], 99),
        "speed_p99_rad_s": pct(s["speed"], 99), "speed_max_rad_s": float(s["speed"].max()) if len(s["speed"]) else None,
        "limb_median_deg": pct(s["limb"], 50), "limb_p90_deg": pct(s["limb"], 90),
        "hold_gap_median_cm": pct(s["hold_gap"], 50), "hold_frames_within_2cm": float(np.mean(s["hold_gap"] < 2.0)) if len(s["hold_gap"]) else None,
        "hold_contact": float(np.mean((s["hold_signed"] >= -1.0) & (s["hold_signed"] <= 2.0))) if len(s["hold_signed"]) else None,
        "hold_inside_over_1cm": share(-s["hold_signed"], 1.0),
        "object_frames_over_1cm": share(s["object"], 1.0), "object_p99_cm": pct(s["object"], 99),
        "hands_in_object_over_1cm": share(s["object_groups"], 1.0),
        "seconds_per_min": float(np.nansum(cost) / minutes) if minutes else None,
    }


def main():
    methods = sys.argv[1:]
    table = {m: {} for m in methods}
    for source in ("omomo", "lafan1bvh", "robomocap", "seed"):
        done = {m: {f.stem for f in (ROOT / "scores" / m / source).glob("*.npz")} for m in methods}
        done = {m: v for m, v in done.items() if v}
        common = set.intersection(*done.values()) if done else set()
        if not common:
            continue
        groups = {source: common} | {f"{source}/{k}": v & common for k, v in subsets(source).items()}
        for m in done:
            for label, segments in groups.items():
                if segments:
                    table[m][label] = pool(m, source, segments)
    print(json.dumps(table, indent=1))


if __name__ == "__main__":
    main()
