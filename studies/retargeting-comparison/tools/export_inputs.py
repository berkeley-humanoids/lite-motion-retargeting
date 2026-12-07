"""Pick the test sets of the retargeting comparison, and write one input file per segment.

Run from a Lite-Motion-Retargeting checkout with its venv:
    .venv/bin/python $RETARGET_CMP/tools/export_inputs.py $RETARGET_CMP

Sets (fixed by seed 0):
    omomo      the 602 sequences of the release test split
    lafan1bvh  all 77 takes
    robomocap  60 carries + 40 other takes of the test split (a carry: a hand holds an object for >= 2 s)
    seed       the 456 takes that the version 3 filter dropped for floor penetration + 544 kept takes of the test split

An input file ``inputs/<source>/<segment>.npz`` holds the human clip at its source rate (``fps``,
``bodies``, ``pos`` (T, 19, 3), ``quat`` (T, 19, 4) wxyz rest-normalized, ``rest`` (19, 3)), the
path of the source file, the room scale of our calibration (``room_scale``), and for a source with
objects the repaired objects (``obj_*``, (N, T) first) with ``held_by`` (N, T): 1 left, 2 right, 3 both.
"""

import csv
import json
import random
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from lite_motion_retargeting.retargeting import load_models
from lite_motion_retargeting.retargeting.ik.human import calibrate
from lite_motion_retargeting.scripts.convert import segment_id, split_of
from lite_motion_retargeting.sources import SOURCES, clips
from lite_motion_retargeting.sources.human import HUMAN_BODIES
from lite_motion_retargeting.sources.labels import LABELS
from lite_motion_retargeting.sources.object_repair import repair_objects

OUT = Path(sys.argv[1])
MODELS = None


def split(source: str, path: Path) -> str:
    """Return the split of a take, or ``missing`` if its source file is missing."""
    try:
        labels = LABELS[source](path)
    except FileNotFoundError:
        return "missing"
    return labels.split or split_of(labels.group, 0.05, 0.05)


def carry_seconds(path: Path) -> float:
    """Return how long a hand holds an object in a take, or -1 if the take does not load."""
    try:
        objects = SOURCES["robomocap"].load_objects(path)
    except FileNotFoundError:
        return -1.0
    if objects is None:
        return 0.0
    return float((objects.held_by > 0).any(axis=0).sum() / SOURCES["robomocap"].load(path).fps)


def export(job: tuple[str, str]) -> tuple[str, str, str | None]:
    global MODELS
    source, path = job[0], Path(job[1])
    if MODELS is None:
        MODELS = load_models()
    segment = segment_id(source, path)
    try:
        clip = SOURCES[source].load(path)
        arrays = {
            "fps": clip.fps, "bodies": np.array(HUMAN_BODIES), "pos": clip.pos, "quat": clip.quat, "rest": clip.rest,
            "source_path": str(path.resolve()), "segment": segment, "source": source,
            "room_scale": calibrate(MODELS.lite, clip.rest).scale,
            "filled": np.zeros(len(clip.pos), bool) if clip.filled is None else clip.filled,
        }
        loader = SOURCES[source].load_objects
        objects = loader(path) if loader else None
        if objects is not None:
            repaired = repair_objects(objects, clip)
            arrays |= {
                "obj_names": np.array(repaired.names), "obj_types": np.array(repaired.types),
                "obj_pose_frames": np.array(repaired.pose_frames),
                "obj_pos": repaired.pos, "obj_quat": repaired.quat, "obj_valid": repaired.valid,
                "obj_state": repaired.state, "obj_held_by": repaired.held_by,
                "obj_box_center": repaired.box_center, "obj_box_size": repaired.box_size,
                **({"obj_scale": repaired.scale} if repaired.scale is not None else {}),
            }
        target = OUT / "inputs" / source / f"{segment}.npz"
        target.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(target, **arrays)
        return source, segment, None
    except Exception as error:  # noqa: BLE001
        return source, segment, f"{type(error).__name__}: {error}"


def main() -> None:
    rng = random.Random(0)
    sets: dict[str, list[str]] = {}
    with Pool(96) as pool:
        omomo = clips("omomo")
        sets["omomo"] = [str(p) for p in omomo if split("omomo", p) == "test"]
        sets["lafan1bvh"] = [str(p) for p in clips("lafan1bvh")]

        rmc = [p for p in clips("robomocap") if split("robomocap", p) == "test"]
        held = pool.map(carry_seconds, rmc, chunksize=2)
        carries = [p for p, s in zip(rmc, held) if s >= 2.0]
        others = [p for p, s in zip(rmc, held) if 0.0 <= s < 2.0]
        print(f"robomocap test: {len(rmc)} takes, {len(carries)} carries")
        sets["robomocap"] = [str(p) for p in rng.sample(carries, min(60, len(carries))) + rng.sample(others, min(40, len(others)))]

        props = {row["clip"]: row for row in csv.DictReader(open("logs/props_v3_seed.csv"))}
        seed_all = {segment_id("seed", p): p for p in clips("seed")}
        floor = sorted(name for name, row in props.items() if row["drop_reason"] == "ground_penetration" and name in seed_all)
        kept = sorted(name for name, row in props.items() if not row["drop_reason"] and name in seed_all and row["split"] == "test")
        print(f"seed: {len(floor)} floor-penetration takes, {len(kept)} kept test takes")
        sets["seed"] = [str(seed_all[n]) for n in floor + rng.sample(kept, 1000 - len(floor))]

        (OUT / "sets.json").write_text(json.dumps(sets, indent=1))
        jobs = [(source, path) for source, paths in sets.items() for path in paths]
        results = pool.map(export, jobs, chunksize=2)
    failed = [r for r in results if r[2]]
    for source in sets:
        print(source, sum(1 for r in results if r[0] == source and not r[2]), "written")
    (OUT / "inputs" / "failed.txt").write_text("".join(f"{s} {g} {e}\n" for s, g, e in failed))
    print(len(failed), "failed")


if __name__ == "__main__":
    main()
