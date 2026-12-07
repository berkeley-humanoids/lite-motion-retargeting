"""Run our IK (rotation copy, planting, room mode with holds) on every input; write outputs/ours.

Run: envs/score/bin/python tools/run_ours.py [<source> ...] [--workers N]
RoboMoCap holds come from its labels, OMOMO holds from the hold rule in score.py, as the dataset
build would use them. Sources without objects run without the room.
"""
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from score import ROOT, holds  # noqa: E402

from lite_motion_retargeting.layers import room_objects  # noqa: E402
from lite_motion_retargeting.retargeting import load_models, retarget_loaded  # noqa: E402
from lite_motion_retargeting.sources import SOURCES  # noqa: E402
from lite_motion_retargeting.sources.object_repair import repair_objects  # noqa: E402
from lite_motion_retargeting.store import FPS  # noqa: E402

MODELS = None


def run(job):
    global MODELS
    source, path = job
    if MODELS is None:
        MODELS = load_models()
    try:
        inp = dict(np.load(path))
        clip = SOURCES[source].load(Path(str(inp["source_path"])))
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
        target = ROOT / "outputs" / "ours" / source / path.name
        target.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(target, **arrays)
        return None
    except Exception as error:  # noqa: BLE001
        return f"{source} {path.name}: {type(error).__name__}: {error}"


def main():
    args = sys.argv[1:]
    workers = 32
    if "--workers" in args:
        k = args.index("--workers")
        workers = int(args[k + 1])
        del args[k:k + 2]
    limit = None
    if "--limit" in args:
        k = args.index("--limit")
        limit = int(args[k + 1])
        del args[k:k + 2]
    sources = args or ["omomo", "lafan1bvh", "robomocap", "seed"]
    jobs = [(s, p) for s in sources for p in sorted((ROOT / "inputs" / s).glob("*.npz"))[:limit]]
    with Pool(workers) as pool:
        errors = [e for e in pool.imap_unordered(run, jobs, chunksize=1) if e]
    print(f"ours: {len(jobs) - len(errors)} done, {len(errors)} failed")
    for e in errors[:20]:
        print(e)


if __name__ == "__main__":
    main()
