"""Retarget the comparison inputs (19 rest-normalized bodies) onto Lite Pro with GMR.

Follows scripts/smplx_to_robot_dataset.py: one GMR instance per clip, 30 fps, then
HEIGHT_ADJUST (shift the root so the lowest body origin over the clip is at z = 0).
Differences: the human comes from the comparison .npz files (positions and rest-normalized
rotations, no BVH or SMPL-X reader); 120 Hz clips are decimated to 30 Hz exactly (every 4th
frame) instead of interpolated; the human scale table is computed per clip from the clip's rest
pose (make_lite_pro.scale_table) and actual_human_height is None; ROOT_ORIGIN_OFFSET (xy shift to
the first frame) is skipped so that the output stays in the input world frame.

Run: python scripts/human19_to_robot_dataset.py --src <inputs> --tgt <outputs/gmr> [--segments f]
"""

import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[_v] = "1"

import argparse
import contextlib
import io
import json
import multiprocessing as mp
import pathlib
import sys
import time
import traceback

import mujoco as mj
import numpy as np
import torch

from general_motion_retargeting import GeneralMotionRetargeting as GMR
from general_motion_retargeting.kinematics_model import KinematicsModel
from general_motion_retargeting.params import ROBOT_XML_DICT

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from make_lite_pro import HUMAN19, robot_zero, scale_table  # noqa: E402

ROBOT = "lite_pro"
TGT_FPS = 30


def frames_of(d, step):
    pos, quat = d["pos"][::step], d["quat"][::step]
    names = [str(n) for n in d["bodies"]]
    assert names == HUMAN19, names
    return [{n: (pos[t, i], quat[t, i]) for i, n in enumerate(names)} for t in range(len(pos))]


def process(args):
    src, tgt = args
    torch.set_num_threads(1)
    try:
        d = np.load(src, allow_pickle=False)
        fps = float(d["fps"])
        step = int(round(fps / TGT_FPS)) if fps > TGT_FPS and abs(fps / TGT_FPS - round(fps / TGT_FPS)) < 1e-6 else 1
        frames = frames_of(d, step)

        xml = str(ROBOT_XML_DICT[ROBOT])
        robot_pos, _, pelvis_height = robot_zero(open(xml).read())
        with contextlib.redirect_stdout(io.StringIO()):
            retarget = GMR(src_human="human19", tgt_robot=ROBOT, actual_human_height=None, verbose=False)
        retarget.human_scale_table = scale_table(d["rest"], robot_pos, pelvis_height)
        kin = KinematicsModel(retarget.xml_file, device="cpu")
        model = retarget.model

        t0 = time.time()
        qpos = np.array([retarget.retarget(f) for f in frames])
        root_pos, root_rot, dof_pos = qpos[:, :3].copy(), qpos[:, 3:7].copy(), qpos[:, 7:].copy()
        # HEIGHT_ADJUST of smplx_to_robot_dataset.py: lowest body origin over the clip -> z = 0.
        body_pos, _ = kin.forward_kinematics(
            torch.from_numpy(root_pos).float(),
            torch.from_numpy(root_rot[:, [1, 2, 3, 0]]).float(),
            torch.from_numpy(dof_pos).float(),
        )
        lowest = float(torch.min(body_pos[..., 2]).item())
        root_pos[:, 2] -= lowest
        seconds = time.time() - t0

        s = float(retarget.human_scale_table[retarget.human_root_name])
        offset = np.array([0.0, 0.0, -lowest])
        joint_names = [model.joint(j).name for j in range(1, model.njnt)]
        out = dict(
            fps=np.float64(fps / step),
            time_offset_s=np.float64(0.0),
            base_pos=root_pos,
            base_quat=root_rot,
            joint_names=np.array(joint_names),
            joint_pos=dof_pos,
            world_scale=np.float64(s),
            world_offset=offset,
            seconds=np.float64(seconds),
            device=np.array("cpu"),
            notes=np.array(json.dumps(dict(
                source_fps=fps, decimation=step, human_scale_table=retarget.human_scale_table,
                height_adjust_lowest_body_z=lowest,
            ))),
        )
        if "obj_pos" in d.files:
            n = d["obj_pos"].shape[0]
            src_scale = d["obj_scale"][:, ::step] if "obj_scale" in d.files else np.ones((n, len(frames)))
            out["obj_pos"] = d["obj_pos"][:, ::step] * s + offset
            out["obj_quat"] = d["obj_quat"][:, ::step]
            out["obj_scale"] = src_scale * s
        tgt.parent.mkdir(parents=True, exist_ok=True)
        np.savez(tgt.with_suffix(".tmp.npz"), **out)
        os.replace(tgt.with_suffix(".tmp.npz"), tgt)
        return src.name, len(frames) / (fps / step), seconds, None
    except Exception:
        return src.name, 0.0, 0.0, traceback.format_exc()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--src", type=pathlib.Path, required=True)
    p.add_argument("--tgt", type=pathlib.Path, required=True)
    p.add_argument("--segments", type=pathlib.Path, help="file with <source>/<segment> lines")
    p.add_argument("--sources", default="omomo,lafan1bvh,robomocap,seed")
    p.add_argument("--workers", type=int, default=32)
    p.add_argument("--override", action="store_true")
    a = p.parse_args()
    if a.segments:
        rel = [line.strip() for line in a.segments.read_text().splitlines() if line.strip()]
    else:
        rel = [f"{s}/{f.stem}" for s in a.sources.split(",") for f in sorted((a.src / s).glob("*.npz"))]
    jobs = [(a.src / f"{r}.npz", a.tgt / f"{r}.npz") for r in rel]
    jobs = [j for j in jobs if a.override or not j[1].exists()]
    print(f"{len(jobs)} segments, {a.workers} workers", flush=True)
    t0 = time.time()
    failures = []
    with mp.get_context("fork").Pool(a.workers, maxtasksperchild=50) as pool:
        for i, (name, dur, sec, err) in enumerate(pool.imap_unordered(process, jobs)):
            if err:
                failures.append((name, err))
                print(f"[FAIL] {name}\n{err}", flush=True)
            else:
                print(f"[{i + 1}/{len(jobs)}] {name} {dur:.1f} s motion, {sec:.1f} s solve", flush=True)
    print(f"done in {time.time() - t0:.0f} s, {len(failures)} failures", flush=True)


if __name__ == "__main__":
    main()
