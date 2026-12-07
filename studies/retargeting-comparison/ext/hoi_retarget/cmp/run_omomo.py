"""Run HOI-Retarget on the OMOMO comparison inputs for Lite Pro and write the comparison format.

Each clip goes through ``hoi_retarget.cli.process_file`` (Stage 1 GMR IK with object scaling,
Stage 2 windowed contact NLP, default ``ProjectionConfig``), with two hooks:
  - ``source_data._extract_source_data`` reads the OMOMO ``.npz`` (``omomo_npz``) instead of an
    InterMimic ``.pt``, with contact labels by InterAct's rule; if the input has ``tcal_D``
    (retarget_cmp ``tcal_inputs``), it applies the T-pose calibration to the SMPL-X joint rotations;
  - ``source_data.GeneralMotionRetargeting`` uses the clip's human scale table (the GMR Lite Pro
    rule, ``make_lite_pro.scale_table``) instead of the 1.66 + 0.1 beta_0 height ratio.
The object is the OMOMO mesh scaled by the clip's median source scale (the top part for the mop
and the vacuum), staged with ``sample_points.npy`` like ``hoi-retarget-stage-object``.

Run: python cmp/run_omomo.py --src <inputs> --tgt <outputs/hoi_retarget> [--segments f] [--workers n]
"""

import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[_v] = "1"
os.environ.setdefault("MUJOCO_GL", "egl")

import argparse
import json
import multiprocessing as mp
import pathlib
import pickle
import shutil
import sys
import time
import traceback
from dataclasses import replace

import numpy as np
import torch
import trimesh
from scipy.spatial.transform import Rotation as R

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / "gmr" / "scripts"))

from make_lite_pro import LINKS, HEAD, R_C, robot_zero, scale_table  # noqa: E402
from omomo_npz import interact_contacts, source_dict  # noqa: E402

from hoi_retarget.cli import build_parser, process_file  # noqa: E402
from hoi_retarget.config import ProjectionConfig  # noqa: E402
from hoi_retarget.datasets.object_assets import urdf_text  # noqa: E402
from hoi_retarget.gmr.motion_retarget import GeneralMotionRetargeting  # noqa: E402
from hoi_retarget.gmr.params import ROBOT_URDF_DICT, ROBOT_XML_DICT  # noqa: E402
from hoi_retarget.gmr.utils.smpl import get_smplx_data_offline_fast, load_smplx_data  # noqa: E402
from hoi_retarget.optimization.window import PinocchioMotionProjectorWindow  # noqa: E402
from hoi_retarget.paths import BODY_MODEL_ROOT  # noqa: E402
from hoi_retarget.retargeting import source_data  # noqa: E402
from hoi_retarget.retargeting.object_model import get_object_motion_defaults  # noqa: E402
from hoi_retarget.robots import activate_robot  # noqa: E402

ROBOT = "lite_pro"
MESHES = json.loads((pathlib.Path(os.environ.get("RETARGET_CMP", ".")) / "meshes.json").read_text())["omomo"]
HUMAN19_TO_SMPLX = {row[1]: row[2] for row in list(LINKS.values()) + [HEAD]}
#: Comparison body -> the SMPL-X joint at the same place (checked by retarget_cmp tools/hoi_map_check.py).
BODY_TO_SMPLX = {side + b: side + j for side in ("left_", "right_") for b, j in (
    ("hip", "hip"), ("knee", "knee"), ("foot", "ankle"), ("toe", "foot"),
    ("shoulder", "shoulder"), ("elbow", "elbow"), ("hand", "wrist"))} | {
    "pelvis": "pelvis", "waist": "spine1", "chest": "spine3", "neck": "neck", "head": "head"}
N_SAMPLE = 1024  # hoi-retarget-stage-object's point count
CLIP = {}  # the clip being solved, read by the hooks


def stage(obj_type: str, scale: float, root: pathlib.Path) -> pathlib.Path:
    """URDF, scaled mesh and sample points of an OMOMO object, laid out as ``stage_object`` does."""
    name = f"{obj_type}_s{scale:.5f}"
    urdf = root / f"{name}.urdf"
    if urdf.exists():
        return urdf
    obj_dir = root / "objects" / name
    obj_dir.mkdir(parents=True, exist_ok=True)
    mesh = trimesh.load(MESHES[obj_type], force="mesh", process=False)
    mesh.apply_scale(scale)
    mesh.export(obj_dir / f"{name}.obj")
    pts, _ = trimesh.sample.sample_surface(mesh, N_SAMPLE, seed=0)
    np.save(obj_dir / "sample_points.npy", np.asarray(pts, np.float64))
    urdf.write_text(urdf_text(name))
    return urdf


def calibrate_tpose(frames, inp):
    """Apply the T-pose calibration of retarget_cmp tools/tcal.py to the SMPL-X joint rotations.

    The comparison rotation q becomes q D^-1 (``tcal_D`` per body). An SMPL-X joint rotation is q R_C,
    so it becomes q_smplx R_C^-1 D^-1 R_C. The palm landmarks keep the wrist rotation.
    """
    fix = {BODY_TO_SMPLX[str(b)]: R_C.inv() * R.from_quat(d, scalar_first=True).inv() * R_C
           for b, d in zip(inp["bodies"], inp["tcal_D"])}
    for side in ("left", "right"):
        fix[f"{side}_palm"] = fix[f"{side}_wrist"]
    for frame in frames:
        for joint, f in fix.items():
            pos, quat = frame[joint]
            frame[joint] = (pos, (R.from_quat(quat, scalar_first=True) * f).as_quat(scalar_first=True))
    return frames


def extract(input_path, gender, tgt_fps, min_object_height, object_model_path=None):
    """``_extract_source_data`` for an OMOMO comparison input (same keys and steps)."""
    inp = np.load(input_path)
    src = np.load(str(inp["source_path"]))
    smplx_data = source_dict(src)
    body_model, smplx_output, actual_human_height, obj_data = load_smplx_data(smplx_data, BODY_MODEL_ROOT)
    t0 = time.time()
    parts = [
        dict(mesh=MESHES[str(t)], pos=inp["obj_pos"][i], quat=inp["obj_quat"][i], scale=inp["obj_scale"][i])
        for i, t in enumerate(inp["obj_types"])
    ]
    contact_obj, contact_human = interact_contacts(
        smplx_output.vertices.detach().numpy(), body_model.lbs_weights.numpy(), parts
    )
    CLIP["label_seconds"] = time.time() - t0
    obj_data["contact"] = contact_obj
    smplx_frames, aligned_fps, object_frames = get_smplx_data_offline_fast(
        smplx_data, body_model, smplx_output, tgt_fps=tgt_fps, object_data=obj_data
    )
    if "tcal_D" in inp.files:
        smplx_frames = calibrate_tpose(smplx_frames, inp)
    object_pos = np.asarray([f[0] for f in object_frames], dtype=np.float32)
    object_rot = np.asarray([f[1] for f in object_frames], dtype=np.float32)
    object_contact = np.asarray([f[2] for f in object_frames], dtype=np.float32).reshape(-1, 1)
    # OMOMO's object pose is in the SMPL-X world already: no InterMimic (pelvis - transl) shift.
    CLIP["pelvis_check_m"] = float(
        np.abs(np.array([f["pelvis"][0] for f in smplx_frames]) - inp["pos"][: len(smplx_frames), 0]).max()
    )
    return (
        {
            "smplx_frames": smplx_frames,
            "fps": float(aligned_fps),
            "actual_human_height": actual_human_height,
            "object_pos": object_pos,
            "object_rot": object_rot,
            "object_contact": object_contact,
            "object_ground_contact": (object_pos[:, 2:3] <= min_object_height).astype(np.int8),
            "contact_human": contact_human,
        },
        "omomo_npz_gmr",
    )


class TableGMR(GeneralMotionRetargeting):
    """GMR with the clip's human scale table (ratio 1)."""

    def __init__(self, *args, **kwargs):
        kwargs["actual_human_height"] = None
        super().__init__(*args, **kwargs)
        self.human_scale_table = dict(CLIP["table"])


source_data._extract_source_data = extract
source_data.GeneralMotionRetargeting = TableGMR

CFG = None
PROJECTOR = None
ROBOT_POS = None
PELVIS_HEIGHT = None


def init_worker(log_dir):
    global CFG, PROJECTOR, ROBOT_POS, PELVIS_HEIGHT
    torch.set_num_threads(1)
    log = open(log_dir / f"worker_{os.getpid()}.log", "a", buffering=1)
    os.dup2(log.fileno(), 1)
    os.dup2(log.fileno(), 2)
    sys.stdout = sys.stderr = log
    activate_robot(ROBOT)
    args = build_parser().parse_args(["--robot", ROBOT, "--no-record_video", "--mode", "contact"])
    args.urdf_path = str(ROBOT_URDF_DICT[ROBOT])
    CFG = ProjectionConfig.from_args(args)
    defaults = get_object_motion_defaults("none.urdf")
    PROJECTOR = PinocchioMotionProjectorWindow(
        cfg=CFG, min_object_height=defaults["min_object_height"], contact_links=defaults["contact_links"]
    )
    ROBOT_POS, _, PELVIS_HEIGHT = robot_zero(pathlib.Path(ROBOT_XML_DICT[ROBOT]).read_text())


def convert(md: dict, inp, table: dict, seconds: float, work: pathlib.Path) -> dict:
    joint_names = list(md["dof_names"])
    q = np.asarray(md["dof_pos"], dtype=np.float64)
    fingers = [i for i, n in enumerate(joint_names) if "finger" in n]
    finger_max = float(np.abs(q[:, fingers]).max())
    q[:, fingers] = 0.0  # the comparison keeps the 40 finger joints at 0; Stage 2 moves them by < 1e-3 rad
    g = float(md["object_scale"])
    p0, r0 = np.asarray(md["object_pos"], np.float64), R.from_quat(np.asarray(md["object_rot"]), scalar_first=True)
    in_p0, in_r0 = inp["obj_pos"][0].astype(np.float64), R.from_quat(inp["obj_quat"][0], scalar_first=True)
    obj_pos, obj_quat = [p0], [r0.as_quat(scalar_first=True)]
    for i in range(1, len(inp["obj_types"])):  # bottom part: rigidly with the top, per frame, geometry x g
        rel_p = in_r0.inv().apply(inp["obj_pos"][i] - in_p0)
        rel_r = in_r0.inv() * R.from_quat(inp["obj_quat"][i], scalar_first=True)
        obj_pos.append(p0 + g * r0.apply(rel_p))
        obj_quat.append((r0 * rel_r).as_quat(scalar_first=True))
    flags = md.get("per_link_contact_flags")
    status = [w["status"] for w in PROJECTOR.window_status]
    return dict(
        fps=np.float64(md["fps"]),
        time_offset_s=np.float64(0.0),
        base_pos=np.asarray(md["root_pos"], np.float64),
        base_quat=np.asarray(md["root_rot"], np.float64),
        joint_names=np.array(joint_names),
        joint_pos=q,
        obj_pos=np.stack(obj_pos),
        obj_quat=np.stack(obj_quat),
        # The geometry HOI solved with: the clip's median source scale (as staged) times the robot-fit scale.
        obj_scale=np.repeat(g * np.median(inp["obj_scale"].astype(np.float64), axis=1, keepdims=True), len(q), axis=1),
        world_scale=np.float64(table["pelvis"]),
        world_offset=np.zeros(3),
        seconds=np.float64(seconds),
        device=np.array("cpu"),
        notes=np.array(json.dumps(dict(
            object_geom_scale=g,
            human_scale_table=table,
            contact_link_names=list(md.get("contact_link_names", [])),
            contact_frames_per_link=None if flags is None else np.asarray(flags).sum(axis=0).tolist(),
            object_contact_frames=int(np.asarray(md["object_contact_sequence"]).sum()),
            foot_stance_frames=np.asarray(md.get("robot_foot_ground_contact_flags", np.zeros((0, 2)))).sum(axis=0).tolist(),
            windows=len(status),
            windows_failed=sum(s != "solved" for s in status),
            label_seconds=CLIP.get("label_seconds"),
            pelvis_vs_input_max_m=CLIP.get("pelvis_check_m"),
            finger_max_abs_before_zeroing=finger_max,
            ground_rule="Stage 1 re-plants the lowest SMPL-X toe target at z = 0.02 m every frame",
        ))),
    )


def process(job):
    in_path, out_path, urdf, work = job
    try:
        inp = np.load(in_path)
        table = scale_table(inp["rest"], ROBOT_POS, PELVIS_HEIGHT)
        CLIP.clear()
        CLIP["table"] = {HUMAN19_TO_SMPLX[k]: v for k, v in table.items()}
        PROJECTOR.cfg = replace(CFG, object_model_path=str(urdf))
        PROJECTOR.object_model_path = str(urdf)
        # Upstream per-object fallback (unused: sample_points.npy gives the per-frame floor).
        obj_type = str(inp["obj_types"][0]).removesuffix("_top")
        PROJECTOR.min_object_height = get_object_motion_defaults(f"{obj_type}.urdf")["min_object_height"]
        src = np.load(str(inp["source_path"]))
        print(f"=== {in_path}", flush=True)
        t0 = time.time()
        process_file(
            projector=PROJECTOR, in_path=str(in_path), out_dir=str(work), robot=ROBOT, gender=str(src["gender"]),
            tgt_fps=30, device="cpu", record_video=False, object_model_path=str(urdf),
        )
        seconds = time.time() - t0 - CLIP["label_seconds"]
        with open(work / "contact_window.pkl", "rb") as f:
            md = pickle.load(f)
        out = convert(md, inp, CLIP["table"], seconds, work)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(out_path.with_suffix(".tmp.npz"), **out)
        os.replace(out_path.with_suffix(".tmp.npz"), out_path)
        return in_path.name, len(inp["pos"]) / float(inp["fps"]), seconds, None
    except Exception:
        return in_path.name, 0.0, 0.0, traceback.format_exc()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--src", type=pathlib.Path, required=True)
    p.add_argument("--tgt", type=pathlib.Path, required=True)
    p.add_argument("--segments", type=pathlib.Path)
    p.add_argument("--workers", type=int, default=32)
    p.add_argument("--override", action="store_true")
    a = p.parse_args()
    names = (
        [line.split("/")[-1] for line in a.segments.read_text().split() if line]
        if a.segments else sorted(f.stem for f in (a.src / "omomo").glob("*.npz"))
    )
    stage_root, work_root, log_dir = a.tgt / "_objects", a.tgt / "_work", a.tgt / "_logs"
    for d in (stage_root, work_root, log_dir):
        d.mkdir(parents=True, exist_ok=True)
    jobs = []
    for n in names:
        out = a.tgt / "omomo" / f"{n}.npz"
        if out.exists() and not a.override:
            continue
        inp = np.load(a.src / "omomo" / f"{n}.npz")
        urdf = stage(str(inp["obj_types"][0]), float(np.median(inp["obj_scale"][0])), stage_root)
        jobs.append((a.src / "omomo" / f"{n}.npz", out, urdf, work_root / n))
    jobs.sort(key=lambda j: -j[0].stat().st_size)  # long clips first
    print(f"{len(jobs)} segments, {a.workers} workers", flush=True)
    t0 = time.time()
    failures = 0
    with mp.get_context("fork").Pool(a.workers, initializer=init_worker, initargs=(log_dir,)) as pool:
        for i, (name, dur, sec, err) in enumerate(pool.imap_unordered(process, jobs)):
            if err:
                failures += 1
                print(f"[FAIL] {name}\n{err}", flush=True)
            else:
                print(f"[{i + 1}/{len(jobs)}] {name} {dur:.1f} s motion, {sec:.1f} s solve", flush=True)
    print(f"done in {time.time() - t0:.0f} s, {failures} failures", flush=True)


if __name__ == "__main__":
    main()
