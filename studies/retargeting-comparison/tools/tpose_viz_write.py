"""Write the T-pose check recordings from viz/tpose: one per source, dataset ``cmp_tpose``.

Run with a venv that has rerun 0.44: python tools/tpose_viz_write.py
"""
import json
import os
from pathlib import Path

import numpy as np
import rerun as rr
import rerun.blueprint as rrb

ROOT = Path(os.environ.get("RETARGET_CMP", "."))
DATA = ROOT / "viz" / "tpose"
OUT = ROOT / "viz" / "rrd" / "cmp_tpose"
APP = "retarget_cmp"
B = ["pelvis", "left_hip", "left_knee", "left_foot", "left_toe", "right_hip", "right_knee", "right_foot", "right_toe",
     "waist", "chest", "neck", "head", "left_shoulder", "left_elbow", "left_hand", "right_shoulder", "right_elbow", "right_hand"]
BONES = (("pelvis", "left_hip"), ("left_hip", "left_knee"), ("left_knee", "left_foot"), ("left_foot", "left_toe"),
         ("pelvis", "right_hip"), ("right_hip", "right_knee"), ("right_knee", "right_foot"), ("right_foot", "right_toe"),
         ("pelvis", "waist"), ("waist", "chest"), ("chest", "neck"), ("neck", "head"),
         ("chest", "left_shoulder"), ("left_shoulder", "left_elbow"), ("left_elbow", "left_hand"),
         ("chest", "right_shoulder"), ("right_shoulder", "right_elbow"), ("right_elbow", "right_hand"))
LIMB_NAMES = {"shoulder": "upper arm", "elbow": "forearm", "hip": "thigh", "knee": "shin"}
NAMES = {"omomo": "OMOMO (SMPL-X)", "lafan1bvh": "LAFAN1", "robomocap": "RoboMoCap", "seed": "BONES-SEED (SOMA)"}
HUMAN, LITE, CALIBRATED = (230, 120, 20), (40, 40, 40), (0, 114, 178)
#: Mean rest-normalized rotation, in degrees, over the T-pose frames that the actors hold (tools/tpose_frames.py).
TPOSE_FRAMES = {
    "lafan1bvh": "5,910 frames in 62 takes: shin 12-14 (knee bent), forearm 18 (elbow bent), chest 8 and neck 17 (leaning forward), feet 8-10 (toes out).",
    "seed": "4,073 frames in 19 takes: feet 24-26 (toes out 22-24, toes up 9-10), thigh 15-17 (turned out), shin 16-17, head 10.",
    "omomo": "none: OMOMO holds no T-pose.",
    "robomocap": "none: the sessions hold no T-pose.",
}
RUN_NAMES = {"ours": "Ours", "gmr": "GMR", "hoi_retarget": "HOI-Retarget"}
SCORES = ("limb_median_deg", "limb_p90_deg", "floor_frames_over_1cm", "self_frames_over_1cm", "slide_level_p95_cm_s", "sole_level_median_cm")
SCORE_NAMES = {"limb_median_deg": "limb error, median (deg)", "limb_p90_deg": "limb error, p90 (deg)",
               "floor_frames_over_1cm": "frames > 1 cm under the floor", "self_frames_over_1cm": "frames > 1 cm self overlap",
               "slide_level_p95_cm_s": "foot slide in contact, p95 (cm/s)", "sole_level_median_cm": "sole level (cm)"}


def z_to(direction):
    z = np.array([0.0, 0.0, 1.0])
    cross = np.cross(z, direction)
    w = 1.0 + direction[..., 2]
    q = np.concatenate([cross, w[..., None]], axis=-1)
    q[w < 1e-6] = [1.0, 0.0, 0.0, 0.0]
    return q / np.linalg.norm(q, axis=-1, keepdims=True)


def log_capsules(rec, entity, ends, radii, color):
    a, b = ends[:, 0], ends[:, 1]
    axis = b - a
    length = np.linalg.norm(axis, axis=-1)
    direction = np.where(length[:, None] > 1e-6, axis / np.maximum(length[:, None], 1e-9), [0.0, 0.0, 1.0])
    rr.log(entity, rr.Capsules3D(lengths=length.astype(np.float32), radii=radii.astype(np.float32), translations=a,
                                 quaternions=z_to(direction), colors=color), static=True, recording=rec)


def log_skeleton(rec, entity, pos, color, radius):
    strips = [[pos[B.index(a)], pos[B.index(b)]] for a, b in BONES if np.isfinite(pos[B.index(a)]).all() and np.isfinite(pos[B.index(b)]).all()]
    rr.log(f"{entity}/bones", rr.LineStrips3D(strips, radii=radius, colors=color), static=True, recording=rec)
    ok = np.isfinite(pos).all(axis=1)
    rr.log(f"{entity}/joints", rr.Points3D(pos[ok], radii=radius * 1.8, colors=color), static=True, recording=rec)


HINGES = ("left_elbow_pitch", "right_elbow_pitch", "left_knee_pitch", "right_knee_pitch")


def log_axes(rec, entity, axes, centers, color):
    """Draw each axis (4, 3) as a 14 cm arrow through its center (4, 3)."""
    axes, centers = np.asarray(axes), np.asarray(centers)
    rr.log(entity, rr.Arrows3D(vectors=0.14 * axes, origins=centers - 0.07 * axes, radii=0.006, colors=color), static=True, recording=rec)


def info_text(source, info, summary):
    i = info[source]
    lines = [f"## {NAMES[source]}: T-pose against the Lite zero pose", "",
             f"Rest pose of `{i['segment']}`, scaled by our pelvis-height ratio. Left view: as our IK and GMR run now, "
             "a human in its T-pose gives the Lite zero pose (gray), so every limb keeps the angle below. "
             "Right view: with the T-pose calibration, Lite (blue) copies the human limb directions and bends about its own joint axes.", "",
             "Orange: human. Gray or blue: Lite. Arrows: elbow and knee axes, orange for the axis that the human motion shows, black or blue for the Lite joint axis in the pose drawn.", "",
             "| Limb | Human against Lite (deg) |", "|---|---|"]
    for key, deg in i["limbs_deg"].items():
        a = key.split("->")[0]
        side, joint = a.split("_")
        lines.append(f"| {side} {LIMB_NAMES[joint]} | {deg:.1f} |")
    lines += ["", "| Joint axis | Human against Lite, before (deg) | after (deg) |", "|---|---|---|"]
    for j, (before, after) in i["hinge_deg"].items():
        lines.append(f"| {j.replace('_pitch', '').replace('_', ' ')} | {before:.1f} | {after:.1f} |")
    tilt = {s: np.linalg.norm(v) for s, v in i["foot_tilt_deg"].items()}
    lines += ["", f"Foot tilt while the human stands flat: left {tilt['left']:.1f} deg, right {tilt['right']:.1f} deg "
              "(0 if the rest foot is flat).", "", f"Actor T-pose frames: {TPOSE_FRAMES[source]}", ""]
    if source in summary.get("ours", {}):
        n = summary["ours"][source]["segments"]
        runs = [r for r in ("ours", "gmr", "hoi_retarget") if source in summary.get(r, {})]
        lines += [f"### Scores on all {n} test segments", "",
                  "| | " + " | ".join(f"{RUN_NAMES[r]} | {RUN_NAMES[r]}, calibrated" for r in runs) + " |",
                  "|---|" + "---|---|" * len(runs)]
        for k in SCORES:
            vals = [summary[m][source].get(k) for r in runs for m in (r, f"{r}_tcal")]
            fmt = (lambda v: f"{100 * v:.1f} %") if k.endswith("over_1cm") else (lambda v: f"{v:.1f}")
            lines.append(f"| {SCORE_NAMES[k]} | " + " | ".join("-" if v is None else fmt(v) for v in vals) + " |")
    return "\n".join(lines)


def main():
    info = json.loads((DATA / "info.json").read_text())
    summary = json.loads((ROOT / "summary_6.json").read_text())
    camera = rrb.EyeControls3D(position=(2.0, 1.2, 1.0), look_target=(0.0, 0.0, 0.55), eye_up=(0.0, 0.0, 1.0))
    bp = rrb.Blueprint(
        rrb.Vertical(
            rrb.Horizontal(
                rrb.Spatial3DView(origin="/now", name="As run now: source T-pose on the Lite zero pose", eye_controls=camera,
                                  line_grid=rrb.LineGrid3D(visible=True)),
                rrb.Spatial3DView(origin="/calibrated", name="With the T-pose calibration", eye_controls=camera,
                                  line_grid=rrb.LineGrid3D(visible=True)),
            ),
            rrb.TextDocumentView(origin="/info", name="Numbers"),
            row_shares=[3, 2],
        ),
        collapse_panels=True,
    )
    (OUT / "tpose").mkdir(parents=True, exist_ok=True)
    bp.save(APP, OUT / "blueprint.rbl")
    for source in ("omomo", "lafan1bvh", "robomocap", "seed"):
        d = dict(np.load(DATA / f"{source}.npz"))
        target = OUT / "tpose" / f"{source}.rrd"
        rec = rr.RecordingStream(APP, recording_id=f"tpose__{source}")
        rec.save(target, default_blueprint=bp)
        rr.log("/", rr.ViewCoordinates.RIGHT_HAND_Z_UP, static=True, recording=rec)
        rr.log("/info", rr.TextDocument(info_text(source, info, summary), media_type=rr.MediaType.MARKDOWN), static=True, recording=rec)
        human, lite = d["human"], d["lite_joints"]
        for view in ("now", "calibrated"):
            log_skeleton(rec, f"/{view}/human", human, HUMAN, 0.008)
        log_capsules(rec, "/now/lite_body", d["before_ends"], d["radii"], (170, 170, 170, 110))
        log_skeleton(rec, "/now/lite_skeleton", lite, LITE, 0.006)
        human_axes = [d[f"axis_human/{j}"] for j in HINGES]
        human_centers = [human[B.index(j.removesuffix("_pitch"))] for j in HINGES]
        log_axes(rec, "/now/lite_axes", [d[f"before_axis/{j}"] for j in HINGES], [d[f"before_anchor/{j}"] for j in HINGES], LITE)
        log_axes(rec, "/now/human_axes", human_axes, human_centers, HUMAN)
        log_axes(rec, "/calibrated/human_axes", human_axes, human_centers, HUMAN)
        labels, points = [], []
        for key, deg in info[source]["limbs_deg"].items():
            a, b = key.split("->")
            points.append(0.5 * (human[B.index(a)] + human[B.index(b)]))
            labels.append(f"{deg:.0f} deg")
        rr.log("/now/limb_angles", rr.Points3D(points, radii=0.004, colors=HUMAN, labels=labels, show_labels=True), static=True, recording=rec)
        log_capsules(rec, "/calibrated/lite_body", d["after_ends"], d["radii"], (*CALIBRATED, 120))
        log_skeleton(rec, "/calibrated/goal_skeleton", d["fixed_joints"], CALIBRATED, 0.006)
        log_axes(rec, "/calibrated/lite_axes", [d[f"after_axis/{j}"] for j in HINGES], [d[f"after_anchor/{j}"] for j in HINGES], CALIBRATED)
        rec.flush()
        print(target, f"{target.stat().st_size / 1e3:.0f} kB")


if __name__ == "__main__":
    main()
