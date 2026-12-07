"""Write one Rerun recording per showcase segment from viz/data, and one blueprint per dataset.

Run with a venv that has rerun 0.44 (the version of the viewer):
    python tools/viz_write.py
Writes viz/rrd/<dataset>/compare/<segment>.rrd and viz/rrd/<dataset>/blueprint.rbl.
"""
import json
import os
from pathlib import Path

import numpy as np
import rerun as rr
import rerun.blueprint as rrb

ROOT = Path(os.environ.get("RETARGET_CMP", ".")) / "viz"
APP = "retarget_cmp"
RATE = 30
NAMES = {"ours": "Ours", "gmr": "GMR", "hoi_retarget": "HOI-Retarget", "umr": "UMR", "mesh": "Interaction mesh"}
#: Okabe-Ito colors, one per method.
COLORS = {"ours": (0, 114, 178), "gmr": (230, 159, 0), "hoi_retarget": (204, 121, 167), "umr": (86, 180, 233), "mesh": (0, 158, 115)}
#: Capsule colors by flag: 0 none (method tint), 1 under the floor, 2 self overlap, 3 inside an object, 4 hand touching the held object.
FLAG_COLORS = {1: (255, 140, 0), 2: (240, 228, 66), 3: (220, 30, 30), 4: (0, 200, 90)}
DATASETS = {"omomo": "cmp_omomo", "robomocap": "cmp_robomocap", "lafan1bvh": "cmp_motion", "seed": "cmp_motion"}
BONES = (("pelvis", "left_hip"), ("left_hip", "left_knee"), ("left_knee", "left_foot"), ("left_foot", "left_toe"),
         ("pelvis", "right_hip"), ("right_hip", "right_knee"), ("right_knee", "right_foot"), ("right_foot", "right_toe"),
         ("pelvis", "waist"), ("waist", "chest"), ("chest", "neck"), ("neck", "head"),
         ("chest", "left_shoulder"), ("left_shoulder", "left_elbow"), ("left_elbow", "left_hand"),
         ("chest", "right_shoulder"), ("right_shoulder", "right_elbow"), ("right_elbow", "right_hand"))
PLOTS = (("floor", "Under the floor (cm)", False), ("self", "Self overlap (cm)", False), ("object", "Inside an object (cm)", True),
         ("hand", "Hand to held object (cm, below 0 = inside)", True), ("slide", "Foot slide in contact (cm/s)", False),
         ("speed", "Fastest joint (rad/s)", False), ("limb", "Limb angle error, mean (deg)", False))


def tint(color, amount=0.55):
    return tuple(int(c + (255 - c) * amount) for c in color)


def z_to(direction):
    """Return xyzw quaternions that turn +z onto each unit vector of ``direction`` (..., 3)."""
    z = np.array([0.0, 0.0, 1.0])
    cross = np.cross(z, direction)
    w = 1.0 + direction[..., 2]
    q = np.concatenate([cross, w[..., None]], axis=-1)
    flip = w < 1e-6
    q[flip] = [1.0, 0.0, 0.0, 0.0]
    return q / np.linalg.norm(q, axis=-1, keepdims=True)


def blueprint(dataset: str, methods: tuple[str, ...], objects: bool) -> rrb.Blueprint:
    views = [rrb.Spatial3DView(origin="/human", name="Human source", line_grid=rrb.LineGrid3D(visible=True),
                               eye_controls=rrb.EyeControls3D(tracking_entity="/human/track"))]
    views += [rrb.Spatial3DView(origin=f"/robots/{m}", name=NAMES[m], line_grid=rrb.LineGrid3D(visible=True),
                                eye_controls=rrb.EyeControls3D(tracking_entity=f"/robots/{m}/track")) for m in methods]
    plots = [rrb.TimeSeriesView(origin=f"/plots/{key}", name=title) for key, title, needs_objects in PLOTS if objects or not needs_objects]
    plots.append(rrb.TextDocumentView(origin="/info", name="About this segment"))
    return rrb.Blueprint(
        rrb.Vertical(rrb.Horizontal(*views), rrb.Grid(*plots, grid_columns=4), row_shares=[3, 2]),
        rrb.TimePanel(state="expanded"), collapse_panels=True,
    )


def info_text(d, methods) -> str:
    lines = [f"## {d['source']} / {d['segment']}", "", f"Shown for: **{d['reason']}**.", "",
             "Each robot is drawn as its collision capsules, the shapes the scores use.", "",
             "Ours, GMR and HOI-Retarget run with the T-pose calibration: each source's rest limbs, elbow and knee axes "
             "and standing feet are turned onto the Lite zero pose (tools/tcal.py, dataset cmp_tpose).", "",
             "| Capsule color | Meaning |", "|---|---|",
             "| method tint | no problem |", "| orange | more than 1 cm under the floor |", "| yellow | more than 1 cm into another body part |",
             "| red | more than 1 cm inside an object |", "| green | hand touching the held object (1 cm in to 2 cm off) |", "",
             "| Method | Under floor > 1 cm | Self > 1 cm | Fastest joint | Limb error |", "|---|---|---|---|---|"]
    for m in methods:
        lines.append(f"| {NAMES[m]} | {np.mean(d[f'{m}/floor'] > 1):.0%} | {np.mean(d[f'{m}/self'] > 1):.0%} | "
                     f"{d[f'{m}/speed'].max():.0f} rad/s | {np.median(d[f'{m}/limb']):.1f} deg |")
    lines += ["", f"Times start at frame {int(d['start'])} of the segment at 30 Hz."]
    return "\n".join(lines)


def log_objects(rec, path, d, meshes, pos, quat, scale, times):
    for k, (name, kind) in enumerate(zip(d["obj_names"], d["obj_types"])):
        name, kind = str(name), str(kind)
        entity = f"{path}/objects/{k}_{name}"
        if kind in meshes:
            v, f = meshes[kind]
            rr.log(entity, rr.Mesh3D(vertex_positions=v, triangle_indices=f, albedo_factor=(150, 150, 165, 255)), static=True, recording=rec)
        else:
            rr.log(entity, rr.Points3D([[0, 0, 0]], radii=0.03, colors=(150, 150, 165), labels=name), static=True, recording=rec)
        p, q, s = pos[k], quat[k], scale[k]
        ok = np.isfinite(p).all(axis=1) & np.isfinite(q).all(axis=1) & np.isfinite(s) & (s > 1e-3)
        q = np.where(ok[:, None], np.nan_to_num(q), [1.0, 0, 0, 0])
        rr.send_columns(entity, indexes=[rr.TimeColumn("time", duration=times)], recording=rec,
                        columns=rr.Transform3D.columns(translation=np.where(ok[:, None], np.nan_to_num(p), 0.0),
                                                       quaternion=q[:, [1, 2, 3, 0]],
                                                       scale=np.repeat(np.where(ok, s, 0.0)[:, None], 3, axis=1)))


def scalars(rec, entity, times, values):
    ok = np.isfinite(values)
    if ok.any():
        rr.send_columns(entity, indexes=[rr.TimeColumn("time", duration=times[ok])], columns=rr.Scalars.columns(scalars=values[ok]), recording=rec)


def write(path: Path, d, meshes, bp):
    source, segment = str(d["source"]), str(d["segment"])
    methods = tuple(str(m) for m in d["methods"])
    rec = rr.RecordingStream(APP, recording_id=f"{source}__{segment}")
    rec.save(path, default_blueprint=bp)
    bodies = [str(b) for b in d["human_bodies"]]
    human = d["human/pos"]
    frames = len(human)
    times = np.arange(frames) / RATE
    index = [rr.TimeColumn("time", duration=times)]
    rr.log("/info", rr.TextDocument(info_text(d, methods), media_type=rr.MediaType.MARKDOWN), static=True, recording=rec)
    rr.log("/", rr.ViewCoordinates.RIGHT_HAND_Z_UP, static=True, recording=rec)

    # Human source.
    strips = np.stack([np.stack([human[:, bodies.index(a)], human[:, bodies.index(b)]], axis=1) for a, b in BONES], axis=1)
    rr.log("/human/skeleton", rr.LineStrips3D.from_fields(radii=0.012, colors=(90, 90, 90)), static=True, recording=rec)
    rr.send_columns("/human/skeleton", indexes=index, recording=rec,
                    columns=rr.LineStrips3D.columns(strips=strips.reshape(-1, 2, 3)).partition([len(BONES)] * frames))
    rr.log("/human/joints", rr.Points3D.from_fields(radii=0.02, colors=(60, 60, 60)), static=True, recording=rec)
    rr.send_columns("/human/joints", indexes=index, recording=rec, columns=rr.Points3D.columns(positions=human.reshape(-1, 3)).partition([len(bodies)] * frames))
    track = human[:, bodies.index("pelvis")].copy()
    track[:, 2] = 0.6
    rr.send_columns("/human/track", indexes=index, columns=rr.Transform3D.columns(translation=track), recording=rec)
    if "human/hold" in d:
        hold = d["human/hold"].any(axis=0)  # (T, 2)
        colors = np.where(hold.reshape(-1, 1), np.array([[0, 200, 90]]), np.array([[150, 150, 150]])).astype(np.uint8)
        rr.log("/human/hand_points", rr.Points3D.from_fields(radii=0.025), static=True, recording=rec)
        rr.send_columns("/human/hand_points", indexes=index, recording=rec,
                        columns=rr.Points3D.columns(positions=d["human/hand_points"].reshape(-1, 3), colors=colors).partition([2] * frames))
        log_objects(rec, "/human", d, meshes, d["human/obj_pos"], d["human/obj_quat"], d["human/obj_scale"], times)

    # Robots as collision capsules.
    radius = d["radius"]
    geoms = len(radius)
    for m in methods:
        a, b = d[f"{m}/ends_a"].astype(np.float64), d[f"{m}/ends_b"].astype(np.float64)
        axis = b - a
        length = np.linalg.norm(axis, axis=-1)
        direction = np.where(length[..., None] > 1e-6, axis / np.maximum(length[..., None], 1e-9), [0.0, 0.0, 1.0])
        quat = z_to(direction)
        palette = np.array([tint(COLORS[m])] + [FLAG_COLORS[k] for k in (1, 2, 3, 4)], np.uint8)
        colors = palette[d[f"{m}/flags"]]
        entity = f"/robots/{m}/body"
        rr.log(entity, rr.Capsules3D(lengths=length[0].astype(np.float32), radii=radius), static=True, recording=rec)
        rr.send_columns(entity, indexes=index, recording=rec,
                        columns=rr.Capsules3D.columns(translations=a.reshape(-1, 3), quaternions=quat.reshape(-1, 4),
                                                      colors=colors.reshape(-1, 3)).partition([geoms] * frames))
        track = d[f"{m}/base_pos"].copy()
        track[:, 2] = 0.5
        rr.send_columns(f"/robots/{m}/track", indexes=index, columns=rr.Transform3D.columns(translation=track), recording=rec)
        if f"{m}/obj_pos" in d:
            log_objects(rec, f"/robots/{m}", d, meshes, d[f"{m}/obj_pos"], d[f"{m}/obj_quat"], d[f"{m}/obj_scale"], times)

        # Plots.
        series = {"floor": d[f"{m}/floor"], "self": d[f"{m}/self"], "speed": d[f"{m}/speed"], "limb": d[f"{m}/limb"],
                  "slide": np.fmin(d[f"{m}/slide"][:, 0], d[f"{m}/slide"][:, 1])}
        if f"{m}/object" in d:
            series["object"] = d[f"{m}/object"]
            series["hand"] = np.fmin(d[f"{m}/hand_signed"][:, 0], d[f"{m}/hand_signed"][:, 1])
        for key, values in series.items():
            entity = f"/plots/{key}/{m}"
            style = rr.SeriesPoints(colors=COLORS[m], names=NAMES[m], marker_sizes=1.5) if key in ("slide", "hand") else rr.SeriesLines(colors=COLORS[m], names=NAMES[m], widths=1.5)
            rr.log(entity, style, static=True, recording=rec)
            scalars(rec, entity, times, values.astype(np.float64))
    rec.flush()


def main():
    chosen = json.loads((ROOT / "data" / "chosen.json").read_text())
    for dataset in sorted(set(DATASETS.values())):
        sources = [s for s, n in DATASETS.items() if n == dataset]
        items = [(s, seg) for s, seg, _ in chosen if s in sources]
        if not items:
            continue
        sample = np.load(ROOT / "data" / f"{items[0][0]}__{items[0][1]}.npz")
        methods = tuple(str(m) for m in sample["methods"])
        bp = blueprint(dataset, methods, "obj_names" in sample)
        out = ROOT / "rrd" / dataset
        (out / "compare").mkdir(parents=True, exist_ok=True)
        bp.save(APP, out / "blueprint.rbl")
        for source, segment in items:
            d = dict(np.load(ROOT / "data" / f"{source}__{segment}.npz"))
            meshes = {}
            if "obj_types" in d:
                for kind in set(map(str, d["obj_types"])):
                    f = ROOT / "data" / "meshes" / f"{source}__{kind}.npz"
                    if f.exists():
                        mesh = np.load(f)
                        meshes[kind] = (mesh["vertices"], mesh["faces"])
            target = out / "compare" / f"{source}__{segment}.rrd"
            write(target, d, meshes, bp)
            print(dataset, target.name, f"{target.stat().st_size / 1e6:.1f} MB", flush=True)


if __name__ == "__main__":
    main()
