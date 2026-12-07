"""Convert the takes of a source into a Rerun dataset: one segment per take, one recording per layer.

By default the step writes the base and human layers of each segment, and the span table of the
human layers (``spans.py``). ``--layers`` adds the retargeted, s0 and viz layers, which the
current IK makes. ``layers.py`` defines the layers, ``s0.py`` the System 0 fields,
``sources/labels.py`` the labels of each source, and ``feasibility.py`` the motion filter of
SuperMimic. A segment that the filter drops is still converted: its ``drop_reason`` property
names the check that it fails, and a trainer leaves it out. The dataset is a directory, and its
name is the source name in the properties of every recording:

    uv run convert --source lafan1bvh --out motion_rrd/lafan1 --workers 64
    uv run convert --source seed --out motion_rrd/seed --workers 120
    uv run convert --source robomocap --out motion_rrd/robomocap --workers 120
    uv run convert --source omomo --out motion_rrd/omomo --workers 120
    uv run convert --source lafan1bvh --out /tmp/try --segment 'walk1_subject1' --layers base human retargeted s0 viz

A source with objects also writes its objects into the layers, repaired in the human layer
(``sources/object_repair.py``), and the mesh of each object type into ``assets/objects.rrd``. The
retarget of such a source runs in the scaled room of its capture.

A segment whose layers exist and whose spans the span table holds is skipped, so a run that
stopped can run again. ``--keep`` adds the robot layers to a dataset and leaves its base and human
layers as they are:

    uv run convert --source lafan1bvh --out motion_rrd/lafan1 --layers retargeted s0 viz --keep

The segments that fail go to ``failed.txt``, with their errors.
"""

import hashlib
import os
import re
from multiprocessing import get_context
from pathlib import Path
from typing import Literal, NamedTuple

import numpy as np
import tyro
from rerun.mjcf import MjcfTree
from tqdm import tqdm

from ..feasibility import drop_reason, feasibility
from ..kinematics import resample_poses, world_poses
from ..layers import (
    HUMAN,
    layer_path,
    open_layer,
    robot_tree,
    room_objects,
    write_asset,
    write_base,
    write_blueprint,
    write_bodies,
    write_filled,
    write_hold,
    write_object_asset,
    write_objects,
    write_retargeted,
    write_s0,
    write_viz,
    write_viz_objects,
)
from ..retargeting import Models, hold_weights, load_models, retarget_loaded
from ..retargeting.ik.human import calibrate
from ..robots import body_joint_names, description_commit
from ..s0 import MIN_HEIGHT, key_body_offsets, s0_fields
from ..sources import SOURCES, clips
from ..sources.human import HUMAN_BODIES, HUMAN_PARENTS, HumanClip
from ..sources.labels import LABELS, Labels
from ..sources.object_repair import repair_objects
from ..sources.robomocap import Objects
from ..spans import human_spans, jumps_per_min, read_spans, write_spans
from ..store import FPS

#: The version of the layer format, which every recording holds. Version 2 adds the motion filter.
#: Version 3 scales BONES-SEED with its toes on the floor in the T-pose. Version 4 adds the
#: objects and the room of a source with objects, and the ``scale`` and ``source_jumps_per_min``
#: properties. The ``clip`` property is gone: the segment ID names the segment. Version 5 writes
#: the base and human layers on their own, with the facts of the retarget in a ``retargeting``
#: property group, fills NaN frames between valid frames, repairs the objects in the human layer,
#: and writes the span table.
VERSION: int = 5

#: m. The command range of the pelvis height of System 0 ends here (spec §4.3).
MAX_HEIGHT: float = 0.8

#: The number of segments that a worker converts before a new process replaces it. Rerun keeps
#: two threads alive for every recording that it opened, and a segment opens up to five.
WORKER_SEGMENTS: int = 32

LAYERS: tuple[str, ...] = ("base", HUMAN, "retargeted", "s0", "viz")
ROBOT_LAYERS: tuple[str, ...] = ("retargeted", "s0", "viz")

#: The number of converted segments after which the parent writes the span table again, so that
#: a run that stops keeps the spans of the segments that it wrote.
SPAN_FLUSH: int = 2000

#: The bones of the stick figure, as pairs of indexes into :data:`HUMAN_BODIES`.
STICK_BONES: list[tuple[int, int]] = [
    (HUMAN_BODIES.index(parent), HUMAN_BODIES.index(body)) for body, parent in HUMAN_PARENTS.items()
]


class Job(NamedTuple):
    source: str
    path: Path
    segment: str
    out: Path
    layers: tuple[str, ...]
    val: float
    test: float
    method: str
    keep: bool


def segment_id(source: str, path: Path) -> str:
    """Return the segment ID of a take: its name in the source, or its file name.

    Every run of characters other than letters and digits becomes ``_``. The ID is also the
    recording ID of each layer of the segment.
    """
    name_segment = SOURCES[source].name_segment
    return re.sub(r"[^A-Za-z0-9]+", "_", name_segment(path) if name_segment else path.stem).strip("_")


def split_of(group: str, val: float, test: float) -> str:
    """Return ``train``, ``val`` or ``test`` for a group, from a hash of its key.

    The hash is fixed, so a group keeps its split from run to run, and only the fractions
    ``val`` and ``test`` move the boundaries.
    """
    unit = int.from_bytes(hashlib.sha256(group.encode()).digest()[:8], "big") / 2**64
    return "test" if unit < test else "val" if unit < test + val else "train"


_STATE: tuple[Models, MjcfTree, str] | None = None


def _worker_convert(job: Job) -> tuple[str, str | None, list[dict]]:
    """Convert one segment, and return its ID, its error or None, and its span rows.

    One bad take among thousands must not stop the rest, so the parent lists every error.
    """
    try:
        return job.segment, None, convert_segment(job)
    except Exception as error:  # noqa: BLE001 -- the parent lists every failed segment
        return job.segment, f"{job.path}: {type(error).__name__}: {error}", []


def convert_segment(job: Job) -> list[dict]:
    """Write the layers of the segment of one take, and return the span rows of its human layer."""
    source = SOURCES[job.source]
    loaded = source.load(job.path)
    objects = source.load_objects(job.path) if source.load_objects else None
    repaired = None if objects is None else repair_objects(objects, loaded)
    labels = LABELS[job.source](job.path)
    frames = len(loaded.pos)
    motion = {
        "source": job.out.name,
        "duration_s": (frames - 1) / loaded.fps,
        "source_rate_hz": loaded.fps,
        "split": labels.split or split_of(labels.group, job.val, job.test),
        "license": source.license_id,
        **({"objects": 0 if objects is None else len(objects.names)} if source.load_objects else {}),
        "source_jumps_per_min": jumps_per_min(loaded.quat, loaded.fps),
        "filled_s": 0.0 if loaded.filled is None else float(loaded.filled.sum() / loaded.fps),
        **labels.flags,
        "version": VERSION,
    }

    if not (job.keep and all(layer_path(job.out, layer, job.segment).exists() for layer in ("base", HUMAN))):
        write_source_layers(job, loaded, objects, repaired, labels, motion)
    if any(layer in job.layers for layer in ROBOT_LAYERS):
        write_robot_layers(job, loaded, repaired, labels, motion)
    return human_spans(job.segment, loaded, repaired, labels.trials)


def write_source_layers(
    job: Job, loaded: HumanClip, objects: Objects | None, repaired: Objects | None, labels: Labels, motion: dict
) -> None:
    """Write the base and human layers of a segment."""
    base = SOURCES[job.source].read_base(job.path)
    # The loader drops NaN frames at the start of a take, so the base layer starts where the
    # first whole frame is.
    broken = np.any([np.isnan(channel.reshape(len(channel), -1)).any(axis=1) for channel in base.channels.values()], axis=0)
    first = int(np.argmax(~broken))
    with open_layer(job.out, "base", job.segment, {"motion": motion}) as stream:
        write_base(stream, base, first, len(loaded.pos), labels.text)
        if objects is not None:
            write_objects(stream, "base", objects, loaded.fps, {})
    with open_layer(job.out, HUMAN, job.segment, {"motion": motion}) as stream:
        write_bodies(stream, HUMAN, loaded.source_bodies, list(loaded.source_parents), loaded.source_pos, loaded.source_quat, loaded.fps)
        if loaded.filled is not None:
            write_filled(stream, loaded.filled, loaded.fps)
        if repaired is not None:
            write_objects(stream, HUMAN, repaired, loaded.fps, {})


def write_robot_layers(job: Job, loaded: HumanClip, objects: Objects | None, labels: Labels, motion: dict) -> None:
    """Retarget a take with the current IK, and write the retargeted, s0 and viz layers of its segment.

    A worker compiles the models at its first segment, inside the guard of
    :func:`_worker_convert`: an error in a Pool initializer kills the worker, and the Pool starts
    a new one forever.
    """
    global _STATE
    if _STATE is None:
        _STATE = (load_models(), robot_tree(), description_commit())
    models, tree, commit = _STATE
    holding = None
    if SOURCES[job.source].load_objects:
        holding = np.zeros((len(loaded.pos), 2), dtype=bool)
        if objects is not None:
            holding = np.stack([(objects.held_by & bit).any(axis=0) for bit in (1, 2)], axis=1)
    retargeted = retarget_loaded(models, job.source, loaded, holding, objects, job.method)

    base_pos, base_quat = retargeted.goal_pos[:, 0], retargeted.goal_quat[:, 0]
    joints = body_joint_names(models.lite)
    body = np.asarray([models.joint_names.index(name) for name in joints])
    fields = s0_fields(models.lite, models.joint_addrs, retargeted.joint_pos, base_pos, base_quat, body, FPS)
    reached_pos, reached_quat = world_poses(
        models.lite, models.joint_addrs, retargeted.joint_pos, base_pos, base_quat, retargeted.goal_links
    )
    dot = np.abs(np.sum(reached_quat[:, 1:] * retargeted.goal_quat, axis=-1))
    goal_errors = np.concatenate([
        np.linalg.norm(reached_pos[:, 1:] - retargeted.goal_pos, axis=-1),
        2.0 * np.arccos(np.clip(dot, 0.0, 1.0)),
    ], axis=1)

    height = fields.velocity_labels[:, 3]
    measured = feasibility(fields.lowest, fields.soles, base_pos, base_quat, fields.root_velocity, FPS)
    properties = {"motion": motion, "retargeting": {
        "method": job.method,
        "scale": retargeted.scale,
        **retargeted.metrics,
        **measured,
        "drop_reason": drop_reason(labels.flags["keyword_ok"], measured),
        "height_in_range": bool(((height >= MIN_HEIGHT) & (height <= MAX_HEIGHT)).all()),
        "description_hash": commit,
    }}

    room = None if objects is None else room_objects(objects, retargeted.scale, retargeted.lift, loaded.fps, len(retargeted.joint_pos))
    if "retargeted" in job.layers:
        with open_layer(job.out, "retargeted", job.segment, properties) as stream:
            write_retargeted(
                stream, joints, base_pos, base_quat, retargeted.joint_pos[:, body], retargeted.goal_links,
                retargeted.goal_sources, retargeted.goal_pos, retargeted.goal_quat, goal_errors, FPS,
            )
            if holding is not None:
                write_hold(stream, hold_weights(holding, loaded.fps, len(retargeted.joint_pos)))
            if room is not None:
                write_objects(stream, "retargeted", room, FPS, {"scale": retargeted.scale, "lift_m": retargeted.lift})
    if "s0" in job.layers:
        with open_layer(job.out, "s0", job.segment, properties) as stream:
            write_s0(stream, joints, base_pos, base_quat, retargeted.joint_pos[:, body], fields, key_body_offsets(models.lite), FPS)
    if "viz" in job.layers:
        # The IK scales the source about the world origin and moves it to plant the feet, so the
        # source drifts away from the robot. The stick figure takes the same scale, with its
        # pelvis on the robot root.
        stick, _ = resample_poses(loaded.pos, loaded.quat, loaded.fps, FPS)
        pelvis = stick[:, HUMAN_BODIES.index("pelvis"), None]
        stick = base_pos[:, None] + calibrate(models.lite, loaded.rest).scale * (stick - pelvis)
        with open_layer(job.out, "viz", job.segment, properties) as stream:
            write_viz(
                stream, tree, joints, retargeted.joint_pos[:, body], base_pos, base_quat, stick, STICK_BONES,
                fields.soles, fields.masks[:, 2:], FPS,
            )
            if room is not None:
                write_viz_objects(stream, room, FPS)


def convert(
    source: str = "lafan1bvh",
    out: Path = Path("motion_rrd/lafan1"),
    segment: str | None = None,
    layers: tuple[str, ...] = ("base", HUMAN),
    workers: int = 1,
    val: float = 0.05,
    test: float = 0.05,
    method: Literal["ik", "mesh"] = "mesh",
    keep: bool = False,
) -> None:
    """Convert the takes of a source into the segments of the dataset at ``out``.

    Args:
        source: The key of the source in ``sources.SOURCES``. ``sources/labels.py`` must label it.
        out: The dataset directory. Its name is the source name in the properties.
        segment: A regex. Convert only the takes whose path below the source directory matches it.
        layers: The layers to write. The base and human layers are always written.
        workers: The number of processes that convert segments in parallel. ``-1`` uses every core.
        val: The fraction of groups in the validation split.
        test: The fraction of groups in the test split.
        method: The retargeter of the robot layers: ``mesh`` (interaction mesh with rotation
            goals) or ``ik`` (rotation-copy IK).
        keep: Keep the base and human layers of a segment that has both, and write only its
            other layers. Use it to add the robot layers to a dataset.
    """
    if source not in LABELS:
        raise SystemExit(f"Cannot convert {source!r}: sources/labels.py labels only {sorted(LABELS)}.")
    if unknown := set(layers) - set(LAYERS):
        raise SystemExit(f"Unknown layers {sorted(unknown)}. Expected some of {LAYERS}.")
    layers = tuple(layer for layer in LAYERS if layer in {"base", HUMAN, *layers})
    if workers == -1:
        workers = os.cpu_count() or 1
    paths = clips(source, segment)
    names = [segment_id(source, path) for path in paths]
    if len(set(names)) != len(names):
        raise SystemExit(f"Two takes of {source} get one segment ID.")
    span_path = out / "spans" / "human.parquet"
    rows = read_spans(span_path)
    spanned = {row["rerun_segment_id"] for row in rows}
    jobs = [
        Job(source, path, name, out, layers, val, test, method, keep)
        for path, name in zip(paths, names, strict=True)
        if name not in spanned or not all(layer_path(out, layer, name).exists() for layer in layers)
    ]
    print(f"{len(paths)} segments of {source}: {len(paths) - len(jobs)} done before, {len(jobs)} to convert into {out}")
    redo = {job.segment for job in jobs}
    previous: dict[str, list[dict]] = {}
    for row in rows:
        if row["rerun_segment_id"] in redo:
            previous.setdefault(row["rerun_segment_id"], []).append(row)
    rows = [row for row in rows if row["rerun_segment_id"] not in redo]
    if SOURCES[source].object_meshes:
        write_object_asset(out, SOURCES[source].object_meshes())
    if any(layer in layers for layer in ROBOT_LAYERS):
        write_asset(out)
        write_blueprint(out)

    failed = []
    with get_context("spawn").Pool(workers, maxtasksperchild=WORKER_SEGMENTS) as pool:
        for done, (segment_name, error, segment_rows) in enumerate(
            tqdm(pool.imap_unordered(_worker_convert, jobs), total=len(jobs), unit="segment"), start=1
        ):
            if error is not None:
                failed.append(error)
                # A layer goes in place only when it is complete, so the layers of an earlier run
                # are still whole, and keep their spans.
                segment_rows = previous.get(segment_name, [])
            rows += segment_rows
            if done % SPAN_FLUSH == 0:
                write_spans(span_path, rows)
    write_spans(span_path, rows)
    (out / "failed.txt").write_text("".join(f"{error}\n" for error in failed))
    print(f"{len(jobs) - len(failed)} segments converted, {len(failed)} failed (listed in {out / 'failed.txt'})")


def main() -> None:
    """Run :func:`convert` with the options on the command line."""
    tyro.cli(convert)
