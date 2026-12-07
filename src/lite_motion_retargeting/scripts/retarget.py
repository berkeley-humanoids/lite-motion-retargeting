import os
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import tyro
from tqdm import tqdm

from .. import DATASET_ROOT
from ..hub import hub_dataset_of
from ..retargeting import Clip, Models, load_models, retarget_clip
from ..robots import lite_urdf_path
from ..sources import clips, motion_name
from ..store import (
    FPS,
    write_asset,
    write_base_layer,
    write_blueprint,
    write_robot_layer,
)

# Clips per worker before a new process replaces it. Rerun 0.38 keeps two threads alive per
# recording, and a worker that wrote about 1,200 motions could not start a thread.
WORKER_CLIPS: int = 100


def write_motion(
    models: Models, name: str, clip: Clip, urdf: Path, geometry: bool, out: Path
) -> list[Path]:
    return [
        write_base_layer(
            out, name, clip.source_fps, clip.source_joint_names,
            clip.source_joint_pos, clip.source_bodies, clip.source_pos, clip.source_quat,
        ),
        write_robot_layer(
            out, name, urdf, FPS, models.joint_names, clip.joint_pos,
            clip.goal_links, clip.goal_sources, clip.goal_pos, clip.goal_quat, geometry,
            clip.metrics, clip.active_joints,
        ),
    ]


_MODELS: Models | None = None


def _worker_init() -> None:
    global _MODELS
    _MODELS = load_models()


def _worker_retarget(job: tuple[str, Path, str, Path, bool, Path]) -> tuple[list[Path], dict[str, float], str | None]:
    # Write in the worker. Each motion has its own files, and a short clip takes longer to
    # write than to retarget.
    assert _MODELS is not None
    source, path, name, urdf, geometry, out = job
    try:
        clip = retarget_clip(_MODELS, source, path)
        written = write_motion(_MODELS, name, clip, urdf, geometry, out)
    except Exception as error:  # noqa: BLE001 -- the parent lists every failed clip
        return [], {}, f"{path}: {type(error).__name__}: {error}"
    return written, clip.metrics, None


def print_metrics(rows: list[dict[str, float]]) -> None:
    print(f"\nMetrics, mean over {len(rows)} clips, without the clips where a metric is NaN:")
    width = max(map(len, rows[0]))
    for key in rows[0]:
        print(f"  {key:<{width}s} {np.nanmean([row[key] for row in rows]):8.2f}")


def retarget(
    source: str = "lafan1",
    clip: str | None = None,
    workers: int = 1,
    validate_only: bool = False,
    out: Path = DATASET_ROOT,
) -> None:
    """Retarget the clips of a source to Lite, and write the two layers of each motion.

    Args:
        source: Key of the source in ``sources.SOURCES``.
        clip: Regex. Retarget only the clips whose path below the clip directory matches it,
            such as ``CMU/07/07_01_poses_120_jpos``.
        workers: Number of parallel processes. ``-1`` uses every core.
        validate_only: Retarget only the first matching clip, print its metrics, and write nothing.
        out: The store to write.
    """
    if workers == -1:
        workers = os.cpu_count() or 1
    paths = clips(source, clip)
    names = [motion_name(source, path) for path in paths]
    print(f"{len(paths)} clips of {source}, resampled to {FPS} Hz")

    if validate_only:
        result = retarget_clip(load_models(), source, paths[0])
        print(f"\nClip: {paths[0].name} ({result.joint_pos.shape[0]} frames at {FPS} Hz, "
              f"from {result.source_fps} Hz)")
        print_metrics([result.metrics])
        return

    urdf = lite_urdf_path()
    blueprint = write_blueprint(out, urdf)
    asset = write_asset(out, urdf)
    written = [blueprint, asset]
    # The web viewer of a Hub card cannot load the asset, so each motion carries its own geometry.
    dataset = hub_dataset_of(source)
    geometry = dataset is not None and dataset.geometry

    jobs = [(source, path, name, urdf, geometry, out) for path, name in zip(paths, names, strict=True)]
    failed, metrics = [], []
    # Use spawn, not fork. The parent runs threads, and a forked child can inherit a held lock.
    # In CPython 3.13, ProcessPoolExecutor stops replacing workers at their task limit when
    # many jobs wait, so use multiprocessing.Pool.
    with get_context("spawn").Pool(workers, _worker_init, maxtasksperchild=WORKER_CLIPS) as pool:
        results = pool.imap(_worker_retarget, jobs)
        for files, clip_metrics, error in tqdm(results, total=len(jobs), desc=f"Clips (workers={workers})", unit="clip"):
            written += files
            if error is not None:
                failed.append(error)
            else:
                metrics.append(clip_metrics)
    if failed:
        print(f"\n{len(failed)} of {len(jobs)} clips failed and were skipped:")
        for error in failed:
            print(f"  {error}")

    if metrics:
        print_metrics(metrics)
    total_mb = sum(path.stat().st_size for path in written) / 1e6
    print(f"\nWrote {len(names) - len(failed)} motions as {len(written)} files "
          f"({total_mb:.1f} MB) under {out}")
    # Put the blueprint last. Blueprints do not merge, and the last one loaded wins.
    print(f"  view: uv run rerun {out}/*/{names[0]}.rrd --asset {asset} {blueprint}")


def main() -> None:
    tyro.cli(retarget)
