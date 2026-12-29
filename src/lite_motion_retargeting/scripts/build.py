import json
import os
import traceback
from collections.abc import Iterator
from dataclasses import dataclass, field
from functools import cache
from multiprocessing import get_context
from pathlib import Path
from typing import Annotated

import numpy as np
import tyro

from ..human import Take
from ..layers import motion_properties, read_human, read_text, write_base, write_human
from ..objects import repair_objects
from ..recording import ROBOT_LAYER, open_recording, read_recording, recording_path
from ..retarget import (
  Solution,
  joint_names,
  load_robot,
  read_robot,
  retargeting_properties,
  solve_span,
  span_rows,
  write_robot,
)
from ..s0 import FPS, Kinematics, drop_reason, feasibility, span_fields, write_s0
from ..sources import SOURCES
from ..spans import fill_jumps, human_spans, jumps_per_min, kept_spans, read_spans, write_spans
from ..viz import (
  dataset_meshes,
  robot_tree,
  write_assets,
  write_audio,
  write_blueprint,
  write_camera,
  write_camera_blueprint,
  write_viz,
)

SOURCE_LAYERS = ("base", "human")
ROBOT_LAYERS = (ROBOT_LAYER, "s0", "viz", "camera", "audio")
WORKER_SEGMENTS = 32


@dataclass
class Build:
  dataset: Annotated[str, tyro.conf.arg(help="The registered source name.")]
  out: Annotated[Path, tyro.conf.arg(help="The dataset folder.")]
  root: Annotated[Path | None, tyro.conf.arg(help="The source folder. Default: `.cache/<dataset>`.")] = None
  layers: Annotated[tuple[str, ...], tyro.conf.arg(help="The layers to build.")] = SOURCE_LAYERS + ROBOT_LAYERS
  segments: Annotated[tuple[str, ...], tyro.conf.arg(help="Build only these segments.")] = ()
  limit: Annotated[int, tyro.conf.arg(help="Build only the first `limit` segments, in name order. 0 builds all.")] = 0
  workers: Annotated[int, tyro.conf.arg(help="Worker processes.")] = 8
  threads: Annotated[
    int | None, tyro.conf.arg(help="Solver threads per worker. By default share available CPUs, up to 16 per worker.")
  ] = None


@dataclass
class Job:
  dataset: str
  segment: str
  path: Path | None
  root: Path | None
  out: Path
  layers: tuple[str, ...]
  kept: list[tuple[float, float]] = field(default_factory=list)


def source_layers(job: Job) -> list[dict]:
  source = SOURCES[job.dataset]
  take: Take = source.read_take(job.path, job.root)
  human = fill_jumps(take.human)
  objects = None if take.objects is None else repair_objects(take.objects, human)
  properties = {"motion": motion_properties(job.dataset, human, objects, take.labels, jumps_per_min(take.human))}
  if "base" in job.layers:
    with open_recording(job.out, "base", job.segment, properties) as stream:
      write_base(stream, take.base, take.labels.text)
  if "human" in job.layers:
    with open_recording(job.out, "human", job.segment, properties) as stream:
      write_human(stream, human, objects)
  return human_spans(job.segment, human, take.labels)


@cache
def robot_state():
  robot = load_robot()
  return robot, joint_names(robot), Kinematics(robot.model_path), robot_tree()


def camera_layer(job: Job, solutions: list[Solution], duration: float, properties: dict[str, dict]) -> None:
  source, time_scale = SOURCES[job.dataset], solutions[0].time_scale
  if job.root is None or not hasattr(source, "read_camera"):
    return
  time = np.arange(np.floor(time_scale * duration * FPS + 1e-9) + 1) / FPS / time_scale
  camera = source.read_camera(job.root, job.segment, time)
  if camera is None:
    return
  with open_recording(job.out, "camera", job.segment, properties) as stream:
    write_camera(stream, solutions, time, camera)


def audio_layer(job: Job, solutions: list[Solution], properties: dict[str, dict]) -> None:
  source = SOURCES[job.dataset]
  if job.root is None or not hasattr(source, "read_audio"):
    return
  audio = source.read_audio(job.root, job.segment)
  if audio is None:
    return
  with open_recording(job.out, "audio", job.segment, properties) as stream:
    write_audio(stream, solutions, audio)


def robot_layers(job: Job) -> list[dict]:
  robot, names, kinematics, tree = robot_state()
  recording = read_recording(recording_path(job.out, "human", job.segment))
  human, objects = read_human(recording)
  motion = recording.properties["motion"]
  meshes = dataset_meshes(job.out)
  solved = getattr(SOURCES[job.dataset], "SOLVED_OBJECTS", meshes.keys())
  if ROBOT_LAYER in job.layers:
    carried = {kind: mesh for kind, mesh in meshes.items() if kind in solved}
    solutions = [solve_span(human, objects, start, end, job.dataset, robot, carried) for start, end in job.kept]
    retargeting = retargeting_properties(solutions)
  else:
    solved_before = read_recording(recording_path(job.out, ROBOT_LAYER, job.segment))
    _, solutions = read_robot(solved_before)
    # Another version of omniroto can be installed now than the one that solved the take.
    retargeting = solved_before.properties["retargeting"]
  properties = {"motion": motion, "retargeting": retargeting}
  if ROBOT_LAYER in job.layers:
    with open_recording(job.out, ROBOT_LAYER, job.segment, properties) as stream:
      write_robot(stream, names, solutions)
  spans = [span_fields(solution, kinematics) for solution in solutions]
  if "s0" in job.layers:
    measured = feasibility(spans)
    reason = drop_reason(bool(motion["keyword_ok"][0]), measured)
    retargeting = {**properties["retargeting"], **measured, "drop_reason": reason}
    with open_recording(job.out, "s0", job.segment, {"motion": motion, "retargeting": retargeting}) as stream:
      write_s0(stream, names, spans)
  if "viz" in job.layers:
    with open_recording(job.out, "viz", job.segment, properties) as stream:
      text = read_text(recording_path(job.out, "base", job.segment))
      write_viz(stream, tree, names, solutions, spans, human, objects, text, meshes, meshes.keys() - solved)
  if "camera" in job.layers:
    camera_layer(job, solutions, (len(human.pos) - 1) / human.fps, properties)
  if "audio" in job.layers:
    audio_layer(job, solutions, properties)
  return span_rows(job.segment, solutions)


def run(job: Job) -> tuple[str, str | None, list[dict]]:
  try:
    rows = source_layers(job) if job.path is not None else robot_layers(job)
    return job.segment, None, rows
  except Exception:
    return job.segment, traceback.format_exc(limit=4), []


def _configure_worker(threads: int) -> None:
  os.environ["ROTO_THREADS"] = str(threads)


def _results(jobs: list[Job], workers: int, threads: int | None) -> Iterator[tuple[str, str | None, list[dict]]]:
  if not jobs:
    return
  workers = min(workers, len(jobs))
  if threads is None:
    threads = max(1, min(16, (os.process_cpu_count() or 1) // workers))
  if len(jobs) == 1:
    previous = os.environ.get("ROTO_THREADS")
    try:
      _configure_worker(threads)
      result = run(jobs[0])
    finally:
      if previous is None:
        os.environ.pop("ROTO_THREADS", None)
      else:
        os.environ["ROTO_THREADS"] = previous
    yield result
    return
  context = get_context("spawn")
  with context.Pool(workers, _configure_worker, (threads,), maxtasksperchild=WORKER_SEGMENTS) as pool:
    yield from pool.imap_unordered(run, jobs)


def run_all(jobs: list[Job], workers: int, label: str, out: Path, threads: int | None = None) -> list[dict]:
  rows, failed = [], []
  for done, (segment, error, segment_rows) in enumerate(_results(jobs, workers, threads), start=1):
    rows += segment_rows
    if error:
      failed.append(f"{segment}\n{error}")
    if done % 100 == 0 or done == len(jobs):
      print(f"{label}: {done}/{len(jobs)} segments, {len(failed)} failed", flush=True)
  if failed:
    with (out / "failed.txt").open("a") as file:
      file.write("\n".join(failed) + "\n")
  return rows


def merge_spans(path: Path, rows: list[dict]) -> None:
  if not rows:
    return
  segments = {row["rerun_segment_id"] for row in rows}
  write_spans(path, [row for row in read_spans(path) if row["rerun_segment_id"] not in segments] + rows)


def build(options: Build) -> None:
  source = SOURCES[options.dataset]
  root = options.root or Path(".cache") / options.dataset
  out = options.out
  out.mkdir(parents=True, exist_ok=True)
  if options.workers < 1 or (options.threads is not None and options.threads < 1):
    raise ValueError("workers and threads must be positive")

  selected = set(options.segments) or None
  layers = set(options.layers)
  human_table = out / "spans" / "human.parquet"
  if layers.intersection(SOURCE_LAYERS):
    paths = {source.segment_name(path): path for path in source.takes(root)}
    names = sorted(paths.keys() & selected if selected else paths)[: options.limit or None]
    write_assets(out, source.object_meshes(root) if hasattr(source, "object_meshes") else {})
    jobs = [Job(options.dataset, name, paths[name], root, out, options.layers) for name in names]
    rows = run_all(jobs, options.workers, "source layers", out)
    if "human" in layers:
      merge_spans(human_table, rows)
      selected = {row["rerun_segment_id"] for row in rows}

  if layers.intersection(ROBOT_LAYERS):
    kept = kept_spans(read_spans(human_table))
    candidates = kept.keys() & selected if selected is not None else kept
    names = sorted(name for name in candidates if recording_path(out, "human", name).exists())[: options.limit or None]
    jobs = [Job(options.dataset, name, None, root, out, options.layers, kept[name]) for name in names]
    rows = run_all(jobs, options.workers, "robot layers", out, options.threads)
    if ROBOT_LAYER in options.layers:
      merge_spans(out / "spans" / f"{ROBOT_LAYER}.parquet", rows)
    write_blueprint(out)
    if (out / "camera").exists():
      write_camera_blueprint(out)
  summary = {
    "dataset": options.dataset,
    "layers": list(options.layers),
    "segments": len(list((out / "human").glob("*.rrd"))) if (out / "human").exists() else 0,
  }
  print(json.dumps(summary), flush=True)


def main() -> None:
  np.seterr(all="ignore")
  build(tyro.cli(Build))
