"""The base and human layers of a segment: write them from a take, and read the human layer back.

The base layer holds the take as its source publishes it, on `time`. The human layer holds the take in the world of
the dataset, on `time`: every body of the source skeleton with its jumps filled, the filled frames, and the repaired
objects. It
holds nothing that depends on a robot, so the retargeting reads only this layer.
"""

import hashlib
from pathlib import Path

import numpy as np
import pyarrow as pa
import rerun as rr
import rerun.chunk as rc

from .human import Base, Human, Labels, Objects
from .recording import Recording, send_poses, send_scalars, send_values, timelines

# Fractions of groups in the validation and test splits, for a source that gives no split.
VAL = 0.05
TEST = 0.05


def split_of(group: str) -> str:
  """Return `train`, `val` or `test` for a group, from a fixed hash of its key."""
  unit = int.from_bytes(hashlib.sha256(group.encode()).digest()[:8], "big") / 2**64
  return "test" if unit < TEST else "val" if unit < TEST + VAL else "train"


def motion_properties(
  source: str, human: Human, objects: Objects | None, labels: Labels, source_jumps_per_min: float
) -> dict:
  """Return the `motion` properties of a segment, which every layer carries.

  Args:
    source: The source name.
    human: The human of the human layer, after the jump fill.
    objects: The repaired objects, if any.
    labels: The labels of the take.
    source_jumps_per_min: How many times per minute a body of the source jumps, before the fill.
  """
  frames = len(human.pos)
  return {
    "source": source,
    "skeleton": human.skeleton,
    "source_rate_hz": float(human.fps),
    "frames": frames,
    "duration_s": (frames - 1) / human.fps,
    "split": labels.split or split_of(labels.group),
    "filled_s": float(human.filled.sum() / human.fps),
    "source_jumps_per_min": source_jumps_per_min,
    **({} if objects is None else {"objects": len(objects.names)}),
    **labels.flags,
    **labels.properties,
  }


def write_base(stream: rr.RecordingStream, base: Base, text: list[tuple[float, str]]) -> None:
  """Write the static facts of the take, each channel as one float32 component of `/base/channels`, and the text."""
  stream.log("/base/info", rr.AnyValues(**base.info), static=True)
  frames = len(next(iter(base.channels.values())))
  indexes = timelines(np.arange(frames) / base.fps)
  for name, channel in base.channels.items():
    send_values(stream, "/base/channels", indexes, name, channel)
  starts, texts = zip(*text)
  stream.send_columns(
    "/base/text",
    indexes=timelines(np.asarray(starts, dtype=np.float64)),
    columns=rr.TextDocument.columns(text=list(texts)),
  )


def write_human(stream: rr.RecordingStream, human: Human, objects: Objects | None) -> None:
  """Write the bodies, the filled frames and the repaired objects of a take."""
  stream.log("/human/info", rr.AnyValues(body_names=human.names, parents=human.parents.astype(np.int32)), static=True)
  rest = rr.InstancePoses3D(
    translations=human.rest_pos.astype(np.float32), quaternions=human.rest_quat[:, [1, 2, 3, 0]].astype(np.float32)
  )
  stream.log("/human/rest", rest, static=True)
  indexes = timelines(np.arange(len(human.pos)) / human.fps)
  send_poses(stream, "/human/poses", indexes, human.pos, human.quat)
  send_scalars(stream, "/human/filled", indexes, human.filled[:, None], ["filled"])
  if objects is None:
    return
  info = {
    "names": objects.names,
    "types": objects.types,
    "box_centers_m": objects.box_center.reshape(-1),
    "box_sizes_m": objects.box_size.reshape(-1),
    "markers_per_object": objects.markers.shape[2],
  }
  if objects.scale is not None:
    info["scales"] = objects.scale
  stream.log("/human/objects/info", rr.AnyValues(**info), static=True)
  # A pose that the repair could not fill is NaN. A zero quaternion stands for it, because Rerun drops a NaN one.
  send_poses(
    stream,
    "/human/objects/poses",
    indexes,
    np.swapaxes(objects.pos, 0, 1),
    np.nan_to_num(np.swapaxes(objects.quat, 0, 1)),
  )
  for name in ("valid", "held_by", "state"):
    send_scalars(stream, f"/human/objects/{name}", indexes, getattr(objects, name).T, objects.names)
  if objects.markers.shape[2]:
    send_values(stream, "/human/objects/markers", indexes, "positions_m", np.swapaxes(objects.markers, 0, 1))


def read_text(path: Path) -> list[tuple[float, str]]:
  """Return the task text of a base-layer recording as (start in s, text) pairs."""
  for chunk in rc.RrdReader(path).stream():
    if chunk.entity_path == "/base/text":
      batch = chunk.to_record_batch()
      starts = batch.column("time").cast(pa.int64()).to_numpy() / 1e9
      texts = [row[0] for row in batch.column("TextDocument:text").to_pylist()]
      return sorted(zip(starts.tolist(), texts))
  return []


def read_human(recording: Recording) -> tuple[Human, Objects | None]:
  """Return the human and the repaired objects of a human-layer recording."""
  info, rest, poses = recording.static["/human/info"], recording.static["/human/rest"], recording.series["/human/poses"]
  frames, count = len(poses["time"]), len(info["body_names"])
  human = Human(
    skeleton=recording.properties["motion"]["skeleton"][0],
    names=info["body_names"],
    parents=info["parents"].astype(np.int64),
    rest_pos=rest["translations"].reshape(-1, 3).astype(np.float64),
    rest_quat=rest["quaternions"].reshape(-1, 4)[:, [3, 0, 1, 2]].astype(np.float64),
    fps=float(recording.properties["motion"]["source_rate_hz"][0]),
    pos=poses["translations"].reshape(frames, count, 3).astype(np.float64),
    quat=poses["quaternions"].reshape(frames, count, 4)[..., [3, 0, 1, 2]].astype(np.float64),
    filled=recording.series["/human/filled"]["scalars"][:, 0] > 0.5,
  )
  if "/human/objects/info" not in recording.static:
    return human, None
  info = recording.static["/human/objects/info"]
  objects = recording.series["/human/objects/poses"]
  number = len(info["names"])
  quat = objects["quaternions"].reshape(frames, number, 4)[..., [3, 0, 1, 2]].astype(np.float64)
  quat[np.linalg.norm(quat, axis=-1) < 0.5] = np.nan
  per_frame = {name: recording.series[f"/human/objects/{name}"]["scalars"].T for name in ("valid", "held_by", "state")}
  markers = info["markers_per_object"][0]
  return human, Objects(
    names=info["names"],
    types=info["types"],
    pos=np.swapaxes(objects["translations"].reshape(frames, number, 3), 0, 1).astype(np.float64),
    quat=np.swapaxes(quat, 0, 1),
    valid=per_frame["valid"] > 0.5,
    held_by=per_frame["held_by"].astype(np.uint8),
    box_center=info["box_centers_m"].reshape(-1, 3),
    box_size=info["box_sizes_m"].reshape(-1, 3),
    markers=(
      np.swapaxes(recording.series["/human/objects/markers"]["positions_m"].reshape(frames, number, -1, 3), 0, 1)
      if markers
      else np.full((number, frames, 0, 3), np.nan)
    ),
    scale=info.get("scales"),
    state=per_frame["state"].astype(np.uint8),
  )
