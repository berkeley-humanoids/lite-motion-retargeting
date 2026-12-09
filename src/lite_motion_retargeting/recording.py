"""Rerun recordings of a dataset: one recording per segment and layer.

A dataset is a directory with one folder per layer, `<layer>/<segment>.rrd`, one span table per layer that has
spans, `spans/<layer>.parquet`, the shared assets in `assets/`, and the viewer layout `blueprint.rbl`.

Arrays in Python use wxyz quaternions. The recordings store xyzw, as Rerun does.
"""

from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pyarrow as pa
import rerun as rr
import rerun.chunk as rc

APPLICATION_ID = "lite-motion-dataset"
LAYERS = ("base", "human", "retargeted", "s0", "viz")
TIMELINES = ("time", "robot_time", "step")


def recording_path(dataset: Path, layer: str, segment: str) -> Path:
  return dataset / layer / f"{segment}.rrd"


@contextmanager
def open_recording(
  dataset: Path, layer: str, segment: str, properties: dict[str, dict]
) -> Iterator[rr.RecordingStream]:
  """Open the recording of one layer of a segment, with its properties, one group per key.

  The file goes in place only when it is complete, so a stopped run leaves no file that looks whole.
  """
  path = recording_path(dataset, layer, segment)
  path.parent.mkdir(parents=True, exist_ok=True)
  part = path.with_name(f"{path.name}.part")
  with rr.RecordingStream(APPLICATION_ID, recording_id=segment) as stream:
    stream.save(str(part))
    stream.send_recording_name(segment)
    for group, values in properties.items():
      # AnyValues drops an empty string unless the process logged a non-empty one under that name before.
      # A one-element list keeps it.
      stream.send_property(
        group, rr.AnyValues(**{key: [value] if isinstance(value, str) else value for key, value in values.items()})
      )
    yield stream
  part.replace(path)


def timelines(
  time: np.ndarray, robot_time: np.ndarray | None = None, step: np.ndarray | None = None
) -> list[rr.TimeColumn]:
  """Return the timelines of rows at `time` (source seconds), `robot_time` (robot seconds) and `step` (50 Hz index)."""
  columns = [rr.TimeColumn("time", duration=time)]
  if robot_time is not None:
    columns.append(rr.TimeColumn("robot_time", duration=robot_time))
  if step is not None:
    columns.append(rr.TimeColumn("step", sequence=step))
  return columns


def xyzw(quat: np.ndarray) -> np.ndarray:
  return np.ascontiguousarray(quat[..., [1, 2, 3, 0]], dtype=np.float32)


def send_poses(
  stream: rr.RecordingStream, entity: str, indexes: list[rr.TimeColumn], pos: np.ndarray, quat: np.ndarray
) -> None:
  """Send (T, B, 3) positions and (T, B, 4) wxyz rotations as InstancePoses3D, one row of B poses per frame."""
  columns = rr.InstancePoses3D.columns(
    translations=pos.reshape(-1, 3).astype(np.float32), quaternions=xyzw(quat).reshape(-1, 4)
  )
  stream.send_columns(entity, indexes=indexes, columns=columns.partition([pos.shape[1]] * len(pos)))


def send_root(
  stream: rr.RecordingStream, entity: str, indexes: list[rr.TimeColumn], pos: np.ndarray, quat: np.ndarray
) -> None:
  """Send a (T, 3) position and (T, 4) wxyz rotation as Transform3D, with no frame names."""
  stream.send_columns(
    entity, indexes=indexes, columns=rr.Transform3D.columns(translation=pos.astype(np.float32), quaternion=xyzw(quat))
  )


def send_scalars(
  stream: rr.RecordingStream, entity: str, indexes: list[rr.TimeColumn], values: np.ndarray, names: list[str]
) -> None:
  """Send (T, N) values as Scalars, one row of N values per frame, and name each series."""
  stream.log(entity, rr.SeriesLines(names=names), static=True)
  columns = rr.Scalars.columns(scalars=values.astype(np.float64).reshape(-1))
  stream.send_columns(entity, indexes=indexes, columns=columns.partition([values.shape[1]] * len(values)))


def send_values(
  stream: rr.RecordingStream, entity: str, indexes: list[rr.TimeColumn], name: str, values: np.ndarray
) -> None:
  """Send (T, N) float32 values as one AnyValues component, one row of N values per frame."""
  values = values.reshape(len(values), -1).astype(np.float32)
  columns = rr.AnyValues.columns(**{name: values.reshape(-1)})
  stream.send_columns(entity, indexes=indexes, columns=columns.partition([values.shape[1]] * len(values)))


@dataclass
class Recording:
  """What a recording holds, by entity path and by component.

  `static[entity][name]` is a numpy array, or a list for strings. A component of a series is a (rows, N) array, or a
  list of one value per row if the rows hold different counts. A series also holds its timelines: `time` and
  `robot_time` in seconds, `step` as an index.
  """

  properties: dict[str, dict]
  static: dict[str, dict]
  series: dict[str, dict]


def _cell(values: pa.Array) -> np.ndarray | list:
  while (
    pa.types.is_list(values.type) or pa.types.is_fixed_size_list(values.type) or pa.types.is_large_list(values.type)
  ):
    values = values.flatten()
  return (
    values.to_pylist()
    if pa.types.is_string(values.type) or pa.types.is_large_string(values.type)
    else values.to_numpy(zero_copy_only=False)
  )


def _rows(column: pa.Array) -> np.ndarray | list:
  """Return a component column as a (rows, N) array, or as one array per row if the rows hold different counts."""
  cells = _cell(column)
  counts = pa.compute.list_value_length(column).fill_null(0).to_numpy(zero_copy_only=False)
  if isinstance(cells, list):
    return [cells[a:b] for a, b in zip(np.r_[0, np.cumsum(counts)[:-1]], np.cumsum(counts))]
  if (counts == counts[0]).all():
    return cells.reshape(len(counts), -1)
  width = len(cells) // max(int(counts.sum()), 1)
  return np.split(cells, np.cumsum(counts * width)[:-1])


def read_recording(path: Path) -> Recording:
  properties, static, parts = {}, {}, {}
  for chunk in rc.RrdReader(path).stream():
    batch = chunk.to_record_batch()
    names = [name for name in batch.schema.names if not name.startswith("rerun.")]
    entity = chunk.entity_path
    if entity.startswith("/__properties/"):
      properties[entity.removeprefix("/__properties/")] = {name: _cell(batch.column(name)[0].values) for name in names}
    elif chunk.is_static:
      static.setdefault(entity, {}).update({name.split(":")[-1]: _cell(batch.column(name)[0].values) for name in names})
    else:
      part = {}
      for name in names:
        column = batch.column(name)
        if name in TIMELINES:
          values = column.cast(pa.int64()).to_numpy()
          part[name] = values if name == "step" else values / 1e9
        else:
          part[name.split(":")[-1]] = _rows(column)
      parts.setdefault(entity, []).append(part)
  series = {}
  for entity, chunks in parts.items():
    order = np.argsort(np.concatenate([part["time"] for part in chunks]), kind="stable")
    series[entity] = {}
    for name in chunks[0]:
      if all(isinstance(part[name], np.ndarray) for part in chunks):
        series[entity][name] = np.concatenate([part[name] for part in chunks])[order]
      else:
        rows = [row for part in chunks for row in part[name]]
        series[entity][name] = [rows[index] for index in order]
  return Recording(properties, static, series)
