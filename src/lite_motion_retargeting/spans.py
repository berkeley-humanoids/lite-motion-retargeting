"""Span tables: the time spans of the segments of a dataset, one table per layer.

A Rerun span table has one row per span: `rerun_segment_id`, `rerun_span_id`, and the inclusive bounds `time:start`
and `time:end` on the `time` timeline, the source seconds of the segment. A catalog server registers the file as a
span table of the dataset (`rerun.experimental.spans.SpanTable`).

`spans/human.parquet` holds the spans of the human layer, with three more columns: `kind` (kept, dropped or trial),
`reason` (why a dropped span is dropped) and `text` (the task of a trial). Kept spans are the stretches between dropped
spans. The robot layers hold only kept spans of MIN_KEPT or more. The dropped spans:

- filled: the reader filled more than SHORT_GAP in a row, because the source had no pose there, or a pose that flipped.
- jump: a body turns faster than SOURCE_JUMP from one frame to the next, mostly a solve that flips and stays flipped.
- reset: between two annotated trials (RoboMoCap).
- object_lost: for more than SHORT_GAP, the tracker lost an object and the hands do not explain its move.

`spans/retargeted.parquet` holds one row per span that omniroto solved, with its solver facts and QA record.
"""

from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from .human import Human, Labels, Objects, quat_multiply, runs
from .objects import LOST

# s. A reader fills a gap up to this long, and the object repair blends a lost pose up to this long, without a dropped
# span. Over 0.5 s, a world blend of a lost object misses the track by 1.6 cm (median) in the RoboMoCap test.
SHORT_GAP = 0.5
# rad/s. A body that turns faster than this from one source frame to the next jumps.
SOURCE_JUMP = 30.0
# s. The robot layers hold only kept spans of this length or more.
MIN_KEPT = 2.0
BOUNDS = ("time:start", "time:end")


def jump_frames(quat: np.ndarray, fps: float) -> np.ndarray:
  """Return the (T,) frames at either end of a jump of a body of (T, B, 4) wxyz rotations."""
  step = quat_multiply(quat[1:], quat[:-1] * np.array([1.0, -1.0, -1.0, -1.0]))
  turn = 2.0 * np.arccos(np.abs(step[..., 0]).clip(0.0, 1.0))
  jump = (turn * fps > SOURCE_JUMP).any(axis=1)
  return np.r_[jump, False] | np.r_[False, jump]


def jumps_per_min(human: Human) -> float:
  """Return how many times per minute a body of the human starts to jump."""
  return len(runs(jump_frames(human.quat, human.fps))) / (len(human.quat) / human.fps / 60.0)


def _longer(mask: np.ndarray, frames: int) -> np.ndarray:
  out = np.zeros_like(mask)
  for a, b in runs(mask):
    if b - a > frames:
      out[a:b] = True
  return out


def human_spans(segment: str, human: Human, objects: Objects | None, labels: Labels) -> list[dict]:
  """Return the span rows of the human layer of a segment. `objects` holds the repaired objects."""
  frames = len(human.pos)
  short = round(SHORT_GAP * human.fps)
  times = np.arange(frames) / human.fps
  dropped = {"jump": jump_frames(human.quat, human.fps), "filled": _longer(human.filled, short)}
  if labels.trials:
    dropped["reset"] = ~np.any([(times >= start) & (times <= end) for start, end, _ in labels.trials], axis=0)
  if objects is not None:
    # An object that the tracker never saw does not drop the segment.
    seen = (objects.state != LOST).any(axis=1)
    dropped["object_lost"] = _longer((objects.state[seen] == LOST).any(axis=0), short)

  spans = [("dropped", reason, "", a, b) for reason, mask in dropped.items() for a, b in runs(mask)]
  spans += [("kept", "", "", a, b) for a, b in runs(~np.any(list(dropped.values()), axis=0))]
  spans += [
    ("trial", "", text, int(np.ceil(start * human.fps)), min(int(end * human.fps) + 1, frames))
    for start, end, text in labels.trials
  ]
  rows = []
  for index, (kind, reason, text, a, b) in enumerate(sorted(spans, key=lambda span: (span[3], span[0]))):
    if b > a:
      rows.append(
        {
          "rerun_segment_id": segment,
          "rerun_span_id": f"{segment}/{index}",
          "time:start": a / human.fps,
          "time:end": (b - 1) / human.fps,
          "kind": kind,
          "reason": reason,
          "text": text,
        }
      )
  return rows


def kept_spans(rows: list[dict]) -> dict[str, list[tuple[float, float]]]:
  """Return the kept spans of MIN_KEPT or more of each segment, as (start, end) source seconds."""
  kept = {}
  for row in rows:
    if row["kind"] == "kept" and row["time:end"] - row["time:start"] >= MIN_KEPT:
      kept.setdefault(row["rerun_segment_id"], []).append((row["time:start"], row["time:end"]))
  return kept


def read_spans(path: Path) -> list[dict]:
  """Return the rows of a span table file with its bounds in seconds, or no rows if there is no file."""
  if not path.exists():
    return []
  table = pq.read_table(path)
  for name in BOUNDS:
    table = table.set_column(
      table.schema.get_field_index(name), name, pa.compute.divide(table[name].cast(pa.int64()).cast(pa.float64()), 1e9)
    )
  return table.to_pylist()


def write_spans(path: Path, rows: list[dict]) -> None:
  """Write span rows, with bounds in seconds, to a span table file sorted by segment and start."""
  path.parent.mkdir(parents=True, exist_ok=True)
  rows = sorted(rows, key=lambda row: (row["rerun_segment_id"], row["time:start"]))
  table = pa.Table.from_pylist([{**row, **{name: round(row[name] * 1e9) for name in BOUNDS}} for row in rows])
  for name in BOUNDS:
    table = table.set_column(table.schema.get_field_index(name), name, table[name].cast(pa.duration("ns")))
  part = path.with_name(f"{path.name}.part")
  pq.write_table(table, part)
  part.replace(path)
