"""Span tables: the time spans of the segments of a dataset, one table per layer.

A Rerun span table has one row per span: `rerun_segment_id`, `rerun_span_id`, and the inclusive bounds `time:start`
and `time:end` on the `time` timeline, the source seconds of the segment. A catalog server registers the file as a
span table of the dataset (`rerun.experimental.spans.SpanTable`).

`spans/human.parquet` holds the spans of the human layer, with three more columns: `kind` (kept, dropped or trial),
`reason` (why a dropped span is dropped) and `text` (the task of a trial). Kept spans are the stretches between dropped
spans. The robot layers hold only kept spans of MIN_KEPT or more. The dropped spans:

- filled: more than SHORT_GAP in a row is filled, because the source had no pose there, or a pose that jumped.
- jump: a body turns faster than SOURCE_JUMP from one frame to the next, at a jump that the fill could not remove.
- reset: between two annotated trials (RoboMoCap).
- object_lost: for more than SHORT_GAP, the tracker lost an object and the hands do not explain its move.

`spans/lite_pro.parquet` holds one row per span that omniroto solved, with its solver facts and QA record.

Before the spans, `fill_jumps` removes the jumps of the source from the human layer.
"""

from dataclasses import replace
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from scipy.spatial.transform import Rotation, Slerp

from .human import Human, Labels, Objects, matrices, quat_multiply, runs
from .objects import LOST

# s. A reader fills a gap up to this long, and the object repair blends a lost pose up to this long, without a dropped
# span. Over 0.5 s, a world blend of a lost object misses the track by 1.6 cm (median) in the RoboMoCap test.
SHORT_GAP = 0.5
# rad/s. A body that turns faster than this from one source frame to the next jumps.
SOURCE_JUMP = 30.0
# rad/s. A filled turn is at most this fast, so that it is not a jump.
FILL_SPEED = 0.8 * SOURCE_JUMP
# The fill runs again on its result, up to this many times in all, for a jump that a fill leaves at its ends.
FILL_PASSES = 3
# s. The robot layers hold only kept spans of this length or more.
MIN_KEPT = 2.0
BOUNDS = ("time:start", "time:end")


def turn_speeds(quat: np.ndarray, fps: float) -> np.ndarray:
  """Return the (T - 1, ...) speeds, rad/s, at which (T, ..., 4) wxyz rotations turn from each frame to the next."""
  step = quat_multiply(quat[1:], quat[:-1] * np.array([1.0, -1.0, -1.0, -1.0]))
  return 2.0 * np.arccos(np.abs(step[..., 0]).clip(0.0, 1.0)) * fps


def jump_frames(quat: np.ndarray, fps: float) -> np.ndarray:
  """Return the (T,) frames at either end of a jump of a body of (T, B, 4) wxyz rotations."""
  jump = (turn_speeds(quat, fps) > SOURCE_JUMP).any(axis=1)
  return np.r_[jump, False] | np.r_[False, jump]


def _angle(a: np.ndarray, b: np.ndarray) -> float:
  return 2.0 * np.arccos(min(1.0, abs(float(a @ b))))


def _jump_windows(quat: np.ndarray, fps: float) -> list[tuple[int, int]]:
  """Return the first and last frames of each jump of one body's (T, 4) rotations. A flip pair is one window."""
  limit = round(SHORT_GAP * fps)
  windows = []
  # A run of moves from a to b goes from frame a to frame b.
  for a, b in runs(turn_speeds(quat, fps) > SOURCE_JUMP):
    if windows and a - windows[-1][1] <= limit:
      first, last = windows[-1]
      # A flip pair: the second jump takes the body back near where the first one started.
      if _angle(quat[first], quat[b]) < 0.5 * min(_angle(quat[first], quat[last]), _angle(quat[a], quat[b])):
        windows[-1] = (first, b)
        continue
    windows.append((a, b))
  return windows


def _follow(human: Human, quat: np.ndarray) -> np.ndarray:
  """Return the (T, J, 3) positions of the bodies when their world rotations change from `human.quat` to `quat`.

  A body moves with its parent: its offset from the parent, in the frame of the parent, stays as it was.
  """
  pos = human.pos.copy()
  moved = np.zeros(human.pos.shape[:2], dtype=bool)
  turned = (quat != human.quat).any(axis=-1)
  for body, parent in enumerate(human.parents):
    if parent < 0:
      continue
    frames = moved[:, parent] | turned[:, parent]
    if not frames.any():
      continue
    offset = np.einsum(
      "tji,tj->ti", matrices(human.quat[frames, parent]), human.pos[frames, body] - human.pos[frames, parent]
    )
    pos[frames, body] = pos[frames, parent] + np.einsum("tij,tj->ti", matrices(quat[frames, parent]), offset)
    moved[:, body] = frames
  return pos


def fill_jumps(human: Human) -> Human:
  """Return the human with the jumps of its bodies filled, and the frames of each fill marked as filled.

  Per body, a slerp of the world rotation replaces each jump. It is wide enough to turn at FILL_SPEED, but not wider
  than SHORT_GAP or the jump. A jump that the next jump of the same body undoes within SHORT_GAP is a flip pair: one
  slerp bridges both, so the flipped poses between them go. The bodies below a filled body move with it.
  """
  quat, filled = human.quat.copy(), human.filled.copy()
  frames, limit = len(quat), round(SHORT_GAP * human.fps)
  for _ in range(FILL_PASSES):
    windows = [(body, a, b) for body in range(quat.shape[1]) for a, b in _jump_windows(quat[:, body], human.fps)]
    for body, a, b in windows:
      width = max(int(np.ceil(_angle(quat[a, body], quat[b, body]) * human.fps / FILL_SPEED)), b - a)
      width = min(width, max(limit, b - a))
      start = max(0, a - (width - (b - a)) // 2)
      end = min(frames - 1, start + width)
      ends = Rotation.from_quat(quat[[start, end], body][:, [1, 2, 3, 0]])
      inside = np.arange(start + 1, end)
      quat[inside, body] = Slerp([start, end], ends)(inside).as_quat()[:, [3, 0, 1, 2]]
      filled[start + 1 : end] = True
    if not windows:
      break
  return replace(human, pos=_follow(human, quat), quat=quat, filled=filled)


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
