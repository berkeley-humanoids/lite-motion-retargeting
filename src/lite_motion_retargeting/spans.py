from dataclasses import replace
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from scipy.spatial.transform import Rotation, Slerp

from .human import Human, Labels, matrices, runs

SHORT_GAP = 0.5
SOURCE_JUMP = 30.0
FILL_SPEED = 0.8 * SOURCE_JUMP
FILL_PASSES = 3
MIN_KEPT = 2.0
BOUNDS = ("time:start", "time:end")


def turn_speeds(quat: np.ndarray, fps: float) -> np.ndarray:
  dot = np.einsum("...i,...i->...", quat[1:], quat[:-1], dtype=np.float64)
  return 2.0 * np.arccos(np.abs(dot).clip(0.0, 1.0)) * fps


def jump_frames(quat: np.ndarray, fps: float) -> np.ndarray:
  jump = (turn_speeds(quat, fps) > SOURCE_JUMP).any(axis=1)
  return np.r_[jump, False] | np.r_[False, jump]


def _angle(a: np.ndarray, b: np.ndarray) -> float:
  return 2.0 * np.arccos(min(1.0, abs(float(a @ b))))


def _jump_windows(quat: np.ndarray, fps: float) -> list[tuple[int, int]]:
  limit = round(SHORT_GAP * fps)
  windows = []
  for a, b in runs(turn_speeds(quat, fps) > SOURCE_JUMP):
    if windows and a - windows[-1][1] <= limit:
      first, last = windows[-1]
      if _angle(quat[first], quat[b]) < 0.5 * min(_angle(quat[first], quat[last]), _angle(quat[a], quat[b])):
        windows[-1] = (first, b)
        continue
    windows.append((a, b))
  return windows


def _follow(human: Human, quat: np.ndarray) -> np.ndarray:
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
  return len(runs(jump_frames(human.quat, human.fps))) / (len(human.quat) / human.fps / 60.0)


def longer(mask: np.ndarray, frames: int) -> np.ndarray:
  out = np.zeros_like(mask)
  for a, b in runs(mask):
    if b - a > frames:
      out[a:b] = True
  return out


def human_spans(segment: str, human: Human, labels: Labels) -> list[dict]:
  frames = len(human.pos)
  short = round(SHORT_GAP * human.fps)
  dropped = {"jump": jump_frames(human.quat, human.fps), "filled": longer(human.filled, short)}
  dropped |= labels.dropped

  spans = [("dropped", reason, "", a, b) for reason, mask in dropped.items() for a, b in runs(mask)]
  spans += [("kept", "", "", a, b) for a, b in runs(~np.any(list(dropped.values()), axis=0))]
  if labels.trials:
    times = np.arange(frames) / human.fps
    reset = np.ones(frames, dtype=bool)
    for start, end, text in labels.trials:
      a, b = times.searchsorted(start), times.searchsorted(end, side="right")
      spans.append(("trial", "", text, a, b))
      reset[a:b] = False
    spans += [("reset", "", "", a, b) for a, b in runs(reset)]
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
  kept = {}
  for row in rows:
    if row["kind"] == "kept" and row["time:end"] - row["time:start"] >= MIN_KEPT:
      kept.setdefault(row["rerun_segment_id"], []).append((row["time:start"], row["time:end"]))
  return kept


def read_spans(path: Path) -> list[dict]:
  if not path.exists():
    return []
  table = pq.read_table(path)
  for name in BOUNDS:
    table = table.set_column(
      table.schema.get_field_index(name), name, pa.compute.divide(table[name].cast(pa.int64()).cast(pa.float64()), 1e9)
    )
  return table.to_pylist()


def write_spans(path: Path, rows: list[dict]) -> None:
  path.parent.mkdir(parents=True, exist_ok=True)
  rows = sorted(rows, key=lambda row: (row["rerun_segment_id"], row["time:start"]))
  table = pa.Table.from_pylist([{**row, **{name: round(row[name] * 1e9) for name in BOUNDS}} for row in rows])
  for name in BOUNDS:
    table = table.set_column(table.schema.get_field_index(name), name, table[name].cast(pa.duration("ns")))
  part = path.with_name(f"{path.name}.part")
  pq.write_table(table, part)
  part.replace(path)
