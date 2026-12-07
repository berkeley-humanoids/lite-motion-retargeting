"""The time spans of a segment, for the span table of its dataset.

A Rerun span table has one row per span: ``rerun_segment_id``, ``rerun_span_id``, and the
inclusive bounds ``time:start`` and ``time:end`` on the ``time`` timeline of the segment.
``uv run convert`` writes the spans of the human layer to ``spans/human.parquet`` in that schema,
with three more columns:

    kind    kept, dropped or trial
    reason  why a dropped span is dropped
    text    the task of a trial

A catalog server registers the file as a span table of the dataset
(``rerun.experimental.spans.SpanTable``). Kept spans are the stretches between the dropped spans.
The s0 and s1 layers are to hold only kept spans of :data:`MIN_KEPT` or more. Dropped spans of
one reason do not overlap, but spans of two reasons can.

The dropped spans of the human layer:

    filled       the loader filled more than SHORT_GAP s in a row: the source had no pose there,
                 or a pose that flipped
    jump         a body turns faster than SOURCE_JUMP from one frame to the next, mostly a solve
                 that flips and stays flipped
    reset        between two annotated trials (RoboMoCap)
    object_lost  for more than SHORT_GAP s, the tracker lost an object and the hands do not
                 explain its move (``sources/object_repair.py``)
"""

from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from .sources.human import HumanClip, runs
from .sources.object_repair import LOST
from .sources.robomocap import Objects

#: s. The loader fills a gap up to this long, and the object repair blends a lost pose up to
#: this long, without a dropped span. Over 0.5 s, a world blend of a lost object misses the track
#: by 1.6 cm (median) in the RoboMoCap test.
SHORT_GAP: float = 0.5

#: rad/s. A body that turns faster than this from one source frame to the next jumps.
SOURCE_JUMP: float = 30.0

#: s. The s0 and s1 layers are to hold only kept spans of this length or more.
MIN_KEPT: float = 2.0

SCHEMA: pa.Schema = pa.schema([
    ("rerun_segment_id", pa.string()),
    ("rerun_span_id", pa.string()),
    ("time:start", pa.duration("ns")),
    ("time:end", pa.duration("ns")),
    ("kind", pa.string()),
    ("reason", pa.string()),
    ("text", pa.string()),
])


def jump_frames(quat: np.ndarray, fps: float) -> np.ndarray:
    """Return the frames ``(T,)`` at either end of a jump of a body of ``quat`` ``(T, B, 4)``."""
    turn = 2.0 * np.arccos(np.abs(np.sum(quat[1:] * quat[:-1], axis=-1, dtype=np.float64)).clip(0.0, 1.0))
    step = (turn * fps > SOURCE_JUMP).any(axis=1)
    return np.r_[step, False] | np.r_[False, step]


def jumps_per_min(quat: np.ndarray, fps: float) -> float:
    """Return how many times per minute a body of ``quat`` ``(T, B, 4)`` starts to jump."""
    starts = len(runs(jump_frames(quat, fps)))
    return starts / (len(quat) / fps / 60.0)


def human_spans(
    segment: str, clip: HumanClip, objects: Objects | None, trials: tuple[tuple[float, float, str], ...]
) -> list[dict]:
    """Return the span rows of the human layer of a segment.

    ``objects`` holds the repaired objects, on the frames of ``clip``. ``trials`` holds the
    annotated trials as (start, end, task) in seconds from the start of the segment, if the
    source annotates them.
    """
    frames = len(clip.pos)
    short = round(SHORT_GAP * clip.fps)
    dropped = {"jump": jump_frames(clip.quat, clip.fps)}
    if clip.filled is not None:
        dropped["filled"] = _longer(clip.filled, short)
    times = np.arange(frames) / clip.fps
    if trials:
        dropped["reset"] = ~np.any([(times >= start) & (times <= end) for start, end, _ in trials], axis=0)
    if objects is not None and objects.state is not None:
        # An object that the tracker never saw does not drop the segment.
        seen = (objects.state != LOST).any(axis=1)
        dropped["object_lost"] = _longer((objects.state[seen] == LOST).any(axis=0), short)

    spans = [("dropped", reason, "", a, b) for reason, mask in dropped.items() for a, b in runs(mask)]
    spans += [("kept", "", "", a, b) for a, b in runs(~np.any(list(dropped.values()), axis=0))]
    spans += [
        ("trial", "", text, int(np.ceil(start * clip.fps)), min(int(end * clip.fps) + 1, frames))
        for start, end, text in trials
    ]
    rows = []
    for index, (kind, reason, text, a, b) in enumerate(sorted(spans, key=lambda span: (span[3], span[0]))):
        if b <= a:
            continue
        rows.append({
            "rerun_segment_id": segment,
            "rerun_span_id": f"{segment}/{index}",
            "time:start": round(a / clip.fps * 1e9),
            "time:end": round((b - 1) / clip.fps * 1e9),
            "kind": kind,
            "reason": reason,
            "text": text,
        })
    return rows


def _longer(mask: np.ndarray, frames: int) -> np.ndarray:
    """Return ``mask`` with only its runs longer than ``frames``."""
    out = np.zeros_like(mask)
    for a, b in runs(mask):
        if b - a > frames:
            out[a:b] = True
    return out


def read_spans(path: Path) -> list[dict]:
    """Return the rows of a span table file, with its bounds in ns, or no rows if the file does not exist."""
    if not path.exists():
        return []
    table = pq.read_table(path)
    for name in ("time:start", "time:end"):
        table = table.set_column(table.schema.get_field_index(name), name, table[name].cast(pa.int64()))
    return table.to_pylist()


def write_spans(path: Path, rows: list[dict]) -> None:
    """Write span rows to a span table file, sorted by segment and start. The file goes in place when complete."""
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = sorted(rows, key=lambda row: (row["rerun_segment_id"], row["time:start"], row["kind"]))
    part = path.with_name(f"{path.name}.part")
    pq.write_table(pa.Table.from_pylist(rows, schema=SCHEMA), part)
    part.replace(path)
