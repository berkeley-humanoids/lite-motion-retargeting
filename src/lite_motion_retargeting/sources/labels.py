"""The labels of a segment that ``uv run convert`` needs from its source, beside the motion.

* ``text``: the task text over time, as ``(start in s, text)`` pairs. Each text holds until the
  next one.
* ``group``: the key that sets the split. Segments of one group get one split, so that a test segment
  has no near copy in training, such as its mirror or another cut of its take.
* ``flags``: true or false facts about the segment, which filter it.
* ``split``: the split that the source gives the segment, if it gives one. It replaces the split
  of the group.
* ``trials``: the trials that the source annotates, as ``(start in s, end in s, task)``. The time
  outside them is a reset, which ``spans.py`` drops.

No label holds a fact about a person. BONES-SEED names its actors, and the actor id goes only
into the group key, which the dataset does not store. RoboMoCap names its participants, and the
name only finds the split of a session.
"""

import json
import re
from collections.abc import Callable
from functools import cache
from pathlib import Path
from typing import NamedTuple

import pyarrow.parquet as pq

from .. import CACHE_ROOT
from .omomo import omomo_texts
from .robomocap import session_meta, solved_span


class Labels(NamedTuple):
    text: list[tuple[float, str]]
    group: str
    flags: dict[str, bool]
    split: str | None = None
    trials: tuple[tuple[float, float, str], ...] = ()


def lafan1_labels(path: Path) -> Labels:
    """Label a LAFAN1 take, named ``<action><n>_subject<k>``.

    LAFAN1 has no text, so the action of the name, in words, labels the whole take. Each take
    is a recording of its own, so it is its own group.
    """
    action = re.match(r"[A-Za-z]+", path.stem).group()
    words = re.sub(r"(?<!^)(?=[A-Z])", " ", action).lower()
    return Labels([(0.0, words)], path.stem, {"mirror": False, "keyword_ok": True})


#: The name filter of SuperMimic for BONES-SEED: the keyword list that SONIC released
#: (GR00T-WholeBodyControl, ``filter_and_copy_bones_data.py``), and four terms that the
#: SuperMimic paper adds. A take whose name holds one shows support that is not the flat floor,
#: such as a chair, a box or stairs.
SEED_KEYWORDS: tuple[str, ...] = (
    "bed", "bike", "chair", "climb", "com_up_50cm", "sitting", "step_on", "seat",
    "table", "_sit_", "sit_", "ladder", "crutch", "_bed_", "_ride_", "scooter",
    "stepdown", "acrobatics_", "box_HSPU", "cartwheel", "50cm_box_", "on_box",
    "fall_from", "handstand_ff_", "on_1m", "form_box", "off_1m", "230m",
    "jump_over_obstacle_", "lift_crate_come_up_", "jump_to_shoulder_roll",
    "kozak_dance", "stair", "handstand", "box_jump", "monkey_jump", "safety_roll",
    "box_dips", "walking_on_edge", "push_obstacle",
    "jump_off", "look_over_fence", "jump_on_50cm", "vault_over",
)  # fmt: skip


@cache
def _seed_metadata() -> dict[str, dict]:
    """Return the metadata row of each BONES-SEED take, by file name."""
    folder = CACHE_ROOT / "seed" / "metadata"
    columns = ["filename", "is_mirror", "take_date", "take_name", "take_actor", "content_natural_desc_1"]
    table = pq.read_table(max(folder.glob("seed_metadata_v*.parquet")), columns=columns)
    return {row["filename"]: row for row in table.to_pylist()}


@cache
def _seed_events() -> dict[str, list[tuple[float, str]]]:
    """Return the timed descriptions of each BONES-SEED take, by file name."""
    folder = CACHE_ROOT / "seed" / "metadata"
    events = {}
    for line in max(folder.glob("seed_metadata_v*_temporal_labels.jsonl")).read_text().splitlines():
        take = json.loads(line)
        events[take["filename"]] = [(event["start_time"], event["description"]) for event in take["events"]]
    return events


def seed_labels(path: Path) -> Labels:
    """Label a BONES-SEED take.

    The temporal labels give the text over time. A take without them gets its first natural
    description at the start. A take and its mirror, and every cut of one take, share a group.
    """
    row = _seed_metadata()[path.stem]
    text = _seed_events().get(path.stem) or [(0.0, row["content_natural_desc_1"])]
    name = path.stem.lower()
    flags = {
        "mirror": bool(row["is_mirror"]),
        "keyword_ok": not any(keyword.lower() in name for keyword in SEED_KEYWORDS),
    }
    return Labels(text, f"{row['take_date']}/{row['take_name']}/{row['take_actor']}", flags)


#: The RoboMoCap primitives whose instruction puts the actor on support other than the floor:
#: a chair (P25, D02, D60), the ramp (P41, LM28), the platform (P42, LM29) or the steps (P43,
#: LM68). They fail the name check, as the keyword list fails such BONES-SEED takes.
ROBOMOCAP_SUPPORT: frozenset[str] = frozenset({"P25", "P41", "P42", "P43", "D02", "D60", "LM28", "LM29", "LM68"})


@cache
def _robomocap_splits() -> dict[str, str]:
    """Return the split of each RoboMoCap session, by its release path.

    The release splits by participant. It puts some sessions of each held-out participant in
    ``val`` or ``test``, and the rest in ``excluded``. A session in ``excluded`` takes the split
    of its participant here, so no held-out participant is in ``train``.
    """
    rows = pq.read_table(
        CACHE_ROOT / "robomocap" / "metadata" / "sessions.parquet", columns=["release_path", "participant", "split"]
    ).to_pylist()
    held_out = {row["participant"]: row["split"] for row in rows if row["split"] in ("val", "test")}
    return {
        row["release_path"]: held_out[row["participant"]] if row["split"] == "excluded" else row["split"]
        for row in rows
    }


def robomocap_labels(path: Path) -> Labels:
    """Label a RoboMoCap session, from its ``meta.json``.

    The instruction of the primitive is the text from the start, and each annotated episode
    repeats its own instruction from its start. A session is its own group, and its split comes
    from the release.
    """
    meta = session_meta(path)
    rate = meta["time_base"]["mocap_rate_hz"]
    start = solved_span(path).start / rate
    text = [(0.0, meta["task"]["instruction"])]
    trials = []
    annotations = path.parent / "annotations.json"
    if annotations.exists():
        for episode in json.loads(annotations.read_text())["episodes"]:
            if episode["instruction"] != text[-1][1]:
                text.append((max(episode["t_start"] - start, text[-1][0]), episode["instruction"]))
            trials.append((episode["t_start"] - start, episode["t_end"] - start, episode["instruction"]))
    release = meta["release"]["release_path"]
    flags = {"mirror": False, "keyword_ok": meta["primitive"] not in ROBOMOCAP_SUPPORT}
    return Labels(text, release, flags, _robomocap_splits()[release], tuple(trials))


def omomo_labels(path: Path) -> Labels:
    """Label an OMOMO sequence, named ``<subject>_<object>_<n>``.

    The text of the release labels the whole sequence. A sequence without text gets the name of
    its object. Each sequence is its own group, and its split comes from the release, which has
    no validation split.
    """
    text = omomo_texts().get(path.stem) or f"Move the {path.stem.split('_')[1]}."
    return Labels([(0.0, text)], path.stem, {"mirror": False, "keyword_ok": True}, path.parent.name)


#: Source key -> the function that labels a segment of it. ``uv run convert`` takes these sources.
LABELS: dict[str, Callable[[Path], Labels]] = {
    "lafan1bvh": lafan1_labels,
    "seed": seed_labels,
    "robomocap": robomocap_labels,
    "omomo": omomo_labels,
}
