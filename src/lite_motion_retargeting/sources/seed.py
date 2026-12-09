"""BONES-SEED (Bones Studio): 142,220 SOMA BVH takes, 78 joints with fingers, 120 Hz, y up, centimetres.

The dataset uses the SOMA Uniform takes, which move every actor on one skeleton: the skeleton of the SOMA rig that
omniroto binds Lite Pro to. Half of the takes are mirrors of the others (names that end in `_M`). Gated on the Hub:
accept its terms and log in first. Academic or small-startup use only, no redistribution, credit Bones Studio.
"""

import json
import tarfile
from functools import cache
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from huggingface_hub import snapshot_download

from ..human import Human, Labels, Take, fill_gaps, rest_positions, wxyz
from .bvh import BVH_TO_WORLD, bvh_base, forward_kinematics, read_bvh

REPO_ID = "bones-studio/seed"
ARCHIVE = "soma_uniform.tar.gz"
# The SOMA rig of the release. Its first frame is the T-pose: y up, facing +z, the left arm along +x.
RIG = Path("soma_shapes", "soma_base_rig", "soma_base_skel_minimal.bvh")

# The name filter of SuperMimic: the BONES-SEED keyword list of SONIC (GR00T-WholeBodyControl,
# `filter_and_copy_bones_data.py`) and four terms that the SuperMimic paper adds. A take whose name holds one has
# support other than the flat floor, such as a chair, a box or stairs.
KEYWORDS = (
  "bed",
  "bike",
  "chair",
  "climb",
  "com_up_50cm",
  "sitting",
  "step_on",
  "seat",
  "table",
  "_sit_",
  "sit_",
  "ladder",
  "crutch",
  "_bed_",
  "_ride_",
  "scooter",
  "stepdown",
  "acrobatics_",
  "box_HSPU",
  "cartwheel",
  "50cm_box_",
  "on_box",
  "fall_from",
  "handstand_ff_",
  "on_1m",
  "form_box",
  "off_1m",
  "230m",
  "jump_over_obstacle_",
  "lift_crate_come_up_",
  "jump_to_shoulder_roll",
  "kozak_dance",
  "stair",
  "handstand",
  "box_jump",
  "monkey_jump",
  "safety_roll",
  "box_dips",
  "walking_on_edge",
  "push_obstacle",
  "jump_off",
  "look_over_fence",
  "jump_on_50cm",
  "vault_over",
)


def download(root: Path) -> None:
  snapshot_download(
    REPO_ID,
    repo_type="dataset",
    local_dir=root,
    allow_patterns=[ARCHIVE, "metadata/*", "soma_shapes/*", "soma_shapes/soma_base_rig/*", "README.md", "LICENSE.md"],
  )
  with tarfile.open(root / ARCHIVE) as archive:
    archive.extractall(root, filter="data")


def takes(root: Path) -> list[Path]:
  return sorted((root / "soma_uniform" / "bvh").glob("*/*.bvh"))


def segment_name(path: Path) -> str:
  return path.stem


@cache
def rest_rotations(root: Path) -> dict[str, np.ndarray]:
  """Return the world rotation of each SOMA joint in the T-pose, facing +x, from the first frame of the rig."""
  rig = read_bvh(root / RIG)
  rotations, _ = forward_kinematics(rig, rig.values[:1], BVH_TO_WORLD)
  return dict(zip(rig.names, rotations[0]))


@cache
def _metadata(root: Path) -> dict[str, dict]:
  columns = ["filename", "category", "is_mirror", "take_date", "take_name", "take_actor", "content_natural_desc_1"]
  table = pq.read_table(max((root / "metadata").glob("seed_metadata_v*.parquet")), columns=columns)
  return {row["filename"]: row for row in table.to_pylist()}


@cache
def _events(root: Path) -> dict[str, list[tuple[float, str]]]:
  events = {}
  for line in max((root / "metadata").glob("seed_metadata_v*_temporal_labels.jsonl")).read_text().splitlines():
    take = json.loads(line)
    events[take["filename"]] = [(event["start_time"], event["description"]) for event in take["events"]]
  return events


def labels(path: Path, root: Path) -> Labels:
  """The temporal labels give the text over time; a take without them gets its first description.

  A take, its mirror and every cut of one capture share a group. The actor goes only into the group key, which the
  dataset does not store.
  """
  row = _metadata(root)[path.stem]
  text = _events(root).get(path.stem) or [(0.0, row["content_natural_desc_1"])]
  name = path.stem.lower()
  flags = {"mirror": bool(row["is_mirror"]), "keyword_ok": not any(keyword.lower() in name for keyword in KEYWORDS)}
  return Labels(
    text, f"{row['take_date']}/{row['take_name']}/{row['take_actor']}", flags, properties={"category": row["category"]}
  )


def read_take(path: Path, root: Path) -> Take:
  """Read a take. NaN frames at the ends are dropped and NaN frames between valid frames are filled.

  About 0.5% of the takes have NaN frames. A take whose skeleton has a NaN offset raises a ValueError.
  """
  bvh = read_bvh(path)
  if np.isnan(bvh.offsets).any():
    raise ValueError(f"{path.name}: the skeleton has a NaN offset")
  broken = np.isnan(bvh.values).any(axis=1)
  valid = np.flatnonzero(~broken)
  if len(valid) == 0:
    raise ValueError(f"{path.name}: every frame holds NaN")
  first, last = valid[0], valid[-1] + 1
  values, gap = bvh.values[first:last], broken[first:last]
  rotations, positions = forward_kinematics(bvh, np.nan_to_num(values), BVH_TO_WORLD)
  fill_gaps(rotations, positions, gap)

  rest = rest_rotations(root)
  rest_rotation = np.stack([rest[name] for name in bvh.names])
  # The toes stand on the floor in the T-pose. The Root joint does not: its offset to Hips is the hip height of the
  # first frame of the capture.
  floor = [bvh.names.index(name) for name in ("LeftToeBase", "RightToeBase")]
  human = Human(
    skeleton="soma",
    names=bvh.names,
    parents=bvh.parents,
    rest_pos=rest_positions(bvh.parents, bvh.offsets, rest_rotation, floor),
    rest_quat=wxyz(rest_rotation),
    fps=round(1.0 / bvh.frame_time),
    pos=positions,
    quat=wxyz(rotations),
    filled=gap,
  )
  return Take(bvh_base(bvh, int(first), len(values)), human, None, labels(path, root))
