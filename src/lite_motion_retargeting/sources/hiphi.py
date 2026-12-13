"""HiPHI (Ji et al., CoRL 2026, Noitom Robotics): 17,626 optical captures of 132 performers, 309 h at 90 Hz, and a
mirror of each, with the tracked objects of 7,025 of them. ModalityNet Open Research License: non-commercial use only,
no redistribution, credit "HiPHI, Noitom Robotics".

A motion is one package, `HiPHI/data/<frame>/<lu>/<motion id>/`, under the FrameNet frame and lexical unit that label
it. `motion_actor.bvh` holds the body: 55 joints with fingers, y up, centimetres. Its zero pose is a T-pose that faces
+z, with the left arm along +x and the palms down. `metadata.json` holds the task text, the anonymous performer ID and
the objects. An object has one pose per BVH frame in `object_tracks/<object id>.csv`, in metres in the world of the
BVH, and a mesh in `object_meshes/<mesh id>.obj`, in centimetres.

The dataset leaves out the mirrors, the packages `<motion id>__mirror`: each is an exact mirror of its original.
"""

import json
import re
import tarfile
from pathlib import Path

import numpy as np
from huggingface_hub import hf_hub_download, list_repo_files, snapshot_download
from scipy.spatial.transform import Rotation

from ..human import Human, Labels, Objects, Take, rest_positions, wxyz
from .bvh import BVH_TO_WORLD, bvh_base, forward_kinematics, read_bvh

REPO_ID = "noitomrobotics/HiPHI"
MIRROR = "__mirror"
# The meshes are in centimetres.
MESH_SCALE = 0.01
# The labels and the words of a task text that put the performer on a seat or on an object. Such a motion fails the
# keyword check, as the keyword list fails such BONES-SEED takes. Provisional.
SUPPORT_LABELS = frozenset({"Posture-sit", "Change_posture-sit_down", "Change_posture-sit_up"})
SUPPORT_TEXT = re.compile(
  r"\b(seated|sit (on|down|back)|sitting on|climb\w*|step(s|ping)? (up|on|onto)|stand(s|ing)? on)\b"
)


def download(root: Path) -> None:
  """Fetch the release into `root`, and unpack the originals of its 32 archives into `HiPHI/data/`.

  The Hub repo is gated: accept its license on the Hub and log in first. The archives (215 GB) hold about 860 GB of BVH
  text, half of it mirrors, which stay packed. An archive is deleted once it is unpacked.
  """
  snapshot_download(REPO_ID, repo_type="dataset", local_dir=root, allow_patterns=["metadata/**", "object_meshes/**"])
  for name in sorted(list_repo_files(REPO_ID, repo_type="dataset")):
    if name.startswith("data/") and name.endswith(".tar.zst"):
      archive = Path(hf_hub_download(REPO_ID, name, repo_type="dataset", local_dir=root))
      with tarfile.open(archive, "r:zst") as files:
        files.extractall(root, members=(file for file in files if MIRROR not in file.name), filter="data")
      archive.unlink()


def takes(root: Path) -> list[Path]:
  paths = (root / "HiPHI" / "data").glob("*/*/*/motion_actor.bvh")
  return sorted(path for path in paths if not path.parent.name.endswith(MIRROR))


def segment_name(path: Path) -> str:
  return path.parent.name


def object_meshes(root: Path) -> dict[str, Path]:
  """Return the OBJ mesh of each mesh ID, mirrored meshes included."""
  return {path.stem: path for path in sorted((root / "object_meshes").glob("*.obj"))}


def _objects(path: Path, entries: list[dict], root: Path, frames: int) -> Objects | None:
  """Read the objects of a motion into the world of its body. The release has no hold labels, so `held_by` is zero."""
  if not entries:
    return None
  meshes = object_meshes(root)
  pos, quat, center, size = [], [], [], []
  for entry in entries:
    rows = np.loadtxt(path.parent / entry["trajectory_path"], delimiter=",", skiprows=1, usecols=range(2, 9), ndmin=2)
    if len(rows) != frames:
      raise ValueError(f"{path.parent.name}: {entry['object_id']} has {len(rows)} poses for {frames} frames")
    pos.append(rows[:, :3] @ BVH_TO_WORLD.T)
    quat.append(wxyz(BVH_TO_WORLD @ Rotation.from_quat(rows[:, 3:]).as_matrix()))
    lines = meshes[entry["mesh_id"]].read_text().splitlines()
    vertices = MESH_SCALE * np.asarray([line.split()[1:4] for line in lines if line.startswith("v ")], dtype=np.float64)
    center.append((vertices.min(axis=0) + vertices.max(axis=0)) / 2.0)
    size.append(vertices.max(axis=0) - vertices.min(axis=0))
  pos, quat = np.stack(pos), np.stack(quat)
  count = len(entries)
  return Objects(
    names=[entry["object_id"] for entry in entries],
    types=[entry["mesh_id"] for entry in entries],
    pos=pos,
    quat=quat,
    valid=np.isfinite(pos).all(axis=-1) & np.isfinite(quat).all(axis=-1),
    held_by=np.zeros((count, frames), dtype=np.uint8),
    box_center=np.stack(center),
    box_size=np.stack(size),
    markers=np.full((count, frames, 0, 3), np.nan),
    scale=np.full(count, MESH_SCALE),
  )


def labels(meta: dict) -> Labels:
  """Label a motion from its metadata. The text labels the whole motion.

  The group is the performer, so a performer and all of their motions get one split. The height, weight and gender of
  the performer stay out of the dataset.
  """
  text = meta["text_annotation"]
  support = meta["frame_lu"] in SUPPORT_LABELS or SUPPORT_TEXT.search(text.lower()) is not None
  return Labels(
    [(0.0, text)],
    meta["actor_id"],
    {"mirror": bool(meta["mirrored"]), "keyword_ok": not support},
    properties={
      "frame": meta["frame"],
      "lu": meta["lu"],
      "performer": meta["actor_id"],
      "object_categories": " ".join(sorted({entry["object_category"] for entry in meta["objects"]})),
    },
  )


def read_take(path: Path, root: Path) -> Take:
  bvh = read_bvh(path)
  rotations, positions = forward_kinematics(bvh, bvh.values, BVH_TO_WORLD)
  # The zero pose is the T-pose: each joint frame is the BVH frame turned into the world.
  rest_rotation = np.broadcast_to(BVH_TO_WORLD, (len(bvh.names), 3, 3))
  floor = [bvh.names.index(name) for name in ("LeftToeBase", "RightToeBase")]
  human = Human(
    skeleton="hiphi",
    names=bvh.names,
    parents=bvh.parents,
    rest_pos=rest_positions(bvh.parents, bvh.offsets, rest_rotation, floor),
    rest_quat=wxyz(rest_rotation),
    fps=round(1.0 / bvh.frame_time),
    pos=positions,
    quat=wxyz(rotations),
    filled=np.zeros(len(positions), dtype=bool),
  )
  meta = json.loads((path.parent / "metadata.json").read_text())
  objects = _objects(path, meta["objects"], root, len(positions))
  return Take(bvh_base(bvh, 0, len(positions)), human, objects, labels(meta))
