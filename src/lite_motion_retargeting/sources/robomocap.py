import json
from functools import cache
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from huggingface_hub import snapshot_download
from numpy.lib.stride_tricks import sliding_window_view
from scipy.spatial.transform import Rotation

from ..human import Human, Labels, Objects, Take, fill_gaps, matrices, rest_positions, runs, wxyz
from .bvh import Bvh, bvh_base, forward_kinematics, read_bvh
from .object_markers import mesh_pose
from .wrist_roll import ERRORS, roll_errors, undo

REPO_ID = "BitRobot/robomocap"
FAMILIES = ("locomotion_primitives", "locomotion_posture_dynamics", "locomanipulation", "dynamic_recovery")
SESSION_FILES = (
  "meta.json",
  "annotations.json",
  "raw/mocap/Body0.bvh",
  "raw/mocap/Body1.bvh",
  "motions/skeleton.npz",
  "motions/objects.npz",
  "motions/objects.json",
  "motions/object_markers.npz",
)
SUPPORT = frozenset({"P25", "P41", "P42", "P43", "D02", "D60", "LM28", "LM29", "LM68"})

STRAY_RUN = 1.0
WARM_UP = 0.25
FLIP_WINDOW = 9
FLIP_ANGLE = np.radians(30.0)
FACE_X = Rotation.from_euler("z", 90.0, degrees=True).as_matrix()


def download(root: Path) -> None:
  patterns = [f"actions/{family}/*/*/{name}" for family in FAMILIES for name in SESSION_FILES]
  snapshot_download(
    REPO_ID, repo_type="dataset", local_dir=root, allow_patterns=[*patterns, "metadata/**", "objects/**", "README.md"]
  )


def takes(root: Path) -> list[Path]:
  return sorted(path for family in FAMILIES for path in (root / "actions" / family).glob("*/*/meta.json"))


def segment_name(path: Path) -> str:
  return f"{path.parent.parent.name}_{path.parent.name}"


def _bvh(path: Path) -> Bvh:
  rate = json.loads(path.read_text())["time_base"]["mocap_rate_hz"]
  mocap = path.parent / "raw" / "mocap"
  bvh = read_bvh(mocap / "Body0.bvh" if (mocap / "Body0.bvh").exists() else mocap / "Body1.bvh")
  skeleton = np.load(path.parent / "motions" / "skeleton.npz")
  if list(skeleton["joint_names"]) != bvh.names:
    raise ValueError(f"{path.parent}: skeleton.npz and the BVH name different joints")
  bvh.offsets = skeleton["offsets_m"].astype(np.float64)
  bvh.frame_time = 1.0 / rate
  solved = np.isfinite(bvh.values).all(axis=1) & bvh.values.any(axis=1)
  reliable = [(a, b) for a, b in runs(solved) if b - a >= STRAY_RUN * rate]
  if not reliable:
    raise ValueError(f"{path.parent.name}: no run of solved frames is {STRAY_RUN} s long")
  start = reliable[0][0] or round(WARM_UP * rate)
  solved[:start] = False
  solved[reliable[-1][1] :] = False
  bvh.values = bvh.values.copy()
  bvh.values[~solved] = np.nan
  return bvh


def _undo_rolls(names: list[str], rotations: np.ndarray, positions: np.ndarray, rest: np.ndarray, rate: float) -> None:
  for side in ("left", "right"):
    arm, forearm, hand = (names.index(f"{side.capitalize()}{part}") for part in ("Arm", "ForeArm", "Hand"))
    normalized = [rotations[:, joint] @ rest.T for joint in (forearm, hand)]
    error = ERRORS[roll_errors(*(positions[:, joint] for joint in (arm, forearm, hand)), *normalized, side, rate)]
    for joint, rotation, roll in zip((forearm, hand), normalized, error.T):
      rotations[:, joint] = undo(rotation, roll) @ rest


def _flips(rotations: np.ndarray) -> np.ndarray:
  quat = wxyz(rotations)
  half = FLIP_WINDOW // 2
  window = sliding_window_view(np.pad(quat, ((half, half), (0, 0), (0, 0)), mode="edge"), FLIP_WINDOW, axis=0)
  window = window * np.where(np.einsum("tjcw,tjc->tjw", window, quat) < 0, -1.0, 1.0)[:, :, None]
  median = np.median(window, axis=-1)
  median /= np.linalg.norm(median, axis=-1, keepdims=True)
  angle = 2.0 * np.arccos(np.abs(np.sum(median * quat, axis=-1)).clip(0.0, 1.0))
  return (angle > FLIP_ANGLE).any(axis=1)


def _smooth(rotations: np.ndarray, positions: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
  quat = wxyz(rotations)
  before, after = np.concatenate([quat[:1], quat[:-1]]), np.concatenate([quat[1:], quat[-1:]])
  before *= np.where(np.sum(before * quat, axis=-1, keepdims=True) < 0, -1.0, 1.0)
  after *= np.where(np.sum(after * quat, axis=-1, keepdims=True) < 0, -1.0, 1.0)
  mean = 0.25 * before + 0.5 * quat + 0.25 * after
  positions = (
    0.25 * np.concatenate([positions[:1], positions[:-1]])
    + 0.5 * positions
    + 0.25 * np.concatenate([positions[1:], positions[-1:]])
  )
  return matrices(mean / np.linalg.norm(mean, axis=-1, keepdims=True)), positions


@cache
def _object_index(root: Path) -> dict[str, dict]:
  return json.loads((root / "objects" / "index.json").read_text())["objects"]


def object_meshes(root: Path) -> dict[str, Path]:
  return {name: root / "objects" / entry["mesh_obj"] for name, entry in _object_index(root).items()}


def _objects(path: Path, root: Path, span: slice, frames: int) -> Objects | None:
  folder = path.parent / "motions"
  if not (folder / "objects.npz").exists():
    return None
  data = np.load(folder / "objects.npz")
  if data["frame_index"].max() >= frames:
    raise ValueError(f"{path.parent.name}: objects.npz has frames past the end of the BVH")
  count = len(data["names"])

  def on_frames(array: np.ndarray, fill: float) -> np.ndarray:
    out = np.full((count, frames, *array.shape[2:]), fill, dtype=array.dtype)
    out[:, data["frame_index"]] = array
    return out[:, span]

  transform = on_frames(data["T_world_obj"], np.nan).astype(np.float64)
  valid = on_frames(data["valid"], False)
  transform[~valid] = np.nan
  markers = np.full((count, span.stop - span.start, 0, 3), np.nan)
  if (folder / "object_markers.npz").exists():
    marker_data = np.load(folder / "object_markers.npz")
    order = [list(marker_data["names"]).index(name) for name in data["names"] if name in marker_data["names"]]
    if len(order) == count:
      markers = on_frames(marker_data["markers_m"][order], np.nan)
  boxes = {name: (entry["centre_m"], entry["extent_m"]) for name, entry in _object_index(root).items()}
  center, size = np.full((count, 3), np.nan), np.full((count, 3), np.nan)
  for k, (kind, frame) in enumerate(zip(data["object_type"], data["pose_frame"])):
    pose = None
    if valid[k].any():
      rotation, pos = transform[k, valid[k], :3, :3], transform[k, valid[k], None, :3, 3]
      pose = mesh_pose(kind, np.nanmedian((markers[k, valid[k]] - pos) @ rotation, axis=0))
    if pose is not None:
      transform[k] = transform[k] @ pose
    if kind in boxes and (pose is not None or frame == "mesh"):
      center[k], size[k] = boxes[kind]
  quat = np.full((count, transform.shape[1], 4), np.nan)
  quat[valid] = wxyz(transform[valid][:, :3, :3])
  return Objects(
    names=[str(name) for name in data["names"]],
    types=[str(kind) for kind in data["object_type"]],
    pos=transform[..., :3, 3],
    quat=quat,
    valid=valid,
    held_by=on_frames(data["held_by"], 0),
    box_center=center,
    box_size=size,
    markers=markers,
  )


@cache
def _splits(root: Path) -> dict[str, str]:
  rows = pq.read_table(root / "metadata" / "sessions.parquet", columns=["release_path", "participant", "split"])
  rows = rows.to_pylist()
  held_out = {row["participant"]: row["split"] for row in rows if row["split"] in ("val", "test")}
  return {
    row["release_path"]: held_out[row["participant"]] if row["split"] == "excluded" else row["split"] for row in rows
  }


def labels(path: Path, root: Path, start: float) -> Labels:
  meta = json.loads(path.read_text())
  text, trials = [(0.0, meta["task"]["instruction"])], []
  annotations = path.parent / "annotations.json"
  if annotations.exists():
    for episode in json.loads(annotations.read_text())["episodes"]:
      if episode["instruction"] != text[-1][1]:
        text.append((max(episode["t_start"] - start, text[-1][0]), episode["instruction"]))
      trials.append((episode["t_start"] - start, episode["t_end"] - start, episode["instruction"]))
  release = meta["release"]["release_path"]
  flags = {"mirror": False, "keyword_ok": meta["primitive"] not in SUPPORT}
  return Labels(text, release, flags, _splits(root)[release], trials, {"primitive": meta["primitive"]})


def read_take(path: Path, root: Path) -> Take:
  to_world = np.asarray(json.loads(path.read_text())["canonical"]["R_canon_nokov"], dtype=np.float64)
  bvh = _bvh(path)
  solved = np.flatnonzero(~np.isnan(bvh.values).any(axis=1))
  span = slice(int(solved[0]), int(solved[-1]) + 1)
  values, rate = bvh.values[span], 1.0 / bvh.frame_time
  rotations, positions = forward_kinematics(bvh, np.nan_to_num(values), to_world)
  unsolved = np.isnan(values).any(axis=1)
  fill_gaps(rotations, positions, unsolved)
  rest_rotation = np.broadcast_to(FACE_X @ to_world, (len(bvh.names), 3, 3))
  _undo_rolls(bvh.names, rotations, positions, rest_rotation[0], rate)
  flips = _flips(rotations)
  fill_gaps(rotations, positions, flips)
  rotations, positions = _smooth(rotations, positions)

  floor = [bvh.names.index(name) for name in ("LeftToeBase", "RightToeBase")]
  human = Human(
    skeleton="nokov",
    names=bvh.names,
    parents=bvh.parents,
    rest_pos=rest_positions(bvh.parents, bvh.offsets, rest_rotation, floor),
    rest_quat=wxyz(rest_rotation),
    fps=round(1.0 / bvh.frame_time),
    pos=positions,
    quat=wxyz(rotations),
    filled=unsolved | flips,
  )
  objects = _objects(path, root, span, len(bvh.values))
  return Take(bvh_base(bvh, span.start, len(values)), human, objects, labels(path, root, span.start * bvh.frame_time))
