"""RoboMoCap (BitRobot): sessions of one actor and the objects they move. CC BY 4.0, credit BitRobot.

A session is one segment, in `actions/<family>/<primitive>/session_<n>/`. `meta.json` holds the rate and the frame of
the capture. `raw/mocap/Body0.bvh` holds the body as Nokov solved it: 23 joints, y up, centimetres. `motions/` holds
the joint offsets (`skeleton.npz`), which some BVH headers lost, and the objects (`objects.npz`, `object_markers.npz`)
on the frames of the BVH, in the canonical world of the release: z up, metres, the floor at z = 0. The reader puts the
body into that world, so the body and the objects share one frame.

Nokov leaves a frame that it did not solve as a row of zeros. About half of the sessions also start or end with a short
run of solved frames that a gap cuts off, far from the take. The reader drops both kinds at the ends of a session and
fills those inside it.
"""

import json
from functools import cache
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from huggingface_hub import snapshot_download
from numpy.lib.stride_tricks import sliding_window_view
from scipy.spatial.transform import Rotation

from ..human import Human, Labels, Objects, Take, fill_gaps, matrices, rest_positions, wxyz
from .bvh import Bvh, bvh_base, forward_kinematics, read_bvh
from .object_markers import mesh_pose
from .wrist_roll import ERRORS, roll_errors, undo

REPO_ID = "BitRobot/robomocap"
# Locomotion Primitives, Locomotion Posture and Dynamics, LocoManipulation, and Dynamic and Recovery. The other
# families need a second person or support other than the floor, or keep the feet still.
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
# The primitives whose instruction puts the actor on a chair (P25, D02, D60), the ramp (P41, LM28), the platform (P42,
# LM29) or the steps (P43, LM68). They fail the name check, as the keyword list fails such BONES-SEED takes.
SUPPORT = frozenset({"P25", "P41", "P42", "P43", "D02", "D60", "LM28", "LM29", "LM68"})

# s. A run of solved frames shorter than this at either end of a session is a stray solve.
STRAY_RUN = 1.0
# s. The smoothing filter of Nokov starts from a wrong pose and loses 20% of the error in each frame. A session that
# starts with unsolved frames does not show it.
WARM_UP = 0.25
# Frames and rad. A joint whose world rotation leaves the median of this many frames around it by more than this angle
# flips in that frame: Nokov solved it wrong. Most flips last one frame.
FLIP_WINDOW = 9
FLIP_ANGLE = np.radians(30.0)
# In the canonical world, an actor whose BVH joints are all at zero faces -y. This turns that T-pose to face +x.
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
  """Return the BVH of a session, with NaN in each frame that is unsolved or a stray solve.

  The frame time comes from `meta.json`: the header of some sessions gives 90 Hz for a capture at 120 Hz. The offsets
  come from `motions/skeleton.npz`: the header of 161 sessions gives every offset as zero.
  """
  rate = json.loads(path.read_text())["time_base"]["mocap_rate_hz"]
  mocap = path.parent / "raw" / "mocap"
  # A session with one actor that Nokov named Body1 has no Body0.
  bvh = read_bvh(mocap / "Body0.bvh" if (mocap / "Body0.bvh").exists() else mocap / "Body1.bvh")
  skeleton = np.load(path.parent / "motions" / "skeleton.npz")
  if list(skeleton["joint_names"]) != bvh.names:
    raise ValueError(f"{path.parent}: skeleton.npz and the BVH name different joints")
  bvh.offsets = skeleton["offsets_m"].astype(np.float64)
  bvh.frame_time = 1.0 / rate
  solved = bvh.values.any(axis=1)
  edges = np.flatnonzero(np.diff(np.r_[0, solved.astype(np.int8), 0]))
  solved_runs = list(zip(edges[::2], edges[1::2]))
  while solved_runs and solved_runs[0][1] - solved_runs[0][0] < STRAY_RUN * rate:
    solved[slice(*solved_runs.pop(0))] = False
  while solved_runs and solved_runs[-1][1] - solved_runs[-1][0] < STRAY_RUN * rate:
    solved[slice(*solved_runs.pop())] = False
  if solved[0]:
    solved[: round(WARM_UP * rate)] = False
  if not solved.any():
    raise ValueError(f"{path.parent.name}: no run of solved frames is {STRAY_RUN} s long")
  bvh.values = bvh.values.copy()
  bvh.values[~solved] = np.nan
  return bvh


def _undo_rolls(names: list[str], rotations: np.ndarray, positions: np.ndarray, rest: np.ndarray, rate: float) -> None:
  """Undo the roll errors of the forearms and hands in (T, J, 3, 3) world rotations in place."""
  for side in ("left", "right"):
    arm, forearm, hand = (names.index(f"{side.capitalize()}{part}") for part in ("Arm", "ForeArm", "Hand"))
    normalized = [rotations[:, joint] @ rest.T for joint in (forearm, hand)]
    error = ERRORS[roll_errors(*(positions[:, joint] for joint in (arm, forearm, hand)), *normalized, side, rate)]
    for joint, rotation, roll in zip((forearm, hand), normalized, error.T):
      rotations[:, joint] = undo(rotation, roll) @ rest


def _flips(rotations: np.ndarray) -> np.ndarray:
  """Return the (T,) frames in which a joint of (T, J, 3, 3) world rotations flips."""
  quat = wxyz(rotations)
  half = FLIP_WINDOW // 2
  window = sliding_window_view(np.pad(quat, ((half, half), (0, 0), (0, 0)), mode="edge"), FLIP_WINDOW, axis=0)
  # q and -q are one rotation: turn each quaternion of the window to the side of the frame.
  window = window * np.where(np.einsum("tjcw,tjc->tjw", window, quat) < 0, -1.0, 1.0)[:, :, None]
  median = np.median(window, axis=-1)
  median /= np.linalg.norm(median, axis=-1, keepdims=True)
  angle = 2.0 * np.arccos(np.abs(np.sum(median * quat, axis=-1)).clip(0.0, 1.0))
  return (angle > FLIP_ANGLE).any(axis=1)


def _smooth(rotations: np.ndarray, positions: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
  """Average each frame with its neighbours, with weights 1/4, 1/2 and 1/4.

  In 730 sessions Nokov alternates the spine between two solutions frame by frame; each frame becomes the mean of the
  two. The filter also keeps that alternation, at half the source rate, out of any resample. At 10 Hz it keeps 93% of
  the motion.
  """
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
  """Return the OBJ mesh of each scanned object type."""
  return {name: root / "objects" / entry["mesh_obj"] for name, entry in _object_index(root).items()}


def _objects(path: Path, root: Path, span: slice, frames: int) -> Objects | None:
  """Read the objects of a session on the frames `span` of its BVH, or None if the session tracks none.

  A `mesh` pose is the pose of the scanned mesh, and a `rigid_body` pose is the frame that Nokov fitted to the markers.
  The marker layouts of `object_markers` move both kinds to the mesh. A `rigid_body` object without a layout, such as a
  table, keeps the marker frame, and its box is NaN.
  """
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
  """Return the split of each session, by its release path.

  The release splits by participant: it puts some sessions of each held-out participant in val or test, and the rest
  in `excluded`. An excluded session takes the split of its participant, so no held-out participant is in train.
  """
  rows = pq.read_table(root / "metadata" / "sessions.parquet", columns=["release_path", "participant", "split"])
  rows = rows.to_pylist()
  held_out = {row["participant"]: row["split"] for row in rows if row["split"] in ("val", "test")}
  return {
    row["release_path"]: held_out[row["participant"]] if row["split"] == "excluded" else row["split"] for row in rows
  }


def labels(path: Path, root: Path, start: float) -> Labels:
  """The instruction of the primitive is the text from the start; each annotated episode repeats its own instruction.

  `start` is the source time of the first frame of the human layer. A session is its own group, and its split comes
  from the release. Participant names find only the split, and are not stored.
  """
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
  """Read a session. The T-pose is the pose with every BVH joint at zero, with the toes on the floor.

  The reader fills the unsolved frames inside the session, then the frames in which a joint flips, and marks both in
  `filled`. Then it removes the alternation of the spine.
  """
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
