import json
import pickle
import tarfile
import urllib.request
import zipfile
from functools import cache
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from ..human import Base, Human, Labels, Objects, Take, wxyz

ARCHIVE = "omomo_data.tar.gz"
FPS = 30
SEQUENCES = {"train": "data/train_diffusion_manip_seq_joints24.p", "test": "data/test_diffusion_manip_seq_joints24.p"}
TEXT_URL = "https://github.com/lijiaman/omomo_release/raw/main/omomo_text_anno.zip"
TWO_PARTS = frozenset({"mop", "vacuum"})
MIN_SCALE = 0.5

SMPLX_JOINTS = (
  "pelvis",
  "left_hip",
  "right_hip",
  "spine1",
  "left_knee",
  "right_knee",
  "spine2",
  "left_ankle",
  "right_ankle",
  "spine3",
  "left_foot",
  "right_foot",
  "neck",
  "left_collar",
  "right_collar",
  "head",
  "left_shoulder",
  "right_shoulder",
  "left_elbow",
  "right_elbow",
  "left_wrist",
  "right_wrist",
)
SMPLX_HANDS = {"left_middle1": 28, "right_middle1": 43}
SMPLX_FINGERS = {
  f"{side}_{finger}{joint + 1}": first + 3 * index + joint
  for side, first in (("left", 25), ("right", 40))
  for index, finger in enumerate(("index", "middle", "pinky", "ring", "thumb"))
  for joint in range(3)
}
SMPLX_TO_WORLD = np.array([[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])


def download(root: Path) -> None:
  with tarfile.open(root / ARCHIVE) as archive:
    members = [
      member
      for member in archive.getmembers()
      if member.name in SEQUENCES.values() or member.name.startswith("data/captured_objects/")
    ]
    archive.extractall(root, members=members, filter="data")
  for split, name in SEQUENCES.items():
    folder = root / "sequences" / split
    folder.mkdir(parents=True, exist_ok=True)
    for sequence in _load_arrays(root / name).values():
      np.savez(folder / f"{sequence['seq_name']}.npz", **{key: np.asarray(value) for key, value in sequence.items()})
  text = root / "omomo_text_anno.zip"
  urllib.request.urlretrieve(TEXT_URL, text)
  with zipfile.ZipFile(text) as files:
    files.extractall(root / "text")


def _load_arrays(path: Path) -> dict:
  from joblib.numpy_pickle import NumpyArrayWrapper, NumpyUnpickler

  class PlainArray(NumpyArrayWrapper):
    def read_array(self, *args, **kwargs):
      if self.dtype.hasobject:
        raise pickle.UnpicklingError(f"{path.name} holds an array of Python objects")
      return super().read_array(*args, **kwargs)

  allowed = {
    ("numpy", "ndarray"),
    ("numpy", "dtype"),
    ("numpy.core.multiarray", "_reconstruct"),
    ("numpy._core.multiarray", "_reconstruct"),
    ("numpy.core.multiarray", "scalar"),
    ("numpy._core.multiarray", "scalar"),
  }

  class ArraysOnly(NumpyUnpickler):
    def find_class(self, module: str, name: str) -> type:
      if (module, name) == ("joblib.numpy_pickle", "NumpyArrayWrapper"):
        return PlainArray
      if (module, name) not in allowed:
        raise pickle.UnpicklingError(f"{path.name} names {module}.{name}, which is not an array type")
      return super().find_class(module, name)

  with path.open("rb") as handle:
    return ArraysOnly(str(path), handle, ensure_native_byte_order=True).load()


def takes(root: Path) -> list[Path]:
  return sorted((root / "sequences").glob("*/*.npz"))


def segment_name(path: Path) -> str:
  return path.stem


@cache
def smplx_model(path: Path) -> dict[str, np.ndarray]:
  if not path.exists():
    raise FileNotFoundError(f"{path} is missing: copy the SMPL-X model there, its license forbids redistribution")
  with np.load(path) as model:
    return {key: model[key] for key in ("v_template", "shapedirs", "J_regressor", "kintree_table")}


def smplx_human(
  model: dict[str, np.ndarray],
  betas: np.ndarray,
  poses: np.ndarray,
  trans: np.ndarray,
  fps: float,
  hands: dict[str, int] = SMPLX_HANDS,
) -> Human:
  names = list(SMPLX_JOINTS) + list(hands)
  indexes = list(range(len(SMPLX_JOINTS))) + list(hands.values())
  parents = np.array([-1, *(indexes.index(parent) for parent in model["kintree_table"][0, indexes[1:]])])
  vertices = model["v_template"] + model["shapedirs"][:, :, : len(betas)] @ betas
  rest_joints = model["J_regressor"][indexes] @ vertices

  local = np.tile(np.eye(3), (len(poses), len(names), 1, 1))
  local[:, : poses.shape[1]] = Rotation.from_rotvec(poses.reshape(-1, 3)).as_matrix().reshape(*poses.shape, 3)
  rotations = np.empty_like(local)
  positions = np.empty((len(poses), len(names), 3))
  rotations[:, 0], positions[:, 0] = local[:, 0], rest_joints[0] + trans
  for joint in range(1, len(names)):
    parent = parents[joint]
    rotations[:, joint] = rotations[:, parent] @ local[:, joint]
    positions[:, joint] = positions[:, parent] + rotations[:, parent] @ (rest_joints[joint] - rest_joints[parent])

  rest_pos = (rest_joints - rest_joints[0]) @ SMPLX_TO_WORLD.T
  rest_pos[:, 2] -= ((vertices - rest_joints[0]) @ SMPLX_TO_WORLD.T)[:, 2].min()
  return Human(
    skeleton="smplx",
    names=names,
    parents=parents,
    rest_pos=rest_pos,
    rest_quat=wxyz(np.broadcast_to(SMPLX_TO_WORLD, (len(names), 3, 3))),
    fps=fps,
    pos=positions,
    quat=wxyz(rotations),
    filled=np.zeros(len(poses), dtype=bool),
  )


def object_meshes(root: Path) -> dict[str, Path]:
  folder = root / "data" / "captured_objects"
  return {path.stem.replace("_cleaned_simplified", ""): path for path in sorted(folder.glob("*.obj"))}


def _objects(sequence: dict, root: Path) -> Objects:
  kind = str(sequence["seq_name"]).split("_")[1]
  parts = {kind: "obj"} if kind not in TWO_PARTS else {f"{kind}_top": "obj", f"{kind}_bottom": "obj_bottom"}
  meshes = object_meshes(root)
  pos, quat, valid, scale, center, size = [], [], [], [], [], []
  for part, key in parts.items():
    part_scale = sequence[f"{key}_scale"].reshape(-1).astype(np.float64)
    part_valid = part_scale > MIN_SCALE * np.median(part_scale)
    pos.append(np.where(part_valid[:, None], sequence[f"{key}_trans"].reshape(-1, 3), np.nan))
    quat.append(np.where(part_valid[:, None], wxyz(sequence[f"{key}_rot"].astype(np.float64)), np.nan))
    valid.append(part_valid)
    scale.append(np.median(part_scale[part_valid]))
    rows = [line.split()[1:4] for line in meshes[part].read_text().splitlines() if line.startswith("v ")]
    vertices = np.asarray(rows, dtype=np.float64) * scale[-1]
    center.append((vertices.min(axis=0) + vertices.max(axis=0)) / 2.0)
    size.append(vertices.max(axis=0) - vertices.min(axis=0))
  count, frames = len(parts), len(sequence["trans"])
  return Objects(
    names=list(parts),
    types=list(parts),
    pos=np.stack(pos),
    quat=np.stack(quat),
    valid=np.stack(valid),
    held_by=np.zeros((count, frames), dtype=np.uint8),
    box_center=np.stack(center),
    box_size=np.stack(size),
    markers=np.full((count, frames, 0, 3), np.nan),
    scale=np.asarray(scale),
  )


@cache
def _texts(root: Path) -> dict[str, str]:
  texts = {}
  for path in (root / "text").rglob("*.json"):
    texts.update(json.loads(path.read_text()))
  return texts


def labels(path: Path, root: Path) -> Labels:
  text = _texts(root).get(path.stem) or f"Move the {path.stem.split('_')[1]}."
  return Labels([(0.0, text)], path.stem, {"mirror": False, "keyword_ok": True}, path.parent.name)


def read_take(path: Path, root: Path) -> Take:
  with np.load(path) as data:
    sequence = dict(data)
  frames = len(sequence["trans"])
  model = smplx_model(root / "smplx" / f"SMPLX_{str(sequence['gender']).upper()}.npz")
  poses = np.concatenate([sequence["root_orient"][:, None], sequence["pose_body"].reshape(-1, 21, 3)], axis=1)
  human = smplx_human(
    model, sequence["betas"][0].astype(np.float64), poses.astype(np.float64), sequence["trans"].astype(np.float64), FPS
  )
  static = ("seq_name", "gender", "betas", "rest_offsets", "trans2joint")
  info = {key: str(sequence[key]) if sequence[key].dtype.kind == "U" else sequence[key].reshape(-1) for key in static}
  channels = {
    key: value.reshape(frames, -1)
    for key, value in sequence.items()
    if key not in static and value.ndim >= 1 and len(value) == frames
  }
  return Take(Base(info, channels, FPS), human, _objects(sequence, root), labels(path, root))
