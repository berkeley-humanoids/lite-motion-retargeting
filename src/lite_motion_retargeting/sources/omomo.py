"""OMOMO (Li et al., SIGGRAPH Asia 2023): 17 subjects move 15 objects, 10 h at 30 Hz, in SMPL-X.

The release is a tarball on Google Drive, linked from https://github.com/lijiaman/omomo_release. The repo states no
terms for the data, so the data stays private. Put the tarball at `<root>/omomo_data.tar.gz` (`uvx gdown <file id>`)
and the SMPL-X 1.1 models at `<root>/smplx/SMPLX_{FEMALE,MALE}.npz` (their license forbids redistribution).

The tarball holds joblib pickles of 5,280 train and 602 test sequences, and a mesh of each object. A sequence holds
the SMPL-X body (gender, 16 betas, `trans`, `root_orient`, `pose_body`) and the pose and scale of its object: a vertex
`v` of the mesh is at `scale * R v + t`. The mop and the vacuum have a top and a bottom part, which move apart. The
world is z up, in metres, with the floor at z = 0. The SMPL-X 1.1 model of the gender of the subject places the joints
of the release within 1 mm.
"""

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
# The release has no validation split.
SEQUENCES = {"train": "data/train_diffusion_manip_seq_joints24.p", "test": "data/test_diffusion_manip_seq_joints24.p"}
# The task text of 4,912 sequences, one JSON file each.
TEXT_URL = "https://github.com/lijiaman/omomo_release/raw/main/omomo_text_anno.zip"
# The objects with two parts.
TWO_PARTS = frozenset({"mop", "vacuum"})
# An object whose scale in a frame is under this fraction of its median scale has no pose there.
MIN_SCALE = 0.5

# The 22 body joints of SMPL-X, in the order of the model, then the base of each middle finger and its index in the
# model. OMOMO adds these two to the body joints. Its release has no finger pose, so the fingers keep the model pose.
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
# Rotation from SMPL-X model axes to world axes. The model stands along its +y, faces its +z and holds its left arm
# along its +x, and every joint has these axes in the T-pose: this is the rest rotation of every joint, facing +x.
SMPLX_TO_WORLD = np.array([[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])


def download(root: Path) -> None:
  """Unpack the tarball: each sequence into `sequences/<split>/<name>.npz`, the meshes into `data/captured_objects/`.

  The sequence files are pickles, which can run code when they load, so `_load_arrays` builds only numpy arrays.
  """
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
  """Load a joblib pickle that holds only numpy arrays, strings and numbers, and refuse any other type."""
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
  model: dict[str, np.ndarray], betas: np.ndarray, poses: np.ndarray, trans: np.ndarray, fps: float
) -> Human:
  """Return the SMPL-X body joints and the base of each middle finger, z up, metres.

  Args:
    model: The arrays of a SMPL-X model file.
    betas: (B,) shape coefficients.
    poses: (T, 22, 3) axis-angle rotation of each body joint.
    trans: (T, 3) move of the body.
    fps: Rate, Hz.
  """
  names = list(SMPLX_JOINTS) + list(SMPLX_HANDS)
  indexes = list(range(len(SMPLX_JOINTS))) + list(SMPLX_HANDS.values())
  parents = np.array([-1, *(indexes.index(parent) for parent in model["kintree_table"][0, indexes[1:]])])
  vertices = model["v_template"] + model["shapedirs"][:, :, : len(betas)] @ betas
  rest_joints = model["J_regressor"][indexes] @ vertices

  local = np.tile(np.eye(3), (len(poses), len(names), 1, 1))
  local[:, : poses.shape[1]] = Rotation.from_rotvec(poses.reshape(-1, 3)).as_matrix().reshape(*poses.shape, 3)
  rotations = np.empty_like(local)
  positions = np.empty((len(poses), len(names), 3))
  # The pelvis turns about its own joint, and `trans` moves it.
  rotations[:, 0], positions[:, 0] = local[:, 0], rest_joints[0] + trans
  for joint in range(1, len(names)):
    parent = parents[joint]
    rotations[:, joint] = rotations[:, parent] @ local[:, joint]
    positions[:, joint] = positions[:, parent] + rotations[:, parent] @ (rest_joints[joint] - rest_joints[parent])

  # The T-pose faces +x, with the pelvis above the origin and the lowest vertex on the floor.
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
  """Return the OBJ mesh of each object part, such as `largebox` or `mop_top`."""
  folder = root / "data" / "captured_objects"
  return {path.stem.replace("_cleaned_simplified", ""): path for path in sorted(folder.glob("*.obj"))}


def _objects(sequence: dict, root: Path) -> Objects:
  """Read the object of a sequence: one part, or the top and the bottom of the mop and the vacuum.

  The scale of a part is its median over the frames with a pose: the fit changes it by about 0.5% from frame to frame.
  The release has no hold labels, so `held_by` is zero.
  """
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
  """The text of the release labels the whole sequence; a sequence without text gets the name of its object.

  Each sequence is its own group, and its split comes from the release.
  """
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
