import collections
import io
import json
import pickle
import urllib.request
import zipfile
from functools import cache, partial
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from ..cleanup import plant_feet, smooth_poses
from ..human import Base, Human, Labels, Objects, Take, wxyz
from ..spans import fill_jumps, longer
from .omomo import SMPLX_FINGERS, smplx_human, smplx_model

FPS = 30
DRIVE_URL = "https://drive.usercontent.google.com/download?id={}&export=download&confirm=t"
FILES = {
  "seq.zip": "10MYSSM2H7f6g2n9nnXta48qmAhZ7r4yd",
  "smplx_seq.zip": "1Zzj-umCtpcU4QmI4vSjlPShOSHL5sZMX",
  "scan.zip": "1-OuWvVFOFCEhut7J2t1kNbr5jv78QNFP",
  "metadata.json": "1jPRCsotiep0nElHgyLQNjlkHsWgHbjhi",
}
NATIVE = (
  "joint_positions",
  "head_tips",
  "body_global_transform",
  "body_joint_orientations",
  "hand_joint_orientations",
)
STATIC = ("gender", "betas", "object_names")

# omniroto takes an object as its convex hull, so furniture with a space that a person reaches into stays out.
SOLVED_OBJECTS = frozenset(
  {
    "book_base",
    "bowl_base",
    "cup_base",
    "cuttingboard_base",
    "kettle_base",
    "knife_base",
    "laptop_base",
    "laptop_part1",
    "pan_base",
    "pot_base",
    "potlid_base",
    "salt_base",
  }
)
CHAIR = "chair_base"
SEAT_REACH = 0.45
SEATED_HEIGHT = 0.72
SEAT_PAUSE = 1.0
CUTOFF = 5.0
MESH_CELLS = 100


class _Arrays(pickle.Unpickler):
  allowed = {
    ("numpy", "ndarray"),
    ("numpy", "dtype"),
    ("numpy.core.multiarray", "_reconstruct"),
    ("numpy.core.multiarray", "scalar"),
  }

  def find_class(self, module: str, name: str) -> type:
    if (module, name) not in self.allowed:
      raise pickle.UnpicklingError(f"the file names {module}.{name}, which is not an array type")
    return super().find_class(module.replace("numpy.core", "numpy._core"), name)


class _StorageParts(pickle.Unpickler):
  dtypes = {"FloatStorage": "<f4", "DoubleStorage": "<f8", "LongStorage": "<i8"}

  def find_class(self, module: str, name: str) -> str:
    if module != "torch" or name not in self.dtypes:
      raise pickle.UnpicklingError(f"the file names {module}.{name}, which is not a tensor storage")
    return self.dtypes[name]

  def persistent_load(self, pid: tuple) -> tuple:
    return pid


def _storage(data: bytes) -> np.ndarray:
  file = io.BytesIO(data)
  # The legacy torch.save format: magic number, protocol, system info, storage, storage keys, then the raw values.
  _, _, _, (_, dtype, *_), _ = (_StorageParts(file).load() for _ in range(5))
  count = int.from_bytes(file.read(8), "little")
  return np.frombuffer(file.read(), dtype=dtype, count=count)


def _tensor(storage: np.ndarray, offset: int, size: tuple, stride: tuple, *_) -> np.ndarray:
  steps = [step * storage.itemsize for step in stride]
  return np.lib.stride_tricks.as_strided(storage[offset:], size, steps).copy()


class _Tensors(pickle.Unpickler):
  """Read pickled CPU tensors as arrays without torch, which can only load this format by running its pickles."""

  allowed = {
    ("torch.storage", "_load_from_bytes"): _storage,
    ("torch._utils", "_rebuild_tensor_v2"): _tensor,
    ("collections", "OrderedDict"): collections.OrderedDict,
  }

  def find_class(self, module: str, name: str):
    if (module, name) not in self.allowed:
      raise pickle.UnpicklingError(f"the file names {module}.{name}, which is not a tensor type")
    return self.allowed[module, name]


def simplify_obj(text: str, cells: int = MESH_CELLS) -> str:
  """Merge the vertices in each cell of a grid with `cells` cells along the diagonal of the mesh."""
  lines = [line.split() for line in text.splitlines()]
  vertices = np.asarray([line[1:4] for line in lines if line and line[0] == "v"], dtype=np.float64)
  faces = np.asarray([[corner.split("/")[0] for corner in line[1:4]] for line in lines if line and line[0] == "f"])
  low = vertices.min(axis=0)
  cell = np.linalg.norm(vertices.max(axis=0) - low) / cells
  _, merged, count = np.unique(((vertices - low) / cell).astype(int), axis=0, return_inverse=True, return_counts=True)
  merged = merged.reshape(-1)
  centers = np.stack([np.bincount(merged, vertices[:, axis]) for axis in range(3)], axis=1) / count[:, None]
  faces = merged[faces.astype(int) - 1]
  whole = (faces != np.roll(faces, 1, axis=1)).all(axis=1)
  faces = faces[whole]
  # Start each face at its lowest vertex. The two sides of a thin sheet keep their opposite windings.
  turns = (faces.argmin(axis=1)[:, None] + np.arange(3)) % 3
  faces = np.unique(np.take_along_axis(faces, turns, axis=1), axis=0)
  rows = [f"v {x:.5f} {y:.5f} {z:.5f}" for x, y, z in centers]
  rows += [f"f {a} {b} {c}" for a, b, c in faces + 1]
  return "\n".join(rows) + "\n"


def _convert_mesh(root: Path, name: str) -> None:
  _, kind, _, part = name.split("/")
  with zipfile.ZipFile(root / "scan.zip") as archive:
    text = archive.read(name).decode()
  (root / "objects" / f"{kind}_{part}").write_text(simplify_obj(text))


def _convert_sequence(root: Path, name: str) -> None:
  with zipfile.ZipFile(root / "seq.zip") as archive:
    native = {key: _Arrays(io.BytesIO(archive.read(f"seq/{name}/{key}.pkl"))).load() for key in NATIVE}
    placed = _Arrays(io.BytesIO(archive.read(f"seq/{name}/object_transformations.pkl"))).load()
    texts = archive.read(f"seq/{name}/text_annotation.json")
  with zipfile.ZipFile(root / "smplx_seq.zip") as archive:
    pose = _Tensors(io.BytesIO(archive.read(f"smplx_seq/{name}/smplx_pose.pkl"))).load()
    shape = _Tensors(io.BytesIO(archive.read(f"smplx_seq/{name}/smplx_params.pkl"))).load()
  frames = len(pose["transl"])
  objects = sorted({part for parts in placed.values() for part in parts})
  transforms = np.full((frames, len(objects), 4, 4), np.nan, dtype=np.float32)
  for frame, parts in placed.items():
    for part, transform in parts.items():
      transforms[frame, objects.index(part)] = transform
  np.savez(
    root / "sequences" / f"{name}.npz",
    gender=np.str_(shape["gender"]),
    betas=shape["beta"].reshape(-1),
    trans=pose["transl"],
    root_orient=pose["global_orient"],
    pose_body=pose["body_pose"],
    pose_hand=pose["hand_pose"],
    object_names=np.asarray(objects),
    object_transforms=transforms,
    **native,
  )
  (root / "sequences" / f"{name}.json").write_bytes(texts)


def download(root: Path) -> None:
  for folder in ("sequences", "objects"):
    (root / folder).mkdir(parents=True, exist_ok=True)
  for name, key in FILES.items():
    if not (root / name).exists():
      part = root / f"{name}.part"
      urllib.request.urlretrieve(DRIVE_URL.format(key), part)
      part.replace(root / name)
  with zipfile.ZipFile(root / "scan.zip") as archive:
    meshes = [name for name in archive.namelist() if name.endswith(".obj")]
  names = [name for performer in _performers(root).values() for name in performer]
  with Pool() as pool:
    pool.map(partial(_convert_mesh, root), meshes, chunksize=1)
    pool.map(partial(_convert_sequence, root), names, chunksize=1)


def takes(root: Path) -> list[Path]:
  return sorted((root / "sequences").glob("*.npz"))


def segment_name(path: Path) -> str:
  return path.stem


def object_meshes(root: Path) -> dict[str, Path]:
  return {path.stem: path for path in sorted((root / "objects").glob("*.obj"))}


@cache
def _performers(root: Path) -> dict[str, list[str]]:
  return json.loads((root / "metadata.json").read_text())


@cache
def _box(mesh: Path) -> tuple[np.ndarray, np.ndarray]:
  rows = [line.split()[1:4] for line in mesh.read_text().splitlines() if line.startswith("v ")]
  vertices = np.asarray(rows, dtype=np.float64)
  low, high = vertices.min(axis=0), vertices.max(axis=0)
  return (low + high) / 2.0, high - low


def _objects(names: list[str], transforms: np.ndarray, root: Path) -> Objects:
  transforms = np.swapaxes(transforms, 0, 1).astype(np.float64)
  count, frames = transforms.shape[:2]
  valid = np.isfinite(transforms).all(axis=(2, 3))
  quat = np.full((count, frames, 4), np.nan)
  quat[valid] = wxyz(transforms[valid][:, :3, :3])
  center, size = zip(*(_box(object_meshes(root)[name]) for name in names))
  return Objects(
    names=names,
    types=names,
    pos=transforms[..., :3, 3],
    quat=quat,
    valid=valid,
    held_by=np.zeros((count, frames), dtype=np.uint8),
    box_center=np.stack(center),
    box_size=np.stack(size),
    markers=np.full((count, frames, 0, 3), np.nan),
  )


def seated(human: Human, objects: Objects) -> np.ndarray:
  """The frames in which the chair carries the person: the pelvis is low, right above the middle of the chair."""
  chair = objects.names.index(CHAIR)
  turn = objects.quat[chair]
  w, xyz = turn[:, :1], turn[:, 1:]
  center = objects.box_center[chair]
  middle = objects.pos[chair] + center + 2.0 * np.cross(xyz, np.cross(xyz, center) + w * center)
  pelvis = human.pos[:, human.names.index("pelvis")]
  ankles = human.pos[:, [human.names.index(f"{side}_ankle") for side in ("left", "right")], 2].min(axis=1)
  above = np.linalg.norm((pelvis - middle)[:, :2], axis=1) < SEAT_REACH
  low = above & (pelvis[:, 2] - np.percentile(ankles, 5) < SEATED_HEIGHT)
  pause = round(SEAT_PAUSE * human.fps)
  return longer(~longer(~low, pause), pause // 2)


def labels(path: Path, root: Path, dropped: dict[str, np.ndarray]) -> Labels:
  actions = []
  for frames, text in json.loads(path.with_suffix(".json").read_text()).items():
    start, end = map(int, frames.split())
    actions.append((start / FPS, end / FPS, f"{text}."))
  actions.sort()
  performer = next(name for name, sequences in _performers(root).items() if path.stem in sequences)
  return Labels(
    text=[(start, text) for start, _, text in actions],
    group=performer,
    flags={"mirror": False, "keyword_ok": True},
    trials=actions,
    properties={"performer": performer},
    dropped=dropped,
  )


def read_take(path: Path, root: Path) -> Take:
  with np.load(path) as data:
    sequence = dict(data)
  frames = len(sequence["trans"])
  poses = np.concatenate(
    [sequence[key].reshape(frames, -1, 3) for key in ("root_orient", "pose_body", "pose_hand")], axis=1
  )
  human = smplx_human(
    smplx_model(root / "smplx" / f"SMPLX_{str(sequence['gender']).upper()}.npz"),
    sequence["betas"].astype(np.float64),
    poses.astype(np.float64),
    sequence["trans"].astype(np.float64),
    FPS,
    SMPLX_FINGERS,
  )
  # The fits jitter by 1 to 2 mm above 5 Hz. The joints of the release do not.
  human = smooth_poses(fill_jumps(human), CUTOFF)
  names = sequence["object_names"].tolist()
  objects = _objects(names, sequence["object_transforms"], root)
  info = {"gender": str(sequence["gender"]), "betas": sequence["betas"], "object_names": names}
  channels = {key: value.reshape(frames, -1) for key, value in sequence.items() if key not in STATIC}
  dropped = {"seated": seated(human, objects)}
  return Take(Base(info, channels, FPS), plant_feet(human), objects, labels(path, root, dropped))
