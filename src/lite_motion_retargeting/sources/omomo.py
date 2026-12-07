"""Reader of OMOMO sequences: one person moves one object, in SMPL-X.

OMOMO (Li et al., SIGGRAPH Asia 2023) holds 17 subjects who move 15 objects, 10 h at 30 Hz. The
release is a tarball on Google Drive, linked from https://github.com/lijiaman/omomo_release. The
code of that repo is MIT, and the repo states no terms for the data, so the data stays private.
Put the tarball at ``.cache/omomo/omomo_data.tar.gz`` yourself (``uvx gdown <file id>``), and
``uv run download --source omomo`` unpacks it with :func:`unpack_omomo`.

The tarball holds joblib pickles of 5,280 train and 602 test sequences, and a mesh of each
object. A sequence holds the SMPL-X body (gender, 16 betas, ``trans``, ``root_orient``,
``pose_body``), and the pose and the scale of its object: a vertex ``v`` of the mesh is at
``scale * R v + t`` in the world. The mop and the vacuum have a top and a bottom part, which move
apart. The world is z up, in metres, with the floor at ``z = 0``. The body comes from the SMPL-X
1.1 model of the gender of the subject, which places the joints of the release within 1 mm.
"""

import json
import pickle
import tarfile
import urllib.request
import zipfile
from functools import cache, lru_cache
from pathlib import Path

import numpy as np

from .. import CACHE_ROOT
from .base import Base
from .human import HumanClip, wxyz
from .robomocap import Objects
from .smplx import smplx_clip, smplx_model

OMOMO_ARCHIVE: str = "omomo_data.tar.gz"
OMOMO_FPS: int = 30

#: The sequence files of the release, by split. The release has no validation split.
OMOMO_SEQUENCES: dict[str, str] = {
    "train": "data/train_diffusion_manip_seq_joints24.p",
    "test": "data/test_diffusion_manip_seq_joints24.p",
}

#: The task text of 4,912 sequences, one JSON file each, in the repo of the release.
OMOMO_TEXT_URL: str = "https://github.com/lijiaman/omomo_release/raw/main/omomo_text_anno.zip"

#: The objects with two parts, and the keys of the bottom part.
_TWO_PARTS: frozenset[str] = frozenset({"mop", "vacuum"})

#: An object whose scale in a frame is under this fraction of its median scale has no pose there.
_MIN_SCALE: float = 0.5


def unpack_omomo(root: Path) -> None:
    """Write each sequence of the tarball into ``sequences/<split>/<name>.npz``, and fetch the task text.

    The meshes go to ``data/captured_objects/``. The sequence files are pickles, which can run
    code when they load, so :func:`_load_arrays` builds only numpy arrays from them.
    """
    with tarfile.open(root / OMOMO_ARCHIVE) as archive:
        members = [
            member for member in archive.getmembers()
            if member.name in OMOMO_SEQUENCES.values() or member.name.startswith("data/captured_objects/")
        ]
        archive.extractall(root, members=members, filter="data")
    for split, name in OMOMO_SEQUENCES.items():
        folder = root / "sequences" / split
        folder.mkdir(parents=True, exist_ok=True)
        for sequence in _load_arrays(root / name).values():
            np.savez(folder / f"{sequence['seq_name']}.npz", **{key: np.asarray(value) for key, value in sequence.items()})
    text = root / "omomo_text_anno.zip"
    urllib.request.urlretrieve(OMOMO_TEXT_URL, text)
    with zipfile.ZipFile(text) as files:
        files.extractall(root / "text")


def _load_arrays(path: Path) -> dict:
    """Load a joblib pickle that holds only numpy arrays, strings and numbers, and refuse any other type."""
    from joblib.numpy_pickle import NumpyArrayWrapper, NumpyUnpickler

    class PlainArray(NumpyArrayWrapper):
        def read_array(self, *args, **kwargs):
            if self.dtype.hasobject:
                raise pickle.UnpicklingError(f"{path.name} holds an array of Python objects.")
            return super().read_array(*args, **kwargs)

    allowed = {
        ("numpy", "ndarray"), ("numpy", "dtype"),
        ("numpy.core.multiarray", "_reconstruct"), ("numpy._core.multiarray", "_reconstruct"),
        ("numpy.core.multiarray", "scalar"), ("numpy._core.multiarray", "scalar"),
    }

    class ArraysOnly(NumpyUnpickler):
        def find_class(self, module: str, name: str) -> type:
            if (module, name) == ("joblib.numpy_pickle", "NumpyArrayWrapper"):
                return PlainArray
            if (module, name) not in allowed:
                raise pickle.UnpicklingError(f"{path.name} names {module}.{name}, which is not an array type.")
            return super().find_class(module, name)

    with path.open("rb") as handle:
        return ArraysOnly(str(path), handle, ensure_native_byte_order=True).load()


@lru_cache(maxsize=1)
def _sequence(path: Path) -> dict[str, np.ndarray]:
    """Return the arrays of a sequence file. ``uv run convert`` reads one sequence three times."""
    with np.load(path) as data:
        return dict(data)


def read_omomo_base(path: Path) -> Base:
    """Read a sequence for the base layer: the SMPL-X parameters as published.

    The pose and the scale of the object go to ``/base/objects``, from :func:`load_omomo_objects`.
    The base channels keep the centre of mass of the object, which the release also gives.
    """
    sequence = _sequence(path)
    frames = len(sequence["trans"])
    static = ("seq_name", "gender", "betas", "rest_offsets", "trans2joint")
    return Base(
        info={key: sequence[key].tolist() if sequence[key].dtype.kind == "U" else sequence[key].reshape(-1) for key in static},
        channels={key: sequence[key].reshape(frames, -1) for key in ("trans", "root_orient", "pose_body", "obj_com_pos")},
        rate=OMOMO_FPS,
    )


def load_omomo(path: Path) -> HumanClip:
    """Read the body of a sequence: the 22 body joints of SMPL-X and the base of each middle finger."""
    sequence = _sequence(path)
    model = smplx_model(CACHE_ROOT / "smplx" / f"SMPLX_{str(sequence['gender']).upper()}.npz")
    poses = np.concatenate([sequence["root_orient"][:, None], sequence["pose_body"].reshape(-1, 21, 3)], axis=1)
    return smplx_clip(model, sequence["betas"][0].astype(np.float64), poses, sequence["trans"], OMOMO_FPS, hands=True)


@cache
def object_meshes() -> dict[str, Path]:
    """Return the mesh file of each object part, such as ``largebox`` or ``mop_top``."""
    folder = CACHE_ROOT / "omomo" / "data" / "captured_objects"
    return {path.stem.replace("_cleaned_simplified", ""): path for path in sorted(folder.glob("*.obj"))}


@cache
def _mesh_vertices(part: str) -> np.ndarray:
    """Return the vertices ``(V, 3)`` of the mesh of an object part, in its own frame."""
    rows = [line.split()[1:4] for line in object_meshes()[part].read_text().splitlines() if line.startswith("v ")]
    return np.asarray(rows, dtype=np.float64)


def load_omomo_objects(path: Path) -> Objects:
    """Read the object of a sequence: one part, or the top and the bottom of the mop and the vacuum.

    The release has no hold labels, so ``held_by`` is zero.
    """
    sequence = _sequence(path)
    kind = str(sequence["seq_name"]).split("_")[1]
    parts = {kind: "obj"} if kind not in _TWO_PARTS else {f"{kind}_top": "obj", f"{kind}_bottom": "obj_bottom"}
    pos, quat, scale, center, size = [], [], [], [], []
    for part, key in parts.items():
        part_scale = sequence[f"{key}_scale"].reshape(-1).astype(np.float32)
        pos.append(sequence[f"{key}_trans"].reshape(-1, 3))
        quat.append(wxyz(sequence[f"{key}_rot"].astype(np.float64)))
        scale.append(part_scale)
        vertices = _mesh_vertices(part) * np.median(part_scale)
        center.append((vertices.min(axis=0) + vertices.max(axis=0)) / 2.0)
        size.append(vertices.max(axis=0) - vertices.min(axis=0))
    scale = np.stack(scale)
    valid = scale > _MIN_SCALE * np.median(scale, axis=1, keepdims=True)
    count, frames = valid.shape
    return Objects(
        names=tuple(parts),
        types=tuple(parts),
        pose_frames=("mesh",) * count,
        sources=("mocap",) * count,
        pos=np.where(valid[..., None], np.stack(pos), np.nan).astype(np.float32),
        quat=np.where(valid[..., None], np.stack(quat), np.nan).astype(np.float32),
        valid=valid,
        quality=valid.astype(np.uint8),
        held_by=np.zeros((count, frames), dtype=np.uint8),
        box_center=np.asarray(center, dtype=np.float32),
        box_size=np.asarray(size, dtype=np.float32),
        markers=np.full((count, frames, 0, 3), np.nan, dtype=np.float32),
        scale=scale,
    )


@cache
def omomo_texts() -> dict[str, str]:
    """Return the task text of each annotated sequence, by sequence name."""
    texts = {}
    for path in (CACHE_ROOT / "omomo" / "text").rglob("*.json"):
        texts.update(json.loads(path.read_text()))
    return texts
