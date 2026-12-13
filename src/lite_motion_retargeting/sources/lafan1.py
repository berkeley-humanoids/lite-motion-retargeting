"""LAFAN1 (Ubisoft La Forge): 77 BVH takes of 5 actors, 22 joints, 30 Hz, y up, centimetres. CC BY-NC-ND 4.0."""

import re
import urllib.request
import zipfile
from pathlib import Path

import numpy as np

from ..human import Human, Labels, Take, rest_positions, wxyz
from .bvh import BVH_TO_WORLD, bvh_base, forward_kinematics, read_bvh

URL = "https://media.githubusercontent.com/media/ubisoft/ubisoft-laforge-animation-dataset/master/lafan1/lafan1.zip"

# rad. In a flat stance, a LAFAN1 foot bone, from the ankle to the ball of the foot, points this far below the
# horizontal: the median over the T-pose at the start of every take.
FOOT_PITCH = np.radians(20.0)


def download(root: Path) -> None:
  root.mkdir(parents=True, exist_ok=True)
  archive = root / "lafan1.zip"
  urllib.request.urlretrieve(URL, archive)
  with zipfile.ZipFile(archive) as files:
    for name in files.namelist():
      if name.endswith(".bvh"):
        (root / "bvh").mkdir(exist_ok=True)
        (root / "bvh" / Path(name).name).write_bytes(files.read(name))
  archive.unlink()


def takes(root: Path) -> list[Path]:
  return sorted((root / "bvh").glob("*.bvh"))


def segment_name(path: Path) -> str:
  return path.stem


def _frame(x: np.ndarray, y: np.ndarray) -> np.ndarray:
  """Return the rotation whose x axis is `x` and whose y axis is `y` made orthogonal to it."""
  x = x / np.linalg.norm(x)
  y = y - x * (x @ y)
  y = y / np.linalg.norm(y)
  return np.stack([x, y, np.cross(x, y)], axis=1)


def rest_rotations() -> dict[str, np.ndarray]:
  """Return the world rotation of each LAFAN1 joint in the T-pose, facing +x.

  A LAFAN1 joint points its bone along its own +x. Its +y points forward along the trunk and the legs, and backward
  along the arms. The T-pose at the start of every take matches this to within a few degrees.
  """
  forward, left, up = np.eye(3)
  foot = np.array([np.cos(FOOT_PITCH), 0.0, -np.sin(FOOT_PITCH)])
  rest = {name: _frame(up, forward) for name in ("Hips", "Spine", "Spine1", "Spine2", "Neck", "Head")}
  for side, out in (("Left", left), ("Right", -left)):
    rest[f"{side}UpLeg"] = rest[f"{side}Leg"] = _frame(-up, forward)
    rest[f"{side}Foot"] = _frame(foot, up)
    rest[f"{side}Toe"] = _frame(forward, up)
    for bone in ("Shoulder", "Arm", "ForeArm", "Hand"):
      rest[f"{side}{bone}"] = _frame(out, -forward)
  return rest


def labels(path: Path) -> Labels:
  """LAFAN1 has no text, so the action of the take name, `<action><n>_subject<k>`, labels the whole take."""
  action = re.match(r"[A-Za-z]+", path.stem).group()
  words = re.sub(r"(?<!^)(?=[A-Z])", " ", action).lower()
  return Labels([(0.0, words)], path.stem, {"mirror": False, "keyword_ok": True})


def read_take(path: Path, root: Path) -> Take:
  bvh = read_bvh(path)
  rotations, positions = forward_kinematics(bvh, bvh.values, BVH_TO_WORLD)
  rest = rest_rotations()
  rest_rotation = np.stack([rest[name] for name in bvh.names])
  floor = [bvh.names.index(name) for name in ("LeftToe", "RightToe")]
  human = Human(
    skeleton="lafan1",
    names=bvh.names,
    parents=bvh.parents,
    rest_pos=rest_positions(bvh.parents, bvh.offsets, rest_rotation, floor),
    rest_quat=wxyz(rest_rotation),
    fps=round(1.0 / bvh.frame_time),
    pos=positions,
    quat=wxyz(rotations),
    filled=np.zeros(len(positions), dtype=bool),
  )
  return Take(bvh_base(bvh, 0, len(positions)), human, None, labels(path))
