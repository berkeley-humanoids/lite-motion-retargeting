import io
import pickle

import numpy as np
import pytest
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation

from lite_motion_retargeting.human import Human, Labels, Objects, wxyz
from lite_motion_retargeting.sources import parahome
from lite_motion_retargeting.sources.omomo import SMPLX_FINGERS, SMPLX_HANDS
from lite_motion_retargeting.spans import human_spans, kept_spans


def scene(pelvis: np.ndarray) -> tuple[Human, Objects]:
  frames = len(pelvis)
  pos = np.zeros((frames, 3, 3))
  pos[:, 0] = pelvis
  human = Human(
    skeleton="smplx",
    names=["pelvis", "left_ankle", "right_ankle"],
    parents=np.array([-1, 0, 0]),
    rest_pos=np.zeros((3, 3)),
    rest_quat=np.tile([1.0, 0.0, 0.0, 0.0], (3, 1)),
    fps=30.0,
    pos=pos,
    quat=np.tile([1.0, 0.0, 0.0, 0.0], (frames, 3, 1)),
    filled=np.zeros(frames, dtype=bool),
  )
  # The middle of the chair is 0.4 m along its own x axis, which points along the world y axis.
  turn = wxyz(Rotation.from_euler("z", 90, degrees=True).as_matrix()[None])
  objects = Objects(
    names=["cup_base", "chair_base"],
    types=["cup_base", "chair_base"],
    pos=np.zeros((2, frames, 3)),
    quat=np.broadcast_to(turn, (2, frames, 4)).copy(),
    valid=np.ones((2, frames), dtype=bool),
    held_by=np.zeros((2, frames), dtype=np.uint8),
    box_center=np.array([[0.0, 0.0, 0.0], [0.4, 0.0, 0.0]]),
    box_size=np.ones((2, 3)),
    markers=np.full((2, frames, 0, 3), np.nan),
  )
  return human, objects


def test_seated_needs_a_low_pelvis_above_the_chair():
  # People sit up to 0.41 m from the middle of the chair.
  places = np.array([[0.0, 0.4, 0.55], [0.0, 0.4, 0.95], [0.4, 0.0, 0.55], [0.0, 0.81, 0.60]])
  human, objects = scene(np.repeat(places, 60, axis=0))
  np.testing.assert_array_equal(parahome.seated(human, objects), np.repeat([True, False, False, True], 60))


def test_seated_ignores_short_pauses_and_dips():
  height = np.full(300, 0.95)
  height[10:15] = 0.55
  height[100:250] = 0.55
  height[150:160] = 0.95
  human, objects = scene(np.stack([np.zeros(300), np.full(300, 0.4), height], axis=1))
  assert np.flatnonzero(parahome.seated(human, objects)).tolist() == list(range(100, 250))


def test_seated_frames_split_the_kept_spans():
  human, _ = scene(np.zeros((300, 3)))
  seated = np.zeros(300, dtype=bool)
  seated[120:180] = True
  labels = Labels([(0.0, "Sit on chair.")], "p1", {}, dropped={"seated": seated})
  rows = human_spans("s1", human, labels)
  assert [row["reason"] for row in rows if row["kind"] == "dropped"] == ["seated"]
  np.testing.assert_allclose(kept_spans(rows)["s1"], [(0.0, 119 / 30), (6.0, 299 / 30)])


def test_simplified_mesh_keeps_the_hull():
  rng = np.random.default_rng(0)
  points = rng.normal(size=(4000, 3))
  points /= np.linalg.norm(points, axis=1, keepdims=True)
  faces = ConvexHull(points).simplices + 1
  text = "\n".join(f"v {x} {y} {z} 0.5 0.5 0.5" for x, y, z in points)
  text += "\n" + "\n".join(f"f {a}//{a} {b}//{b} {c}//{c}" for a, b, c in faces)
  rows = [line.split() for line in parahome.simplify_obj(text, 20).splitlines()]
  vertices = np.array([row[1:] for row in rows if row[0] == "v"], dtype=float)
  corners = np.array([row[1:] for row in rows if row[0] == "f"], dtype=int)
  assert len(vertices) < 1000 and corners.min() == 1 and corners.max() <= len(vertices)
  cell = np.linalg.norm(np.ptp(points, axis=0)) / 20
  np.testing.assert_allclose(vertices.max(axis=0), points.max(axis=0), atol=cell)


def test_simplified_sheet_keeps_both_sides():
  text = "\n".join(["v 0 0 0", "v 1 0 0", "v 0 1 0", "v 0 0 0.001", "v 1 0 0.001", "v 0 1 0.001", "f 1 3 2", "f 4 5 6"])
  faces = [line for line in parahome.simplify_obj(text, 10).splitlines() if line.startswith("f")]
  assert len(faces) == 2


@pytest.mark.parametrize("reader", [parahome._Arrays, parahome._Tensors, parahome._StorageParts])
def test_readers_refuse_code(reader):
  with pytest.raises(pickle.UnpicklingError):
    reader(io.BytesIO(pickle.dumps(print))).load()


def test_array_reader_round_trip():
  frames = {0: {"cup_base": np.eye(4)}, 1: {"cup_base": 2.0 * np.eye(4)}}
  data = pickle.dumps(frames, protocol=3).replace(b"numpy._core.multiarray", b"numpy.core.multiarray")
  read = parahome._Arrays(io.BytesIO(data)).load()
  np.testing.assert_array_equal(read[1]["cup_base"], frames[1]["cup_base"])


def test_finger_indexes_follow_smplx():
  assert sorted(SMPLX_FINGERS.values()) == list(range(25, 55))
  assert SMPLX_HANDS.items() <= SMPLX_FINGERS.items()
