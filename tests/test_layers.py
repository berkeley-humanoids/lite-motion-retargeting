from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from hypothesis import given, settings
from hypothesis import strategies as st
from scipy.spatial.transform import Rotation

from lite_motion_retargeting.human import BODY19, Human, Labels, Objects, wxyz
from lite_motion_retargeting.layers import motion_properties, read_human, write_human
from lite_motion_retargeting.recording import open_recording, read_recording
from lite_motion_retargeting.retarget import Solution, read_robot, write_robot
from lite_motion_retargeting.spans import read_spans, write_spans
from lite_motion_retargeting.viz import write_viz


def random_take(frames: int = 50, joints: int = 4, count: int = 2) -> tuple[Human, Objects]:
  rng = np.random.default_rng(0)
  human = Human(
    skeleton="lafan1",
    names=[f"joint{j}" for j in range(joints)],
    parents=np.array([-1, 0, 1, 1]),
    rest_pos=rng.normal(size=(joints, 3)),
    rest_quat=wxyz(Rotation.random(joints, rng).as_matrix()),
    fps=30.0,
    pos=rng.normal(size=(frames, joints, 3)),
    quat=wxyz(Rotation.random(frames * joints, rng).as_matrix()).reshape(frames, joints, 4),
    filled=rng.random(frames) < 0.2,
  )
  quat = wxyz(Rotation.random(count * frames, rng).as_matrix()).reshape(count, frames, 4)
  quat[1, 10:20] = np.nan
  objects = Objects(
    names=["box", "table"],
    types=["box", "table"],
    pos=rng.normal(size=(count, frames, 3)),
    quat=quat,
    valid=~np.isnan(quat[..., 0]),
    held_by=rng.integers(0, 4, (count, frames)).astype(np.uint8),
    box_center=rng.normal(size=(count, 3)),
    box_size=rng.random((count, 3)),
    markers=rng.normal(size=(count, frames, 3, 3)),
    state=rng.integers(0, 4, (count, frames)).astype(np.uint8),
  )
  return human, objects


def test_human_layer_round_trip(tmp_path: Path):
  human, objects = random_take()
  labels = Labels([(0.0, "walk")], "group", {"mirror": False, "keyword_ok": True})
  with open_recording(
    tmp_path, "human", "take", {"motion": motion_properties("test", human, objects, labels, 0.0)}
  ) as stream:
    write_human(stream, human, objects)
  read, read_objects = read_human(read_recording(tmp_path / "human" / "take.rrd"))
  assert read.names == human.names and read.skeleton == "lafan1" and read.fps == 30.0
  np.testing.assert_array_equal(read.parents, human.parents)
  np.testing.assert_array_equal(read.filled, human.filled)
  np.testing.assert_allclose(read.pos, human.pos, atol=1e-6)
  np.testing.assert_allclose(np.abs(np.sum(read.quat * human.quat, axis=-1)), 1.0, atol=1e-6)
  np.testing.assert_allclose(read.rest_pos, human.rest_pos, atol=1e-6)
  np.testing.assert_array_equal(np.isnan(read_objects.quat), np.isnan(objects.quat))
  np.testing.assert_array_equal(read_objects.held_by, objects.held_by)
  np.testing.assert_array_equal(read_objects.state, objects.state)
  np.testing.assert_allclose(read_objects.markers, objects.markers, atol=1e-6)


def test_span_table_round_trip(tmp_path: Path):
  rows = [
    {"rerun_segment_id": "b", "rerun_span_id": "b/0", "time:start": 0.0, "time:end": 2.5, "kind": "kept"},
    {"rerun_segment_id": "a", "rerun_span_id": "a/0", "time:start": 1.25, "time:end": 3.0, "kind": "dropped"},
  ]
  write_spans(tmp_path / "spans.parquet", rows)
  assert read_spans(tmp_path / "spans.parquet") == sorted(rows, key=lambda row: row["rerun_segment_id"])


@settings(max_examples=12, deadline=None)
@given(st.integers(0, 24), st.integers(0, 24), st.integers(0, 3))
def test_missing_boxes_and_span_object_names_round_trip(start, stop, count):
  human, objects = random_take(frames=25, joints=19)
  human.names = list(BODY19["lafan1"].values())
  human.parents = np.arange(19) - 1
  objects.quat[:, min(start, stop) : max(start, stop) + 1] = np.nan
  qpos = np.zeros((25, 9))
  qpos[:, 3] = 1
  solution = Solution(0.0, 0.8, 1.0, 0.0, qpos, [f"box{i}" for i in range(count)], {})
  with TemporaryDirectory() as folder:
    root = Path(folder)
    properties = {"motion": {"objects": 2}, "retargeting": {"scale": 0.8, "time_scale": 1.0}}
    with open_recording(root, "lite_pro", "test", properties) as stream:
      write_robot(stream, ["a", "b"], [solution])
    _, restored = read_robot(read_recording(root / "lite_pro/test.rrd"))
    assert restored[0].objects == solution.objects
    with open_recording(root, "viz", "test", properties) as stream:
      write_viz(stream, None, [], restored, [], human, objects, [(0.0, "move")], {})
    series = read_recording(root / "viz/test.rrd").series
    if not np.isfinite(objects.quat[..., 0]).any():
      assert "/viz/objects/boxes" not in series
      return
    for frame, values in enumerate(series["/viz/objects/boxes"]["quaternions"]):
      assert values.size == 4 * np.isfinite(objects.quat[:, frame, 0]).sum()
      assert np.isfinite(values).all()
