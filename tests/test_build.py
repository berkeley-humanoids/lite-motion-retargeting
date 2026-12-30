from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from hypothesis import given, settings
from hypothesis import strategies as st

from lite_motion_retargeting.scripts.build import merge_spans
from lite_motion_retargeting.sources import robomocap
from lite_motion_retargeting.spans import read_spans


@given(st.sets(st.integers(0, 4)))
@settings(max_examples=12, deadline=None)
def test_partial_rebuild_preserves_failed_and_unselected_spans(successful):
  with TemporaryDirectory() as folder:
    table = Path(folder) / "human.parquet"
    rows = [{"rerun_segment_id": str(i), "time:start": 0.0, "time:end": 1.0} for i in range(5)]
    merge_spans(table, rows)
    merge_spans(table, [{**rows[i], "time:end": 2.0} for i in successful])
    assert [r["time:end"] for r in read_spans(table)] == [2.0 if i in successful else 1.0 for i in range(5)]


@settings(max_examples=20, deadline=None)
@given(st.sampled_from([90, 120]), st.integers(0, 10), st.booleans())
def test_robomocap_warmup_uses_capture_clock(rate, leading, body1):
  with TemporaryDirectory() as folder:
    root = Path(folder)
    mocap = root / "raw/mocap"
    mocap.mkdir(parents=True)
    (root / "motions").mkdir()
    meta = root / "meta.json"
    meta.write_text('{"time_base": {"mocap_rate_hz": %d}}' % rate)
    np.savez(root / "motions/skeleton.npz", joint_names=["Hips"], offsets_m=[[0, 0, 1]])
    values = "0 0 0\n" * leading + "1 0 0\n" * rate + "0 0 0\n1 0 0\n"
    (mocap / f"Body{int(body1)}.bvh").write_text(
      "HIERARCHY\nROOT Hips\n{\nOFFSET 0 0 0\nCHANNELS 3 Xrotation Yrotation Zrotation\n}\nMOTION\n"
      f"Frames: {leading + rate + 2}\nFrame Time: 0.0333333\n{values}"
    )
    bvh = robomocap._bvh(meta)
    assert bvh.frame_time == 1 / rate
    np.testing.assert_array_equal(bvh.offsets, [[0, 0, 1]])
    kept = np.flatnonzero(np.isfinite(bvh.values).all(axis=1))
    np.testing.assert_array_equal(kept, np.arange(leading or round(rate / 4), leading + rate))


def test_single_worker_budget_and_failure_isolation(tmp_path, monkeypatch):
  import os

  from lite_motion_retargeting.scripts import build

  monkeypatch.setenv("ROTO_THREADS", "3")
  monkeypatch.setattr(os, "process_cpu_count", lambda: 24)
  observed = []

  def fail(job):
    observed.append(os.environ["ROTO_THREADS"])
    raise ValueError("bad take")

  monkeypatch.setattr(build, "source_layers", fail)
  job = build.Job("lafan1", "a", tmp_path / "a.bvh", tmp_path, tmp_path, ("human",))
  for threads in (None, 2):
    assert build.run_all([job], 8, "source", tmp_path, threads) == []
    assert os.environ["ROTO_THREADS"] == "3"
  assert observed == ["16", "2"]
  assert (tmp_path / "failed.txt").read_text().count("ValueError: bad take") == 2


def test_failed_source_does_not_resolve_an_old_recording(tmp_path, monkeypatch):
  from lite_motion_retargeting.scripts import build

  table = tmp_path / "spans/human.parquet"
  old = [{"rerun_segment_id": "a", "kind": "kept", "time:start": 0.0, "time:end": 5.0}]
  merge_spans(table, old)
  (tmp_path / "human").mkdir()
  (tmp_path / "human/a.rrd").touch()
  (tmp_path / "bvh").mkdir()
  (tmp_path / "bvh/a.bvh").write_text("invalid")
  monkeypatch.setattr(build, "write_assets", lambda *args: None)
  monkeypatch.setattr(build, "write_blueprint", lambda *args: None)
  attempted = []
  monkeypatch.setattr(build, "robot_layers", lambda job: attempted.append(job.segment))
  build.build(build.Build("lafan1", tmp_path, root=tmp_path))
  assert not attempted
  assert read_spans(table) == old
  assert "no MOTION section" in (tmp_path / "failed.txt").read_text()


def test_a_rebuilt_layer_keeps_the_version_that_solved_the_take(tmp_path, monkeypatch):
  from test_layers import random_take

  from lite_motion_retargeting.human import BODY19, Labels
  from lite_motion_retargeting.layers import motion_properties, write_human
  from lite_motion_retargeting.recording import open_recording, read_recording
  from lite_motion_retargeting.retarget import Solution, write_robot
  from lite_motion_retargeting.scripts import build

  human, _ = random_take(frames=25, joints=19)
  human.names = list(BODY19["lafan1"].values())
  human.parents = np.arange(19) - 1
  labels = Labels([(0.0, "Walk.")], "g", {"keyword_ok": True})
  motion = {"motion": motion_properties("lafan1", human, None, labels, 0.0)}
  solved = {"scale": 0.8, "time_scale": 1.0, "omniroto_commit": "the old one"}
  qpos = np.zeros((25, 9))
  qpos[:, 3] = 1
  with open_recording(tmp_path, "human", "take", motion) as stream:
    write_human(stream, human, None)
  with open_recording(tmp_path, "lite_pro", "take", {**motion, "retargeting": solved}) as stream:
    write_robot(stream, ["a", "b"], [Solution(0.0, 0.8, 1.0, 0.0, qpos, [], {"mode": "roto"})])
  monkeypatch.setattr(build, "robot_state", lambda: (None, [], None, None))
  monkeypatch.setattr(build, "span_fields", lambda *args: None)
  monkeypatch.setattr(build, "read_text", lambda path: [])
  monkeypatch.setattr(build, "write_viz", lambda *args: None)
  monkeypatch.setattr(build, "span_rows", lambda *args: [])
  build.robot_layers(build.Job("lafan1", "take", None, None, tmp_path, ("viz",)))
  viz = read_recording(tmp_path / "viz/take.rrd")
  assert viz.properties["retargeting"]["omniroto_commit"][0] == "the old one"
