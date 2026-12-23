import struct
from pathlib import Path

import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st
from rerun.chunk import RrdReader

from lite_motion_retargeting.human import matrices
from lite_motion_retargeting.recording import open_recording, read_recording
from lite_motion_retargeting.retarget import Solution
from lite_motion_retargeting.sources import mmd
from lite_motion_retargeting.sources.vmd_camera import camera_pose, read_camera_keys, sample_camera
from lite_motion_retargeting.viz import (
  AUDIO,
  CAMERA,
  LENS,
  write_audio,
  write_blueprint,
  write_camera,
  write_camera_blueprint,
)

LINEAR = bytes([20, 107, 20, 107] * 6)
angle = st.floats(-3.0, 3.0)


def write_camera_vmd(path: Path, keys: list[tuple], curve: bytes = LINEAR, orthographic: bool = False) -> None:
  data = (
    b"Vocaloid Motion Data 0002".ljust(30, b"\0") + b"camera".ljust(20, b"\0") + struct.pack("<3I", 0, 0, len(keys))
  )
  for frame, distance, target, angles, fov in keys:
    data += struct.pack("<I7f", frame, distance, *target, *angles) + curve + struct.pack("<IB", fov, orthographic)
  path.parent.mkdir(exist_ok=True)
  path.write_bytes(data)


def test_rest_camera_looks_at_the_face_of_the_dancer():
  pos, rotation = camera_pose(np.array([[0.0, 10.0, 0.0, 0.0, 0.0, 0.0, -45.0, 30.0]]))
  np.testing.assert_allclose(pos[0], [45.0, 0.0, 10.0], atol=1e-9)
  np.testing.assert_allclose(rotation[0].T, [[0.0, 1.0, 0.0], [0.0, 0.0, -1.0], [-1.0, 0.0, 0.0]], atol=1e-9)


@given(st.tuples(angle, angle, angle), st.tuples(angle, angle, angle), st.floats(-50.0, 5.0))
def test_pose_matches_the_yaw_pitch_roll_matrix_of_babylon_mmd(target, angles, distance):
  pitch, yaw, roll = -np.array(angles)

  def turn(a: float, i: int, j: int) -> np.ndarray:
    matrix = np.eye(3)
    matrix[i, i] = matrix[j, j] = np.cos(a)
    matrix[i, j], matrix[j, i] = np.sin(a), -np.sin(a)
    return matrix

  # Row vectors in the left-handed y-up frame of MMD: v @ roll(z) @ pitch(x) @ yaw(y).
  matrix = turn(roll, 0, 1) @ turn(pitch, 1, 2) @ turn(yaw, 2, 0)
  to_world = np.array([[0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [-1.0, 0.0, 0.0]])
  pos, rotation = camera_pose(np.array([[*target, *angles, distance, 30.0]]))
  np.testing.assert_allclose(pos[0], (np.array(target) + [0.0, 0.0, distance] @ matrix) @ to_world, atol=1e-6)
  np.testing.assert_allclose(rotation[0, :, 2], [0.0, 0.0, 1.0] @ matrix @ to_world, atol=1e-6)
  np.testing.assert_allclose(-rotation[0, :, 1], [0.0, 1.0, 0.0] @ matrix @ to_world, atol=1e-6)
  assert np.linalg.det(rotation[0]) > 0.99


def test_successive_keys_cut_and_other_keys_ease(tmp_path: Path):
  keys = [
    (0, 0.0, (0, 0, 0), (0, 0, 0), 30),
    (10, 0.0, (10, 0, 0), (0, 0, 0), 30),
    (11, 0.0, (50, 0, 0), (0, 0, 0), 60),
  ]
  write_camera_vmd(tmp_path / "camera.vmd", keys)
  values = sample_camera(read_camera_keys(tmp_path / "camera.vmd"), np.array([0.0, 5.0, 10.0, 10.6, 11.0, 99.0]))
  np.testing.assert_allclose(values[:, 0], [0.0, 5.0, 10.0, 10.0, 50.0, 50.0], atol=1e-6)
  np.testing.assert_allclose(values[:, 7], [30.0, 30.0, 30.0, 30.0, 60.0, 60.0], atol=1e-6)


def test_curve_bytes_are_x1_x2_y1_y2(tmp_path: Path):
  keys = [(0, 0.0, (0, 0, 0), (0, 0, 0), 30), (10, 0.0, (1, 1, 0), (0, 0, 0), 30)]
  write_camera_vmd(tmp_path / "camera.vmd", keys, bytes([127, 127, 0, 0]) + LINEAR[4:])
  values = sample_camera(read_camera_keys(tmp_path / "camera.vmd"), np.array([5.0]))
  assert values[0, 0] < 0.1 and abs(values[0, 1] - 0.5) < 1e-6


def test_bad_camera_files_fail(tmp_path: Path):
  write_camera_vmd(tmp_path / "empty.vmd", [])
  write_camera_vmd(tmp_path / "flat.vmd", [(0, -45.0, (0, 0, 0), (0, 0, 0), 30)], orthographic=True)
  for name in ("empty", "flat"):
    with pytest.raises(ValueError):
      read_camera_keys(tmp_path / f"{name}.vmd")


def test_camera_made_for_another_cut_of_the_song_is_retimed(tmp_path: Path):
  keys = [(0, 0.0, (0, 0, 0), (0, 0, 0), 30), (100, 0.0, (100, 0, 0), (0, 0, 0), 30)]
  write_camera_vmd(tmp_path / "cameras" / "live.vmd", keys)
  (tmp_path / "live.json").write_text('{"camera_start": 30, "camera_rate": 0.5}')
  camera = mmd.read_camera(tmp_path, "live", np.array([0.0, 1.0, 2.0, 3.0]))
  np.testing.assert_allclose(camera.pos[:, 1], np.array([0.0, 0.0, 15.0, 30.0]) * mmd.UNIT, atol=1e-6)


def test_camera_layer_scales_with_the_robot(tmp_path: Path):
  write_camera_vmd(tmp_path / "cameras" / "dance.vmd", [(0, -40.0, (0, 20, 0), (0, 0, 0), 60)])
  assert mmd.read_camera(tmp_path, "other", np.zeros(1)) is None
  assert mmd.takes(tmp_path) == []
  (tmp_path / "raised.json").write_text('{"camera_height": 2.0}')
  write_camera_vmd(tmp_path / "cameras" / "raised.vmd", [(0, -40.0, (0, 18, 0), (0, 0, 0), 60)])
  time = np.arange(101) / 50.0
  camera = mmd.read_camera(tmp_path, "dance", time)
  np.testing.assert_allclose(mmd.read_camera(tmp_path, "raised", time).pos, camera.pos, atol=1e-9)
  solutions = [Solution(start, 0.5, 2.0, floor, np.zeros((10, 7)), [], {}) for start, floor in ((0.5, 0.1), (1.0, 0.3))]
  with open_recording(tmp_path, "camera", "dance", {}) as stream:
    write_camera(stream, solutions, time, camera)
  recording = read_recording(tmp_path / "camera" / "dance.rrd")
  series, lens = recording.series[CAMERA], recording.series[LENS]
  np.testing.assert_allclose(series["time"], 2.0 * time, atol=1e-6)
  np.testing.assert_allclose(series["translation"][[0, 60]], [[1.3, 0, 0.6], [1.3, 0, 0.5]], atol=1e-6)
  quat = series["quaternion"][0][[3, 0, 1, 2]]
  np.testing.assert_allclose(matrices(quat)[:, 2], [-1.0, 0.0, 0.0], atol=1e-6)
  image_from_camera, height = lens["image_from_camera"][0], lens["resolution"][0][1]
  np.testing.assert_allclose(2.0 * np.degrees(np.arctan(height / 2.0 / image_from_camera[4])), 60.0, atol=1e-4)
  np.testing.assert_allclose(image_from_camera[6:], [height * 8 / 9, height / 2.0, 1.0], atol=1e-3)
  write_camera_blueprint(tmp_path)
  assert (tmp_path / "camera.rbl").stat().st_size > 0


def test_audio_layer_holds_the_file_at_its_start(tmp_path: Path):
  (tmp_path / "audio").mkdir()
  (tmp_path / "audio" / "dance.wav").write_bytes(b"RIFF....WAVE")
  (tmp_path / "dance.json").write_text('{"audio_start": 1.5}')
  assert mmd.read_audio(tmp_path, "other") is None
  audio = mmd.read_audio(tmp_path, "dance")
  assert (audio.path.name, audio.start) == ("dance.wav", 1.5)
  solutions = [Solution(0.0, 0.5, 1.0, 0.0, np.zeros((10, 7)), [], {})]
  with open_recording(tmp_path / "out", "audio", "dance", {}) as stream:
    write_audio(stream, solutions, audio)
  series = read_recording(tmp_path / "out" / "audio" / "dance.rrd").series[AUDIO]
  np.testing.assert_allclose(series["time"], [1.5])
  assert bytes(np.asarray(series["blob"][0], dtype=np.uint8)) == b"RIFF....WAVE"
  assert list(series["media_type"][0]) == ["audio/wav"]
  (tmp_path / "audio" / "dance.mp3").write_bytes(b"")
  with pytest.raises(ValueError):
    mmd.read_audio(tmp_path, "dance")


def test_only_a_dataset_with_music_shows_it(tmp_path: Path):
  for write, name in ((write_blueprint, "blueprint.rbl"), (write_camera_blueprint, "camera.rbl")):
    sizes = []
    for dataset in (tmp_path / "silent", tmp_path / "music"):
      (dataset / "audio").mkdir(parents=True, exist_ok=True) if dataset.name == "music" else dataset.mkdir(
        exist_ok=True
      )
      write(dataset)
      reader = RrdReader(dataset / name)
      views = {str(chunk.entity_path) for chunk in reader.stream(store=reader.blueprints()[0])}
      sizes.append(sum(path.startswith("/view/") and path.count("/") == 2 for path in views))
    assert sizes[1] == sizes[0] + 1
