import numpy as np
from hypothesis import given, settings
from hypothesis import strategies as st

from lite_motion_retargeting.meshes import drawn_mesh, read_obj, shade
from lite_motion_retargeting.recording import open_recording, read_recording, timelines
from lite_motion_retargeting.viz import _write_objects

CUBE = """v 0 0 0\nv 2 0 0\nv 2 2 0\nv 0 2 0\nv 0 0 2\nv 2 0 2\nv 2 2 2\nv 0 2 2
f 1/1/1 4/2/1 3/3/1 2/4/1\nf 5 6 7 8\nf 1 2 6 5\nf 2//1 3//1 7//1 6//1\nf 3 4 8 7\nf 4 1 5 8
"""


def test_faces_with_more_corners_become_triangles():
  vertices, faces = read_obj(CUBE)
  assert vertices.shape == (8, 3) and faces.shape == (12, 3)
  corners = vertices[faces]
  volume = np.einsum("ij,ij->i", corners[:, 0], np.cross(corners[:, 1], corners[:, 2])).sum() / 6.0
  np.testing.assert_allclose(volume, 8.0)


def test_sharp_edges_keep_flat_sides():
  vertices, faces, normals = shade(*read_obj(CUBE))
  assert len(vertices) == 24
  np.testing.assert_allclose(np.abs(normals).max(axis=1), 1.0)
  np.testing.assert_allclose(np.einsum("ij,ij->i", normals, vertices - 1.0), 1.0)


def test_two_sides_of_a_sheet_are_drawn_once(tmp_path):
  mesh = tmp_path / "sheet.obj"
  mesh.write_text("v 0 0 0\nv 1 0 0\nv 1 1 0\nv 0 1 0\nf 1 2 3\nf 1 3 2\nf 3 1 4\nf 1 3 4\n")
  _, faces, normals, _ = drawn_mesh(mesh)
  assert len(faces) == 2
  np.testing.assert_allclose(normals, [[0.0, 0.0, 1.0]] * len(normals))


@settings(max_examples=10, deadline=None)
@given(st.floats(0.001, 100.0), st.floats(0.1, 1.0), st.integers(0, 9))
def test_shapes_have_the_size_of_the_box(tmp_path_factory, unit, scale, lost):
  from test_layers import random_take

  folder = tmp_path_factory.mktemp("shapes")
  (folder / "cube.obj").write_text(CUBE)
  _, objects = random_take(frames=10, count=2)
  objects.types = ["cube", "table"]
  objects.box_size = np.array([[2.0 * unit] * 3, [1.0, 2.0, 3.0]])
  objects.quat[0, lost] = np.nan
  with open_recording(folder, "viz", "take", {}) as stream:
    _write_objects(
      stream,
      timelines(np.arange(10) / 30.0),
      objects,
      np.arange(10),
      scale,
      np.zeros((10, 3)),
      {"cube": folder / "cube.obj"},
      (),
    )
  read = read_recording(folder / "viz/take.rrd")
  shape = np.asarray(read.static["/viz/objects/shapes/box"]["vertex_positions"]).reshape(-1, 3)
  np.testing.assert_allclose(np.ptp(shape, axis=0), 2.0 * unit * scale, rtol=1e-5)
  poses = read.series["/viz/objects/shapes/box"]
  scales = np.asarray(poses["scales"], dtype=float).reshape(10, 3)
  np.testing.assert_array_equal(scales, np.repeat(np.arange(10)[:, None] != lost, 3, axis=1))
  assert np.isfinite(np.asarray(poses["translations"], dtype=float)).all()
  # An object without a mesh stays a box.
  assert all(np.size(value) == 3 for value in read.series["/viz/objects/boxes"]["centers"])
