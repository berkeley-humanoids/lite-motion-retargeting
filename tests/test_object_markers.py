"""The mesh pose comes back from the markers of a layout, in any order, and other markers give none."""

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from lite_motion_retargeting.sources.object_markers import LAYOUTS, mesh_pose


@pytest.mark.parametrize("kind, index", [(kind, index) for kind in LAYOUTS for index in range(len(LAYOUTS[kind]))])
def test_the_pose_does_not_depend_on_the_marker_order(kind: str, index: int):
  rng = np.random.default_rng(index)
  layout = np.array(LAYOUTS[kind][index]) / 1000.0
  rotation, shift = Rotation.random(rng=rng), rng.normal(size=3)
  markers = rotation.apply(rng.permutation(layout)) + shift + rng.normal(scale=0.001, size=layout.shape)
  pose = mesh_pose(kind, markers)
  np.testing.assert_allclose(pose[:3, :3], rotation.as_matrix(), atol=0.03)
  np.testing.assert_allclose(pose[:3, 3], shift, atol=0.01)


def test_markers_of_no_layout_give_no_pose():
  layout = np.array(LAYOUTS["LittleBox"][0]) / 1000.0
  assert mesh_pose("LittleBox", layout * [-1.0, 1.0, 1.0]) is None
  assert mesh_pose("LittleBox", layout + [[0.03, 0.0, 0.0], [0.0] * 3, [0.0] * 3, [0.0] * 3]) is None
  assert mesh_pose("LittleBox", layout[:3]) is None
  assert mesh_pose("Table", layout) is None
