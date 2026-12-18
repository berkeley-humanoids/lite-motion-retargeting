"""Place the scanned mesh of a RoboMoCap object from its markers.

The release fits the markers to the upright mesh. Most boxes have several such fits, with equally small errors, up to 45
degrees apart. So it has no mesh pose for 25% of the held time, and three of its poses are wrong: the common BigBox is
turned by 45 degrees, LittleBox2 is turned by 28, and LittleBox5 is 18 mm too high. LAYOUTS holds the fit that agrees
with what the markers do not show: for a LittleBox, the boxes that stand on it and under it, and for a BigBox and the
OpenBox, the head video.
"""

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist
from scipy.spatial.transform import Rotation

# mm. The marker centers of each layout in the mesh frame.
LAYOUTS = {
  "LittleBox": (
    ((-43.0, 91.1, 109.9), (-93.7, 8.3, 50.2), (93.3, -56.2, 128.1), (-5.0, -89.6, 99.0)),
    ((-3.3, -88.7, 130.5), (94.9, -14.7, 96.1), (-50.1, 90.9, 139.2), (-92.9, 12.2, 58.9)),
    ((36.9, -90.0, 97.3), (97.0, 32.4, 96.1), (9.7, 92.4, 131.5), (-95.2, 21.0, 45.5)),
  ),
  "BigBox": (
    ((-191.6, -155.6, 316.6), (-65.9, 38.1, 325.8), (211.2, -9.0, 99.6), (12.5, -164.9, 148.0)),
    ((-10.8, -105.2, 325.3), (196.7, 158.0, 315.7), (-210.9, -15.0, 137.8), (82.0, 160.4, 74.8)),
    ((195.7, 156.1, 317.9), (-22.3, 86.4, 321.4), (-210.6, -9.1, 129.0), (86.8, 160.7, 74.0)),
    ((67.2, -36.7, 328.1), (211.3, 11.8, 96.2), (-14.7, 162.8, 149.4), (-210.7, 2.3, 102.5)),
  ),
  "OpenBox": (
    (
      (309.7, -149.3, 115.9),
      (-67.1, 212.4, 111.9),
      (137.7, 207.6, 125.8),
      (-315.8, 13.4, 131.8),
      (-202.1, -198.9, 141.2),
      (205.2, -216.9, 135.2),
    ),
  ),
}
# m. The markers of a track agree with its layout within this distance. Two layouts differ by more.
MAX_ERROR = 0.010


def _spacing(points: np.ndarray) -> np.ndarray:
  return np.sort(cdist(points, points), axis=1)


def mesh_pose(kind: str, markers: np.ndarray) -> np.ndarray | None:
  """Return the (4, 4) pose of the mesh of `kind` in the frame of its (K, 3) markers, or None if no layout fits them."""
  markers = markers[~np.isnan(markers).any(axis=1)]
  for layout in np.asarray(LAYOUTS.get(kind, ())) / 1000.0:
    if len(layout) != len(markers):
      continue
    # The order of the markers changes between sessions. The distances to the other markers identify each one.
    layout = layout[linear_sum_assignment(cdist(_spacing(markers), _spacing(layout)))[1]]
    rotation, _ = Rotation.align_vectors(markers - markers.mean(axis=0), layout - layout.mean(axis=0))
    shift = markers.mean(axis=0) - rotation.apply(layout.mean(axis=0))
    if np.linalg.norm(rotation.apply(layout) + shift - markers, axis=1).max() < MAX_ERROR:
      pose = np.eye(4)
      pose[:3, :3], pose[:3, 3] = rotation.as_matrix(), shift
      return pose
  return None
