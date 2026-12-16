"""A kept span runs through the trials and the resets, which have their own rows."""

import numpy as np

from lite_motion_retargeting.human import Human, Labels
from lite_motion_retargeting.spans import human_spans, kept_spans

FPS = 10.0


def test_resets_are_kept_and_labeled():
  frames = 100
  quat = np.tile([1.0, 0.0, 0.0, 0.0], (frames, 1, 1))
  pos = np.zeros((frames, 1, 3))
  human = Human("nokov", ["Hips"], np.array([-1]), pos[0], quat[0], FPS, pos, quat, np.zeros(frames, dtype=bool))
  labels = Labels([(0.0, "carry")], "group", {}, "train", [(1.0, 3.0, "carry"), (5.0, 9.9, "carry")])
  rows = human_spans("a", human, labels)
  bounds = {
    kind: [(row["time:start"], row["time:end"]) for row in rows if row["kind"] == kind] for kind in ("trial", "reset")
  }
  assert bounds == {"trial": [(1.0, 3.0), (5.0, 9.9)], "reset": [(0.0, 0.9), (3.1, 4.9)]}
  assert kept_spans(rows) == {"a": [(0.0, 9.9)]}
