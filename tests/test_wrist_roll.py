"""The roll search finds forearms and hands that turn half a turn about the forearm, and leaves real rolls alone."""

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from scipy.spatial.transform import Rotation

from lite_motion_retargeting.sources.wrist_roll import ERRORS, roll_errors, undo

FPS = 90.0
FRAMES = 900


def arm(side: str, roll: np.ndarray) -> list[np.ndarray]:
  """Return a level forearm in front of a hanging upper arm that rolls by `roll` degrees from the thumb-up pose."""
  sign = 1.0 if side == "left" else -1.0
  shoulder = np.tile([0.0, sign * 0.2, 1.4], (FRAMES, 1))
  elbow = shoulder + [0.0, 0.0, -0.3]
  wrist = elbow + [0.25, 0.0, 0.0]
  # From the T-pose, the arm turns forward, and then the palm turns from down to the side of the other hand.
  forward = Rotation.from_euler("z", -sign * 90.0, degrees=True)
  thumb_up = Rotation.from_euler("x", -sign * 90.0, degrees=True) * forward
  rotation = (thumb_up * Rotation.from_euler("y", roll[:, None], degrees=True)).as_matrix()
  return [shoulder, elbow, wrist, rotation, rotation.copy()]


@given(st.sampled_from(["left", "right"]), st.integers(0, 60))
@settings(max_examples=16, deadline=None)
def test_a_natural_roll_has_no_error(side, amplitude):
  roll = amplitude * np.sin(np.arange(FRAMES) / FPS)
  assert not roll_errors(*arm(side, roll), side, FPS).any()


@pytest.mark.parametrize("side", ["left", "right"])
@pytest.mark.parametrize("error", [1, 2, 3, 4])
@given(start=st.integers(240, 500))
@settings(max_examples=5, deadline=None)
def test_a_marker_error_in_a_part_of_the_session_is_undone(side: str, error: int, start: int):
  shoulder, elbow, wrist, forearm, hand = arm(side, 30.0 * np.sin(np.arange(FRAMES) / FPS))
  bad = np.zeros(FRAMES, dtype=int)
  bad[start:] = error
  measured = [undo(rotation, -roll) for rotation, roll in zip((forearm, hand), ERRORS[bad].T)]
  found = roll_errors(shoulder, elbow, wrist, *measured, side, FPS)
  np.testing.assert_array_equal(found, bad)
  for rotation, roll, true in zip(measured, ERRORS[found].T, (forearm, hand)):
    np.testing.assert_allclose(undo(rotation, roll), true, atol=1e-9)
