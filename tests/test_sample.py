"""The human sampled at the robot frames: exact at the source frames, smooth between them, and on the 50 Hz steps."""

import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st
from scipy.spatial.transform import Rotation

from lite_motion_retargeting.human import Human, Labels, fill_gaps, rest_positions, sample, wxyz
from lite_motion_retargeting.retarget import FPS, Solution, robot_steps
from lite_motion_retargeting.spans import human_spans, turn_speeds

FPS_SOURCE = 30.0
OFFSETS = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 0.5], [0.0, 0.3, 0.0]])
PARENTS = np.array([-1, 0, 1])


def pose(t: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
  """Return the world rotations and positions of a three-joint chain whose joints and root accelerate."""
  local = [
    Rotation.from_rotvec(np.outer(0.8 * t + 1.5 * t**2, [0.0, 0.0, 1.0])),
    Rotation.from_rotvec(np.outer(2.0 * t**2, [1.0, 0.0, 0.0])),
    Rotation.from_rotvec(np.outer(-3.0 * t + t**2, [0.0, 1.0, 0.0])),
  ]
  root = np.stack([0.5 * t, 2.0 * t**2, 0.9 + 0.0 * t], axis=1)
  world, pos = [local[0]], [root]
  for joint in (1, 2):
    pos.append(pos[-1] + world[-1].apply(OFFSETS[joint]))
    world.append(world[-1] * local[joint])
  return np.stack([w.as_matrix() for w in world], axis=1), np.stack(pos, axis=1)


def chain(frames: int) -> Human:
  rotation, pos = pose(np.arange(frames) / FPS_SOURCE)
  return Human(
    skeleton="test",
    names=["root", "spine", "arm"],
    parents=PARENTS,
    rest_pos=np.cumsum(OFFSETS, axis=0),
    rest_quat=np.tile([1.0, 0.0, 0.0, 0.0], (3, 1)),
    fps=FPS_SOURCE,
    pos=pos.astype(np.float32),
    quat=wxyz(rotation).astype(np.float32),
    filled=np.zeros(frames, dtype=bool),
  )


def test_sample_is_the_source_at_its_frames():
  human = chain(61)
  frames = np.arange(5.0, 41.0)
  rotation, pos = sample(human, 5, 41, frames, [2, 0])
  np.testing.assert_allclose(pos, human.pos[5:41][:, [2, 0]], atol=1e-6)
  np.testing.assert_allclose(wxyz(rotation), human.quat[5:41][:, [2, 0]], atol=1e-6)


def test_sample_follows_accelerating_joints_between_frames():
  human = chain(61)
  frames = np.linspace(10.0, 50.0, 97)
  rotation, pos = sample(human, 0, 61, frames, [0, 1, 2])
  truth_rotation, truth_pos = pose(frames / FPS_SOURCE)
  # Linear interpolation of the positions is 3 mm off.
  assert np.abs(pos - truth_pos).max() < 1e-5
  angle = Rotation.from_matrix((np.swapaxes(rotation, -1, -2) @ truth_rotation).reshape(-1, 3, 3)).magnitude()
  assert angle.max() < 1e-5
  bones = np.linalg.norm(np.diff(pos, axis=1), axis=-1)
  np.testing.assert_allclose(bones, np.broadcast_to([0.5, 0.3], bones.shape), atol=1e-6)


@pytest.mark.parametrize("time_scale", [np.sqrt(0.85), 1.0])
def test_robot_frames_sit_on_the_50_hz_steps(time_scale):
  step = robot_steps(1.234, 7.5, time_scale)
  assert step[0] / (FPS * time_scale) >= 1.234 and (step[0] - 1) / (FPS * time_scale) < 1.234
  solution = Solution(step[0] / (FPS * time_scale), 0.85, time_scale, 0.0, np.zeros((len(step), 7)), [], {})
  np.testing.assert_array_equal(solution.steps(), step)
  human_time, robot_time = solution.times()
  np.testing.assert_allclose(robot_time, step / FPS)
  np.testing.assert_allclose(human_time * time_scale, robot_time)


@given(st.integers(1, 240), st.integers(0, 300), st.integers(0, 300))
def test_trials_and_resets_partition_the_frames(fps, start, end):
  human = chain(301)
  human.fps = fps
  times = np.arange(301) / fps
  start, end = sorted((times[start], times[end]))
  rows = human_spans("s", human, Labels([], "s", {}, trials=[(start, end, "trial")]))
  for kind, expected in (("trial", (times >= start) & (times <= end)), ("reset", (times < start) | (times > end))):
    masks = [(times >= r["time:start"]) & (times <= r["time:end"]) for r in rows if r["kind"] == kind]
    np.testing.assert_array_equal(sum(masks, np.zeros(len(times), dtype=int)), expected)


@given(st.integers(0, 100000), st.integers(1, 500), st.sampled_from([1.0, np.sqrt(0.8), np.sqrt(1.05)]))
def test_robot_clock_round_trip(first, count, scale):
  start, end = first / (scale * FPS), (first + count - 1) / (scale * FPS)
  steps = robot_steps(start, end, scale)
  np.testing.assert_array_equal(steps, np.arange(first, first + count))
  solution = Solution(start, 0.8, scale, 0.0, np.zeros((count, 7)), [], {})
  np.testing.assert_array_equal(solution.steps(), steps)
  human, robot = solution.times()
  np.testing.assert_allclose(human * scale, robot)


@given(st.integers(1, 240), st.integers(0, 2**32 - 1))
def test_turn_speeds_agree_with_relative_rotations(fps, seed):
  rotations = Rotation.random(40, rng=np.random.default_rng(seed))
  quat = rotations.as_quat(scalar_first=True)
  expected = (rotations[1:] * rotations[:-1].inv()).magnitude() * fps
  quat[::2] *= -1
  np.testing.assert_allclose(turn_speeds(quat, fps), expected, atol=1e-10)


@given(st.integers(0, 50), st.integers(0, 50))
def test_one_known_pose_fills_both_ends(before, after):
  frames = before + 1 + after
  rotations = np.full((frames, 2, 3, 3), np.nan)
  positions = np.full((frames, 2, 3), np.nan)
  rotations[before], positions[before] = np.eye(3), [1, 2, 3]
  fill_gaps(rotations, positions, np.arange(frames) != before)
  np.testing.assert_array_equal(rotations, np.broadcast_to(np.eye(3), rotations.shape))
  np.testing.assert_array_equal(positions, np.broadcast_to([1, 2, 3], positions.shape))


@given(st.integers(2, 50), st.integers(0, 2**32 - 1))
def test_rest_skeleton_stands_on_lower_toe(count, seed):
  offsets = np.random.default_rng(seed).normal(size=(count, 3))
  rotations = Rotation.random(count, rng=np.random.default_rng(seed)).as_matrix()
  pos = rest_positions(np.arange(count) - 1, offsets, rotations, [0, count - 1])
  assert min(pos[0, 2], pos[-1, 2]) == 0
  np.testing.assert_allclose(np.diff(pos, axis=0), np.einsum("nij,nj->ni", rotations[:-1], offsets[1:]), atol=1e-12)
