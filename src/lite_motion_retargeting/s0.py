"""The System 0 layer: the retargeted motion at 50 Hz on the robot clock, its fields, and the SuperMimic filter.

Each kept span resamples from the 30 Hz robot frames to `step / 50` s of `robot_time`, where `step` counts 50 Hz steps
from `robot_time = 0`. Root and joint positions interpolate linearly and the root rotation by slerp. A gap in `step`
separates two spans.

The fields follow `Fluctlight/docs/s0-spec.md`:

- Velocities are central differences, as mjlab's `csv_to_npz.py` computes them: `np.gradient` for the root position
  and the joints, and the rotation from step t - 1 to step t + 1 for the angular velocity, copied at the ends. Both
  root velocities are in the world frame.
- Key bodies (spec §4.1): the six-point bodies, then the elbows and knees. A key body takes its position from one
  body and its rotation from another, then turns by a fixed offset that puts it on the world axes in the zero pose.
- Velocity labels (spec §4.3, §7): vx and vy in the heading frame, the yaw rate, and the pelvis height above the lower
  sole, each averaged over ±LABEL_WINDOW inside the span.
- Masks: `velocity_valid` where the pelvis tilts less than MAX_TILT and the averaged height is at least MIN_HEIGHT.
  `flat_ground` where the median of the lowest body origin over ±LABEL_WINDOW is at most ELEVATED, so lying on the
  floor counts as flat and standing on a box does not. A foot contact is a planted lowest sole point.

The SuperMimic filter (arXiv 2610.28480, Appendix E) looks at the 50 Hz kinematics, with `z_min(t)` the height of the
lowest body origin and the floor at z = 0. The paper sets its heights for the G1, whose lowest body origin is 0.035 m
above the sole in the zero pose; that of Lite Pro is 0.065 m above. Each threshold on `z_min` is the paper's value plus
STANCE_SHIFT, so that both robots flag the same box height and depth. The paper gives no gates for the floating-feet
check, so those values are ours.
"""

from dataclasses import dataclass

import mujoco
import numpy as np
import rerun as rr
from scipy.ndimage import median_filter
from scipy.spatial.transform import Rotation, Slerp

from .human import quat_multiply, runs
from .recording import send_poses, send_root, send_scalars, timelines
from .retarget import Solution

FPS = 50
# Key body: the body of its position and the body of its rotation. The elbow and the knee sit at their joint and turn
# with the upper arm and the thigh (spec §4.1).
KEY_BODIES = {
  "pelvis": ("pelvis", "pelvis"),
  "head": ("head", "head"),
  "left_hand": ("left_hand", "left_hand"),
  "right_hand": ("right_hand", "right_hand"),
  "left_foot": ("left_foot", "left_foot"),
  "right_foot": ("right_foot", "right_foot"),
  "left_elbow": ("left_elbow_pitch", "left_shoulder_yaw"),
  "right_elbow": ("right_elbow_pitch", "right_shoulder_yaw"),
  "left_knee": ("left_knee_pitch", "left_hip_yaw"),
  "right_knee": ("right_knee_pitch", "right_hip_yaw"),
}
FEET = ("left_foot", "right_foot")
VELOCITY_LABELS = ("vx", "vy", "yaw_rate", "height")
MASKS = ("velocity_valid", "flat_ground", "left_foot_contact", "right_foot_contact")

# s. Half width of the window that averages the labels, about one stride.
LABEL_WINDOW = 0.5
# m. Below this averaged pelvis height, a step has no velocity label.
MIN_HEIGHT = 0.4
# rad. Above this pelvis tilt, a step has no velocity label.
MAX_TILT = np.radians(30.0)
# m/s and m. A sole point is planted below this speed and within this height of its 5th percentile in the span.
CONTACT_SPEED = 0.2
CONTACT_HEIGHT = 0.05

# m. The lowest body origin of Lite Pro stands this much higher above its sole than that of the G1.
STANCE_SHIFT = 0.03
# m and s. Elevated support: the paper's 0.20 m, for 0.6 s.
ELEVATED = 0.20 + STANCE_SHIFT
ELEVATED_TIME = 0.6
# m. Ground penetration: the paper's -0.12 m at any step, or -0.08 m in more than 80% of the steps.
PENETRATION = -0.12 + STANCE_SHIFT
SHALLOW_PENETRATION = -0.08 + STANCE_SHIFT
SHALLOW_FRACTION = 0.8
# m and s. Floating feet: both soles 0.02 m above the floor for 0.5 s, as in the paper.
FLOAT_GAP = 0.02
FLOAT_TIME = 0.5
# Gates of the floating-feet check: the pelvis z axis against the world z axis (about 26°), the pelvis height (0.83 of
# the 0.775 m of the zero pose), and the root speeds, m/s and rad/s.
UPRIGHT_COS = 0.9
STANDING_HEIGHT = 0.64
STILL_SPEED = 0.2
STILL_TURN = 0.5
# The checks in the order of the paper. The first one that fails names the drop reason of a segment.
CHECKS = ("keyword", "elevated_support", "ground_penetration", "floating_feet")


@dataclass
class Span:
  """The System 0 fields of one kept span at 50 Hz. Rotations are wxyz, positions and velocities world.

  Attributes:
    step: (T,) 50 Hz step index; `robot_time = step / 50`.
    time: (T,) source time, s.
    qpos: (T, nq) root position, root rotation, hinges.
    root_velocity: (T, 6) linear, then angular velocity of the root.
    joint_velocity: (T, J).
    key_pos: (T, K, 3) key-body positions, in the order of KEY_BODIES.
    key_quat: (T, K, 4).
    velocity_labels: (T, 4), in the order of VELOCITY_LABELS.
    masks: (T, 4) bool, in the order of MASKS.
    soles: (T, 2, 3) lowest point of each foot.
    lowest: (T,) height of the lowest body origin, without the fingers.
  """

  step: np.ndarray
  time: np.ndarray
  qpos: np.ndarray
  root_velocity: np.ndarray
  joint_velocity: np.ndarray
  key_pos: np.ndarray
  key_quat: np.ndarray
  velocity_labels: np.ndarray
  masks: np.ndarray
  soles: np.ndarray
  lowest: np.ndarray


class Kinematics:
  """Forward kinematics of the robot model of omniroto, with the bodies and sole points that the fields need."""

  def __init__(self, model_path: str):
    self.model = mujoco.MjModel.from_xml_path(model_path)
    self.data = mujoco.MjData(self.model)
    self.key_ids = np.array(
      [[self.model.body(position).id, self.model.body(rotation).id] for position, rotation in KEY_BODIES.values()]
    )
    self.foot_ids = [self.model.body(name).id for name in FEET]
    self.body_ids = [b for b in range(1, self.model.nbody) if "finger" not in self.model.body(b).name]
    self.soles = [self._sole(foot) for foot in self.foot_ids]
    # The rotation offset of each key body puts it on the world axes in the zero pose.
    self.data.qpos[:] = 0.0
    self.data.qpos[3] = 1.0
    mujoco.mj_kinematics(self.model, self.data)
    self.key_offsets = self.data.xquat[self.key_ids[:, 1]] * np.array([1.0, -1.0, -1.0, -1.0])

  def _sole(self, foot: int) -> np.ndarray:
    """Return the points of the collision geoms of a foot in the body frame: the vertices of each convex mesh."""
    points = []
    for geom in range(self.model.ngeom):
      if self.model.geom_bodyid[geom] != foot or not (
        self.model.geom_contype[geom] or self.model.geom_conaffinity[geom]
      ):
        continue
      if self.model.geom_type[geom] != mujoco.mjtGeom.mjGEOM_MESH:
        raise ValueError(f"{self.model.body(foot).name}: a sole holds only mesh collision geoms")
      mesh = self.model.geom_dataid[geom]
      start, count = self.model.mesh_vertadr[mesh], self.model.mesh_vertnum[mesh]
      rotation = Rotation.from_quat(self.model.geom_quat[geom][[1, 2, 3, 0]]).as_matrix()
      points.append(self.model.geom_pos[geom] + self.model.mesh_vert[start : start + count] @ rotation.T)
    return np.concatenate(points)

  def run(self, qpos: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return the key-body positions and rotations, the lowest point of each foot, and the lowest body origin."""
    frames = len(qpos)
    key_pos, key_quat = np.empty((frames, len(KEY_BODIES), 3)), np.empty((frames, len(KEY_BODIES), 4))
    soles, lowest = np.empty((frames, len(FEET), 3)), np.empty(frames)
    for t in range(frames):
      self.data.qpos[:] = qpos[t]
      mujoco.mj_kinematics(self.model, self.data)
      key_pos[t] = self.data.xpos[self.key_ids[:, 0]]
      key_quat[t] = self.data.xquat[self.key_ids[:, 1]]
      lowest[t] = self.data.xpos[self.body_ids, 2].min()
      for f, foot in enumerate(self.foot_ids):
        world = self.data.xpos[foot] + self.soles[f] @ self.data.xmat[foot].reshape(3, 3).T
        soles[t, f] = world[np.argmin(world[:, 2])]
    key_quat = quat_multiply(key_quat, self.key_offsets)
    return key_pos, np.where(key_quat[..., :1] < 0.0, -key_quat, key_quat), soles, lowest


def resample(solution: Solution) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
  """Return the 50 Hz steps inside a span, their source times, and the qpos there."""
  time, robot_time = solution.times()
  step = np.arange(np.ceil(robot_time[0] * FPS - 1e-6), np.floor(robot_time[-1] * FPS + 1e-6) + 1).astype(np.int64)
  at = np.clip(step / FPS, robot_time[0], robot_time[-1])
  qpos = np.empty((len(step), solution.qpos.shape[1]))
  for column in [*range(3), *range(7, solution.qpos.shape[1])]:
    qpos[:, column] = np.interp(at, robot_time, solution.qpos[:, column])
  rotation = Slerp(robot_time, Rotation.from_quat(solution.qpos[:, [4, 5, 6, 3]]))(at).as_quat()
  qpos[:, 3:7] = rotation[:, [3, 0, 1, 2]]
  return step, at / np.sqrt(solution.scale), qpos


def angular_velocity(quat: np.ndarray, fps: float) -> np.ndarray:
  """Return the (T, 3) world angular velocity of (T, 4) wxyz rotations, as mjlab's `_so3_derivative`."""
  turn = quat_multiply(quat[2:], quat[:-2] * np.array([1.0, -1.0, -1.0, -1.0]))
  turn = np.where(turn[..., :1] < 0.0, -turn, turn)
  sin_half = np.linalg.norm(turn[..., 1:], axis=-1)
  angle = 2.0 * np.arctan2(sin_half, turn[..., 0])
  # As the turn goes to zero, angle / sin_half goes to 2.
  ratio = np.divide(angle, sin_half, out=np.full_like(angle, 2.0), where=sin_half > 1e-12)
  omega = turn[..., 1:] * (ratio * fps / 2.0)[..., None]
  return np.concatenate([omega[:1], omega, omega[-1:]])


def window_mean(values: np.ndarray, half: int) -> np.ndarray:
  """Return the mean of (T, N) values over ±half steps, cut at the ends."""
  total = np.concatenate([np.zeros((1, values.shape[1])), np.cumsum(values, axis=0)])
  steps = np.arange(len(values))
  lo, hi = np.maximum(steps - half, 0), np.minimum(steps + half, len(values) - 1)
  return (total[hi + 1] - total[lo]) / (hi - lo + 1)[:, None]


def span_fields(solution: Solution, kinematics: Kinematics) -> Span:
  step, time, qpos = resample(solution)
  linear = np.gradient(qpos[:, :3], 1.0 / FPS, axis=0)
  angular = angular_velocity(qpos[:, 3:7], FPS)
  joint_velocity = np.gradient(qpos[:, 7:], 1.0 / FPS, axis=0)
  key_pos, key_quat, soles, lowest = kinematics.run(qpos)

  w, x, y, z = qpos[:, 3:7].T
  yaw = np.arctan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))
  cos, sin = np.cos(yaw), np.sin(yaw)
  half = round(LABEL_WINDOW * FPS)
  labels = window_mean(
    np.stack(
      [
        cos * linear[:, 0] + sin * linear[:, 1],
        -sin * linear[:, 0] + cos * linear[:, 1],
        angular[:, 2],
        qpos[:, 2] - soles[..., 2].min(axis=1),
      ],
      axis=1,
    ),
    half,
  )
  tilt = np.arccos(np.clip(1.0 - 2.0 * (x * x + y * y), -1.0, 1.0))
  speed = np.linalg.norm(np.gradient(soles, axis=0), axis=-1) * FPS
  planted = (speed < CONTACT_SPEED) & (soles[..., 2] - np.percentile(soles[..., 2], 5, axis=0) < CONTACT_HEIGHT)
  masks = np.stack(
    [
      (tilt < MAX_TILT) & (labels[:, 3] >= MIN_HEIGHT),
      median_filter(lowest, size=2 * half + 1, mode="nearest") <= ELEVATED,
      *planted.T,
    ],
    axis=1,
  )
  return Span(
    step,
    time,
    qpos,
    np.concatenate([linear, angular], axis=1),
    joint_velocity,
    key_pos,
    key_quat,
    labels,
    masks,
    soles,
    lowest,
  )


def _longest_run(mask: np.ndarray) -> int:
  return max((b - a for a, b in runs(mask)), default=0)


def feasibility(spans: list[Span]) -> dict[str, float]:
  """Return the measurements of the SuperMimic filter over the kept spans of a segment."""
  lowest = np.concatenate([span.lowest for span in spans])
  floating = []
  for span in spans:
    _, x, y, _ = span.qpos[:, 3:7].T
    still = (
      (1.0 - 2.0 * (x * x + y * y) > UPRIGHT_COS)
      & (span.qpos[:, 2] > STANDING_HEIGHT)
      & (np.linalg.norm(span.root_velocity[:, :3], axis=1) < STILL_SPEED)
      & (np.linalg.norm(span.root_velocity[:, 3:], axis=1) < STILL_TURN)
    )
    floating.append(_longest_run(still & (span.soles[..., 2] > FLOAT_GAP).all(axis=1)))
  return {
    "lowest_origin_min_m": float(lowest.min()),
    "shallow_penetration_fraction": float((lowest < SHALLOW_PENETRATION).mean()),
    "elevated_run_s": max(_longest_run(span.lowest > ELEVATED) for span in spans) / FPS,
    "floating_feet_run_s": max(floating) / FPS,
  }


def drop_reason(keyword_ok: bool, measured: dict[str, float]) -> str:
  """Return the first check of CHECKS that a segment fails, or "" if it passes all."""
  failed = {
    "keyword": not keyword_ok,
    "elevated_support": measured["elevated_run_s"] >= ELEVATED_TIME,
    "ground_penetration": measured["lowest_origin_min_m"] < PENETRATION
    or measured["shallow_penetration_fraction"] > SHALLOW_FRACTION,
    "floating_feet": measured["floating_feet_run_s"] >= FLOAT_TIME,
  }
  return next((check for check in CHECKS if failed[check]), "")


def write_s0(stream: rr.RecordingStream, joint_names: list[str], spans: list[Span], key_offsets: np.ndarray) -> None:
  stream.log(
    "/s0/info",
    rr.AnyValues(
      joint_names=joint_names,
      key_bodies=list(KEY_BODIES),
      key_body_position_bodies=[position for position, _ in KEY_BODIES.values()],
      key_body_rotation_bodies=[rotation for _, rotation in KEY_BODIES.values()],
      key_body_offsets_wxyz=key_offsets.reshape(-1),
      velocity_labels=list(VELOCITY_LABELS),
      masks=list(MASKS),
    ),
    static=True,
  )

  # One call per entity puts all spans of the segment in one chunk, in step order. A gap in `step` ends a span.
  def joined(name: str) -> np.ndarray:
    return np.concatenate([getattr(span, name) for span in spans])

  step, qpos = joined("step"), joined("qpos")
  indexes = timelines(joined("time"), step / FPS, step)
  send_root(stream, "/s0/root", indexes, qpos[:, :3], qpos[:, 3:7])
  send_scalars(stream, "/s0/root_velocity", indexes, joined("root_velocity"), ["vx", "vy", "vz", "wx", "wy", "wz"])
  send_scalars(stream, "/s0/joint_positions", indexes, qpos[:, 7:], joint_names)
  send_scalars(stream, "/s0/joint_velocities", indexes, joined("joint_velocity"), joint_names)
  send_poses(stream, "/s0/key_bodies", indexes, joined("key_pos"), joined("key_quat"))
  send_scalars(stream, "/s0/velocity_labels", indexes, joined("velocity_labels"), list(VELOCITY_LABELS))
  send_scalars(stream, "/s0/masks", indexes, joined("masks"), list(MASKS))
