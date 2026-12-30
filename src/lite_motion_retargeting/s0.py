from dataclasses import dataclass

import mujoco
import numpy as np
import rerun as rr
from scipy.ndimage import median_filter
from scipy.spatial.transform import Rotation

from .human import quat_multiply, runs
from .recording import send_poses, send_root, send_scalars, timelines
from .retarget import FPS, Solution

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

LABEL_WINDOW = 0.5
MIN_HEIGHT = 0.4
MAX_TILT = np.radians(30.0)
CONTACT_SPEED = 0.2
CONTACT_HEIGHT = 0.05

STANCE_SHIFT = 0.03
ELEVATED = 0.20 + STANCE_SHIFT
ELEVATED_TIME = 0.6
PENETRATION = -0.12 + STANCE_SHIFT
SHALLOW_PENETRATION = -0.08 + STANCE_SHIFT
SHALLOW_FRACTION = 0.8
FLOAT_GAP = 0.02
FLOAT_TIME = 0.5
UPRIGHT_COS = 0.9
STANDING_HEIGHT = 0.64
STILL_SPEED = 0.2
STILL_TURN = 0.5
CHECKS = ("keyword", "elevated_support", "ground_penetration", "floating_feet")


@dataclass
class Span:
  step: np.ndarray
  qpos: np.ndarray
  root_velocity: np.ndarray
  joint_velocity: np.ndarray
  key_pos: np.ndarray
  key_quat: np.ndarray
  velocity_labels: np.ndarray
  masks: np.ndarray
  soles: np.ndarray
  lowest: np.ndarray


def slide_speed(position: np.ndarray, rotation: np.ndarray, point: np.ndarray) -> np.ndarray:
  """How fast the part of a foot at `point` (foot frame, one per frame) moves, in meters per frame.

  The lowest point of a flat sole jumps between its corners, so its own path says nothing about the foot.
  """
  velocity = np.gradient(position, axis=0) + np.einsum("tij,tj->ti", np.gradient(rotation, axis=0), point)
  return np.linalg.norm(velocity, axis=-1)


class Kinematics:
  def __init__(self, model_path: str):
    self.model = mujoco.MjModel.from_xml_path(model_path)
    self.data = mujoco.MjData(self.model)
    self.key_ids = np.array(
      [[self.model.body(position).id, self.model.body(rotation).id] for position, rotation in KEY_BODIES.values()]
    )
    self.foot_ids = [self.model.body(name).id for name in FEET]
    self.body_ids = [b for b in range(1, self.model.nbody) if self.model.body_jntnum[b]]
    self.soles = [self._sole(foot) for foot in self.foot_ids]

  def _sole(self, foot: int) -> np.ndarray:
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

  def run(self, qpos: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    frames = len(qpos)
    key_pos, key_quat = np.empty((frames, len(KEY_BODIES), 3)), np.empty((frames, len(KEY_BODIES), 4))
    soles, lowest = np.empty((frames, len(FEET), 3)), np.empty(frames)
    position, rotation = np.empty((len(FEET), frames, 3)), np.empty((len(FEET), frames, 3, 3))
    point = np.empty((len(FEET), frames, 3))
    for t in range(frames):
      self.data.qpos[:] = qpos[t]
      mujoco.mj_kinematics(self.model, self.data)
      key_pos[t] = self.data.xpos[self.key_ids[:, 0]]
      key_quat[t] = self.data.xquat[self.key_ids[:, 1]]
      lowest[t] = self.data.xpos[self.body_ids, 2].min()
      for f, foot in enumerate(self.foot_ids):
        position[f, t], rotation[f, t] = self.data.xpos[foot], self.data.xmat[foot].reshape(3, 3)
        world = position[f, t] + self.soles[f] @ rotation[f, t].T
        low = np.argmin(world[:, 2])
        soles[t, f], point[f, t] = world[low], self.soles[f][low]
    slide = FPS * np.stack([slide_speed(*foot) for foot in zip(position, rotation, point, strict=True)], axis=1)
    return key_pos, np.where(key_quat[..., :1] < 0.0, -key_quat, key_quat), soles, slide, lowest


def angular_velocity(quat: np.ndarray, fps: float) -> np.ndarray:
  turn = quat_multiply(quat[2:], quat[:-2] * np.array([1.0, -1.0, -1.0, -1.0]))
  turn = np.where(turn[..., :1] < 0.0, -turn, turn)
  sin_half = np.linalg.norm(turn[..., 1:], axis=-1)
  angle = 2.0 * np.arctan2(sin_half, turn[..., 0])
  ratio = np.divide(angle, sin_half, out=np.full_like(angle, 2.0), where=sin_half > 1e-12)
  omega = turn[..., 1:] * (ratio * fps / 2.0)[..., None]
  return np.concatenate([omega[:1], omega, omega[-1:]])


def window_mean(values: np.ndarray, half: int) -> np.ndarray:
  total = np.concatenate([np.zeros((1, values.shape[1])), np.cumsum(values, axis=0)])
  steps = np.arange(len(values))
  lo, hi = np.maximum(steps - half, 0), np.minimum(steps + half, len(values) - 1)
  return (total[hi + 1] - total[lo]) / (hi - lo + 1)[:, None]


def span_fields(solution: Solution, kinematics: Kinematics) -> Span:
  step, qpos = solution.steps(), solution.qpos
  linear = np.gradient(qpos[:, :3], 1.0 / FPS, axis=0)
  angular = angular_velocity(qpos[:, 3:7], FPS)
  joint_velocity = np.gradient(qpos[:, 7:], 1.0 / FPS, axis=0)
  key_pos, key_quat, soles, slide, lowest = kinematics.run(qpos)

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
  planted = (slide < CONTACT_SPEED) & (soles[..., 2] - np.percentile(soles[..., 2], 5, axis=0) < CONTACT_HEIGHT)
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
  failed = {
    "keyword": not keyword_ok,
    "elevated_support": measured["elevated_run_s"] >= ELEVATED_TIME,
    "ground_penetration": measured["lowest_origin_min_m"] < PENETRATION
    or measured["shallow_penetration_fraction"] > SHALLOW_FRACTION,
    "floating_feet": measured["floating_feet_run_s"] >= FLOAT_TIME,
  }
  return next((check for check in CHECKS if failed[check]), "")


def write_s0(stream: rr.RecordingStream, joint_names: list[str], spans: list[Span]) -> None:
  stream.log(
    "/s0/info",
    rr.AnyValues(
      joint_names=joint_names,
      key_bodies=list(KEY_BODIES),
      key_body_position_bodies=[position for position, _ in KEY_BODIES.values()],
      key_body_rotation_bodies=[rotation for _, rotation in KEY_BODIES.values()],
      velocity_labels=list(VELOCITY_LABELS),
      masks=list(MASKS),
    ),
    static=True,
  )

  def joined(name: str) -> np.ndarray:
    return np.concatenate([getattr(span, name) for span in spans])

  step, qpos = joined("step"), joined("qpos")
  indexes = timelines(step / FPS, step)
  send_root(stream, "/s0/root", indexes, qpos[:, :3], qpos[:, 3:7])
  send_scalars(stream, "/s0/root_velocity", indexes, joined("root_velocity"), ["vx", "vy", "vz", "wx", "wy", "wz"])
  send_scalars(stream, "/s0/joint_positions", indexes, qpos[:, 7:], joint_names)
  send_scalars(stream, "/s0/joint_velocities", indexes, joined("joint_velocity"), joint_names)
  send_poses(stream, "/s0/key_bodies", indexes, joined("key_pos"), joined("key_quat"))
  send_scalars(stream, "/s0/velocity_labels", indexes, joined("velocity_labels"), list(VELOCITY_LABELS))
  send_scalars(stream, "/s0/masks", indexes, joined("masks"), list(MASKS))
