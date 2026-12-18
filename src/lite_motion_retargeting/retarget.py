"""The bridge from the human layer to omniroto, and the robot layer that it fills: `lite_pro`, named after the robot.

omniroto retargets a human to a robot by the surface of the SOMA body: it skins the SOMA template mesh with the
human pose, takes target points and normals on it, and solves the whole trajectory for the robot pose that matches
them (`roto.solve`), or that also keeps the robot in contact with the objects and off them (`roto.omni.solve`).

The bridge reads only the human layer, and feeds omniroto in one of two ways:

- `soma` skeleton (BONES-SEED, SOMA Uniform): the local rotations of the 78 SOMA joints, as `roto.datasets.soma`
  reads them from a BVH file. Thus a SEED segment solves as omniroto solves the BVH file itself.
- any other skeleton: the 19 bodies of `roto.omni.body19`, with rest-normalized rotations, and the objects.

A source of scale s plays at sqrt(s) of its speed on the robot (`roto.datasets.timing`, the time rule of a pendulum).
So a robot frame has a robot time, and the human time of the pose it copies: `robot time = time_scale * human time`,
with `time_scale = sqrt(s)`, everywhere in a segment. A source of REAL_TIME_SOURCES keeps the clock of the human,
`time_scale = 1`, so that a dance stays in time with its music. The `time` timeline of each layer runs on the clock
of that layer: human time in the base and human layers, robot time in the robot layers.

The robot frames sit on the 50 Hz steps of robot time, the clock of System 0: frame `step` is at robot time
`step / 50` s, from robot time 0 of the segment. The bridge samples the human at the human time of each step,
`step / (50 time_scale)`, with the splines of `human.sample`, and omniroto solves those frames at 50 Hz. Its weights and
velocity bounds scale with the frame rate.

The robot world is the human world scaled by s about the origin, with the floor that omniroto estimates for the span
moved to z = 0: a human point p maps to `s * (p - [0, 0, floor])`.

omniroto's scale s is the robot height over the human height (`roto.datasets.soma.bound_rig`). The robot height of the
binding is the height of the CAD, and the head of Lite Pro is larger than a human head. So `load_robot` sets the robot
height to `ROBOT_STATURE`.
"""

import importlib.metadata
import json
import tempfile
import time as clock
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import rerun as rr
import roto
import roto.omni
from roto import kin
from roto.datasets import soma as soma_reader
from roto.omni import body19
from roto.retarget.clip import Clip, clip_robot, versions
from roto.retarget.problem import Robot, Source
from roto.retarget.qa import clip_qa
from scipy.interpolate import CubicSpline
from scipy.spatial.transform import Rotation, RotationSpline

from .human import Human, Objects, body19_joints, matrices, sample
from .objects import LOST
from .recording import ROBOT_LAYER, Recording, send_root, send_scalars, timelines
from .spans import SHORT_GAP, longer

PACKAGE = Path(__file__).resolve().parent
# Wheels carry the robot next to the modules. Editable installs use the checkout.
PACKAGED = (PACKAGE / "assets" / "lite_pro").is_dir()
ROBOT = (PACKAGE if PACKAGED else PACKAGE.parents[1]) / "assets" / "lite_pro"
# m. The stature of a human of the size of Lite Pro. It is set by hand and tuned on the retargeting results, because
# the robot proportions are not human: the head is larger, and the legs are long for the torso.
ROBOT_STATURE = 1.42
# omniroto's reference SOMA rig (md5 b4d94b89), from `roto.datasets.soma.prepare`. It holds the SEED SOMA shapes,
# so it stays out of git.
SOMA_RIG = (Path.cwd() if PACKAGED else PACKAGE.parents[1]) / ".cache" / "soma_rig.npz"
# Sources whose segments solve with the object terms of OmniRoto, with or without objects in a span.
OMNI_SOURCES = ("robomocap", "omomo", "hiphi")
# Sources whose robot motion keeps the clock of the human: a dance stays in time with its music.
REAL_TIME_SOURCES = ("mmd_motions",)
# omniroto's iteration cap in OmniRoto mode. Its default, 30, stops some solves with objects before they converge, with
# bodies up to 16 cm from the converged pose. On the HiPHI and OMOMO pilots, 100 gives the result of 300 on 9 of the
# 10 spans that stop at 30.
OMNI_MAX_ITER = 100
# m. An object that is lost for more than SHORT_GAP stands this far below its blended pose, so that nothing touches it.
PARKED = 10.0
# Hz. The rate of the robot frames: the step rate of System 0.
FPS = 50


@dataclass
class Solution:
  """The robot motion of one kept span, on the 50 Hz steps of the robot clock.

  Attributes:
    start: Human time of the first robot frame, s.
    scale: Robot size over human size.
    time_scale: Robot time over human time.
    floor: Height of the floor that omniroto estimates for the span, in the human world, m.
    qpos: (T, nq) root position, root rotation (wxyz), hinges in model order.
    objects: Names of the objects that the solve used.
    info: Solver facts and QA record.
  """

  start: float
  scale: float
  time_scale: float
  floor: float
  qpos: np.ndarray
  objects: list[str]
  info: dict

  def steps(self) -> np.ndarray:
    """Return the 50 Hz step of each frame."""
    return round(self.time_scale * self.start * FPS) + np.arange(len(self.qpos))

  def times(self) -> tuple[np.ndarray, np.ndarray]:
    """Return the human time and the robot time of each frame, s."""
    robot_time = self.steps() / FPS
    return robot_time / self.time_scale, robot_time


def load_robot() -> Robot:
  """Load the omniroto asset of the robot, with the robot height `ROBOT_STATURE`."""
  robot = roto.load_robot(ROBOT)
  return replace(robot, soma={**robot.soma, "robot_height": np.float64(ROBOT_STATURE)})


def omniroto_version() -> dict:
  """Return the version of omniroto and the git commit it was installed from."""
  distribution = importlib.metadata.distribution("roto-motion")
  url = json.loads(distribution.read_text("direct_url.json") or "{}")
  return {"version": distribution.version, "commit": url.get("vcs_info", {}).get("commit_id", "")}


def robot_steps(start: float, end: float, time_scale: float) -> np.ndarray:
  """Return the 50 Hz steps whose human time is in [start, end] s, for robot time `time_scale` times human time."""
  return np.arange(np.ceil(time_scale * start * FPS - 1e-9), np.floor(time_scale * end * FPS + 1e-9) + 1).astype(
    np.int64
  )


def soma_clip(names: list[str], rotation: np.ndarray, pos: np.ndarray, robot: Robot) -> Clip:
  """Return the omniroto clip of a SOMA human at the robot frames, as `roto.datasets.soma.load_clip` reads a BVH file.

  Args:
    names: The body names of the human.
    rotation: (F, J, 3, 3) world rotations of the bodies at the robot frames.
    pos: (F, J, 3) world positions.

  The local rotation of a joint is the inverse world rotation of its parent times its own. omniroto keeps the Root
  joint and the fingers at their rest rotation, and puts the Hips at its position channels, in the frame of the Root.
  """
  soma = soma_reader.bound_rig(robot, SOMA_RIG)
  public = soma["public_joint_names"].tolist()
  order = [names.index(name) for name in public]
  scale = float(soma["smpl_scale"])
  feet = [public.index(name) for name in ("LeftToeBase", "RightToeBase", "LeftFoot", "RightFoot")]
  targets, normals, foot_points = [], [], []
  for chunk in range(0, len(pos), soma_reader.CHUNK):
    world = rotation[chunk : chunk + soma_reader.CHUNK, order]
    local = np.swapaxes(world[:, soma["public_parent_ids"][1:]], -1, -2) @ world[:, 1:]
    local = np.concatenate([np.broadcast_to(np.eye(3), (len(world), 1, 3, 3)), local], axis=1)
    local[:, soma["finger_mask"].astype(bool)] = np.eye(3)
    hips, root = order[soma["hips_index"]], order[0]
    offset = pos[chunk : chunk + soma_reader.CHUNK, hips] - pos[chunk : chunk + soma_reader.CHUNK, root]
    transforms = soma_reader.forward_kinematics(local, np.einsum("tji,tj->ti", world[:, 0], offset), soma)
    vertices = soma_reader.to_retarget_frame(soma_reader.skin(soma_reader.skinning_rig(transforms, soma), soma), soma)
    targets.append(soma_reader.slot_points(vertices, soma))
    normals.append(soma_reader.slot_normals(vertices, soma))
    foot_points.append(soma_reader.to_retarget_frame(transforms[:, feet][..., :3, 3], soma))
  targets, foot_points = np.concatenate(targets), np.concatenate(foot_points)
  floor = soma_reader.estimate_floor(targets / scale, robot.slots["body_names"], robot.slots["foot_body_names"])
  down = np.array([0.0, 0.0, scale * floor["z0"]])
  source = Source(
    fps=float(FPS),
    targets=targets - down,
    normal_targets=np.concatenate(normals),
    toe=foot_points[:, :2] - down,
    heel=foot_points[:, 2:] - down,
  )
  return Clip(source=source, name="span", info=dict(scale=scale, source_floor=floor), files={"soma_rig": SOMA_RIG})


def body19_clip(
  human: Human,
  objects: Objects | None,
  lo: int,
  hi: int,
  frames: np.ndarray,
  joints: list[int],
  scale: float,
  robot: Robot,
  meshes: dict[str, Path],
) -> roto.omni.ObjectClip:
  """Return the omniroto clip of a human by its 19 bodies at the fractional source frames `frames`, with the objects.

  body19 resamples a clip by the time rule of omniroto (`roto.datasets.timing`). The clip file gives FPS sqrt(s) frames
  per second, so that body19 takes each sample as one robot frame at FPS. An object goes into the clip if it has a mesh
  and a pose in every frame of [lo, hi). Its pose takes the splines of a root body: a cubic spline of its position and
  a rotation spline. A lost object stands PARKED below.
  `holds` of an object tells omniroto which hand holds it in each robot frame.
  """
  rotation, pos = sample(human, lo, hi, frames, joints)
  # body19 takes rest-normalized rotations: the identity in the T-pose.
  rest = matrices(human.rest_quat[joints])
  quat = Rotation.from_matrix((rotation @ np.swapaxes(rest, -1, -2)).reshape(-1, 3, 3)).as_quat()[:, [3, 0, 1, 2]]
  arrays = {
    "bodies": np.asarray(body19.BODIES),
    "fps": np.float64(FPS * np.sqrt(scale)),
    "pos": pos,
    "quat": quat.reshape(len(frames), len(joints), 4),
    "rest": human.rest_pos[joints].astype(np.float64),
  }
  if objects is not None:
    known, count, nearest = np.arange(lo, hi), len(objects.names), np.round(frames).astype(int)
    keep = ~np.isnan(objects.quat[:, lo:hi]).any(axis=(1, 2)) & np.isin(objects.types, list(meshes))
    obj_pos, obj_quat = np.zeros((count, len(frames), 3)), np.tile([1.0, 0.0, 0.0, 0.0], (count, len(frames), 1))
    for index in np.flatnonzero(keep):
      obj_pos[index] = CubicSpline(known, objects.pos[index, lo:hi].astype(np.float64))(frames)
      spline = RotationSpline(known, Rotation.from_quat(objects.quat[index, lo:hi][:, [1, 2, 3, 0]].astype(np.float64)))
      obj_quat[index] = spline(frames).as_quat()[:, [3, 0, 1, 2]]
      lost = longer(objects.state[index] == LOST, round(SHORT_GAP * human.fps))
      obj_pos[index, lost[nearest], 2] -= PARKED
    size = np.ones(count) if objects.scale is None else objects.scale
    arrays |= {
      "obj_names": np.asarray(objects.names),
      "obj_types": np.asarray(objects.types),
      "obj_pos": obj_pos,
      "obj_quat": obj_quat,
      "obj_valid": np.repeat(keep[:, None], len(frames), axis=1),
      "obj_scale": np.broadcast_to(size[:, None], (count, len(frames))),
    }
  # body19 reads a file: write the samples to a temporary one.
  with tempfile.TemporaryDirectory() as folder:
    path = Path(folder) / "span.npz"
    np.savez(path, **arrays)
    clip = body19.load_clip(path, robot, SOMA_RIG, meshes=meshes, out_fps=FPS)
  hands = [kin.load_model(robot.model_path).body(f"{side}_hand").id for side in ("left", "right")]
  for scene_object in clip.objects:
    # body19 names an object `<index>_<name>`. Bit 1 of `held_by` is the left hand, and bit 2 the right hand.
    held = objects.held_by[int(scene_object.name.split("_", 1)[0]), nearest]
    scene_object.holds = {hand: (held & bit > 0).astype(np.float64) for hand, bit in zip(hands, (1, 2))}
  if len(clip.source.targets) != len(frames):
    raise RuntimeError(f"body19 gave {len(clip.source.targets)} frames for {len(frames)} samples")
  return clip


def solve_span(
  human: Human, objects: Objects | None, start: float, end: float, source: str, robot: Robot, meshes: dict[str, Path]
) -> Solution:
  """Solve the robot motion of the span from `start` to `end` (inclusive), source seconds."""
  begin = clock.perf_counter()
  lo, hi = round(start * human.fps), round(end * human.fps) + 1
  omni = source in OMNI_SOURCES
  if human.skeleton == "soma":
    joints = list(range(len(human.names)))
    scale = float(soma_reader.bound_rig(robot, SOMA_RIG)["smpl_scale"])
  else:
    joints = body19_joints(human, body19.BODIES)
    soma = soma_reader.bound_rig(robot, SOMA_RIG)
    scale = float(soma["smpl_scale"]) / body19.rest_skin(soma, human.rest_pos[joints].astype(np.float64))[2]
  time_scale = 1.0 if source in REAL_TIME_SOURCES else float(np.sqrt(scale))
  step = robot_steps(lo / human.fps, (hi - 1) / human.fps, time_scale)
  frames = np.clip(step / (FPS * time_scale) * human.fps, lo, hi - 1)
  if human.skeleton == "soma":
    clip = soma_clip(human.names, *sample(human, lo, hi, frames, joints), robot)
  else:
    clip = body19_clip(human, objects if omni else None, lo, hi, frames, joints, scale, robot, meshes)
  problem = roto.build_problem(clip, robot)
  qpos, info = (
    roto.omni.solve(problem, roto.omni.OmniConfig(max_iter=OMNI_MAX_ITER))
    if omni
    else roto.solve(problem, roto.SqpConfig())
  )
  # clip_qa reads the floor and scale of the clip from the solver info, as `roto.retarget.clip.solve_clip` gives it.
  info.update(clip.info)
  model = kin.load_model(robot.model_path)
  qa = clip_qa(qpos, info, clip.source, model, clip_robot(clip, robot).slots, clip.ground)
  record = {
    "mode": "omniroto" if omni else "roto",
    "frames": info["frames"],
    "iterations": info["iterations"],
    "reason": info["reason"],
    "solve_s": round(info["time_s"], 3),
    "total_s": round(clock.perf_counter() - begin, 3),
    "max_violations": info["max_violations"],
    "source_floor": clip.info["source_floor"],
    "qa": qa,
    "assets": versions(robot, clip.files)["assets"],
  }
  # body19 names an object `<index>_<name>`.
  names = [scene_object.name.split("_", 1)[1] for scene_object in getattr(clip, "objects", ())]
  return Solution(
    start=step[0] / (FPS * time_scale),
    scale=scale,
    time_scale=time_scale,
    floor=float(clip.info["source_floor"]["z0"]),
    qpos=qpos,
    objects=names,
    info=record,
  )


def joint_names(robot: Robot) -> list[str]:
  """Return the hinge joints of the robot, in qpos order after the root."""
  model = kin.load_model(robot.model_path)
  return [model.joint(j).name for j in range(1, model.njnt)]


def write_robot(stream: rr.RecordingStream, names: list[str], solutions: list[Solution]) -> None:
  """Write the robot motion of each kept span: the root, the joints, and the facts of each span."""
  stream.log(f"/{ROBOT_LAYER}/info", rr.AnyValues(joint_names=names), static=True)
  stream.log(
    f"/{ROBOT_LAYER}/spans",
    rr.AnyValues(
      start_s=[solution.start for solution in solutions],
      frames=[len(solution.qpos) for solution in solutions],
      floor_m=[solution.floor for solution in solutions],
      # Rerun fixes the type of an AnyValues name for the process, and the `objects` property is a count.
      object_names=[" ".join(solution.objects) for solution in solutions],
      info=[json.dumps(solution.info) for solution in solutions],
    ),
    static=True,
  )
  for solution in solutions:
    _, robot_time = solution.times()
    indexes = timelines(robot_time)
    send_root(stream, f"/{ROBOT_LAYER}/root", indexes, solution.qpos[:, :3], solution.qpos[:, 3:7])
    send_scalars(stream, f"/{ROBOT_LAYER}/joint_positions", indexes, solution.qpos[:, 7:], names)


def read_robot(recording: Recording) -> tuple[list[str], list[Solution]]:
  """Return the joint names and the solutions of a recording of the robot layer. A solution keeps float32 precision."""
  names = recording.static[f"/{ROBOT_LAYER}/info"]["joint_names"]
  spans = recording.static[f"/{ROBOT_LAYER}/spans"]
  root = recording.series[f"/{ROBOT_LAYER}/root"]
  joints = recording.series[f"/{ROBOT_LAYER}/joint_positions"]
  scale = float(recording.properties["retargeting"]["scale"][0])
  time_scale = float(recording.properties["retargeting"]["time_scale"][0])
  solutions, first = [], 0
  for start, frames, floor, objects, info in zip(
    spans["start_s"], spans["frames"], spans["floor_m"], spans["object_names"], spans["info"]
  ):
    rows = slice(first, first + int(frames))
    qpos = np.concatenate(
      [root["translation"][rows], root["quaternion"][rows][:, [3, 0, 1, 2]], joints["scalars"][rows]], axis=1
    ).astype(np.float64)
    solutions.append(Solution(float(start), scale, time_scale, float(floor), qpos, objects.split(), json.loads(info)))
    first += int(frames)
  return names, solutions


def span_rows(segment: str, solutions: list[Solution]) -> list[dict]:
  """Return the rows of `spans/lite_pro.parquet` of a segment: one per solved span, with its QA record.

  The bounds are robot time, as the `time` timeline of the robot layers. The human time of each span is beside them.
  """
  rows = []
  for index, solution in enumerate(solutions):
    human_time, robot_time = solution.times()
    info = solution.info
    rows.append(
      {
        "rerun_segment_id": segment,
        "rerun_span_id": f"{segment}/{ROBOT_LAYER}/{index}",
        "time:start": float(robot_time[0]),
        "time:end": float(robot_time[-1]),
        "human_time_start_s": float(human_time[0]),
        "human_time_end_s": float(human_time[-1]),
        "scale": solution.scale,
        "floor_m": solution.floor,
        "mode": info["mode"],
        "frames": info["frames"],
        "iterations": info["iterations"],
        "reason": info["reason"],
        "solve_s": info["solve_s"],
        "object_names": " ".join(solution.objects),
        "qa": json.dumps(info["qa"]),
      }
    )
  return rows


def retargeting_properties(solutions: list[Solution]) -> dict:
  """Return the `retargeting` properties of a segment."""
  version = omniroto_version()
  return {
    "robot": "lite_pro",
    "mode": solutions[0].info["mode"],
    "scale": solutions[0].scale,
    "time_scale": solutions[0].time_scale,
    "spans": len(solutions),
    "robot_duration_s": float(sum(len(s.qpos) - 1 for s in solutions)) / FPS,
    "omniroto_version": version["version"],
    "omniroto_commit": version["commit"],
  }
