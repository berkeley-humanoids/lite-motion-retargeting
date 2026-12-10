"""The bridge from the human layer to omniroto, and the robot layer that it fills: `lite`, named after the robot.

omniroto retargets a human to a robot by the surface of the SOMA body: it skins the SOMA template mesh with the
human pose, takes target points and normals on it, and solves the whole trajectory for the robot pose that matches
them (`roto.solve`), or that also keeps the robot in contact with the objects and off them (`roto.omni.solve`).

The bridge reads only the human layer, and feeds omniroto in one of two ways:

- `soma` skeleton (BONES-SEED, SOMA Uniform): the local rotations of the 78 SOMA joints, as `roto.datasets.soma`
  reads them from a BVH file. Thus a SEED segment solves as omniroto solves the BVH file itself.
- any other skeleton: the 19 bodies of `roto.omni.body19`, with rest-normalized rotations, and the objects.

omniroto runs on its own clock. A source of scale s plays at sqrt(s) of its speed on the robot (`roto.datasets.timing`,
the time rule of a pendulum), at 30 Hz. So a robot frame has a robot time, and the human time of the pose it copies:
`robot time = time_scale * human time`, with `time_scale = sqrt(s)`, everywhere in a segment. The `time` timeline of
each layer runs on the clock of that layer: human time in the base and human layers, robot time in the robot layers.

The robot world is the human world scaled by s about the origin, with the floor that omniroto estimates for the span
moved to z = 0: a human point p maps to `s * (p - [0, 0, floor])`.
"""

import importlib.metadata
import json
import tempfile
import time as clock
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import rerun as rr
import roto
import roto.omni
from roto import kin
from roto.datasets import soma as soma_reader
from roto.datasets import timing
from roto.omni import body19
from roto.retarget.clip import Clip, clip_robot, versions
from roto.retarget.problem import Robot, Source
from roto.retarget.qa import clip_qa

from .human import BODY19, Human, Objects, matrices
from .recording import Recording, send_root, send_scalars, timelines

REPOSITORY = Path(__file__).resolve().parents[2]
ROBOT = REPOSITORY / "assets" / "lite_pro"
# omniroto's reference SOMA rig (md5 b4d94b89), from `roto.datasets.soma.prepare`. It holds the SEED SOMA shapes,
# so it stays out of git.
SOMA_RIG = REPOSITORY / ".cache" / "soma_rig.npz"
# Sources whose segments solve with the object terms of OmniRoto, with or without objects in a span.
OMNI_SOURCES = ("robomocap", "omomo", "hiphi")
# omniroto's iteration cap in OmniRoto mode. Its default, 30, stops some solves with objects before they converge, with
# bodies up to 16 cm from the converged pose. On the HiPHI and OMOMO pilots, 100 gives the result of 300 on 9 of the
# 10 spans that stop at 30.
OMNI_MAX_ITER = 100


@dataclass
class Solution:
  """The robot motion of one kept span, at 30 Hz on the robot clock.

  Attributes:
    start: Source time of the first robot frame, s.
    scale: Robot size over human size.
    floor: Height of the floor that omniroto estimates for the span, in the human world, m.
    qpos: (T, nq) root position, root rotation (wxyz), hinges in model order.
    objects: Names of the objects that the solve used.
    info: Solver facts and QA record.
  """

  start: float
  scale: float
  floor: float
  qpos: np.ndarray
  objects: list[str]
  info: dict

  def times(self) -> tuple[np.ndarray, np.ndarray]:
    """Return the human time and the robot time of each frame, s."""
    robot_time = np.sqrt(self.scale) * self.start + np.arange(len(self.qpos)) / timing.OUTPUT_FPS
    return robot_time / np.sqrt(self.scale), robot_time


def load_robot() -> Robot:
  return roto.load_robot(ROBOT)


def omniroto_version() -> dict:
  """Return the version of omniroto and the git commit it was installed from."""
  distribution = importlib.metadata.distribution("roto-motion")
  url = json.loads(distribution.read_text("direct_url.json") or "{}")
  return {"version": distribution.version, "commit": url.get("vcs_info", {}).get("commit_id", "")}


def soma_clip(human: Human, lo: int, hi: int, robot: Robot) -> Clip:
  """Return the omniroto clip of frames [lo, hi) of a SOMA human, as `roto.datasets.soma.load_clip` reads a BVH file.

  The local rotation of a joint is the inverse world rotation of its parent times its own. omniroto keeps the Root
  joint and the fingers at their rest rotation, and puts the Hips at its position channels, in the frame of the Root.
  """
  soma = soma_reader.bound_rig(robot, SOMA_RIG)
  public = soma["public_joint_names"].tolist()
  order = [human.names.index(name) for name in public]
  rotation = matrices(human.quat[lo:hi, order])
  local = np.swapaxes(rotation[:, soma["public_parent_ids"][1:]], -1, -2) @ rotation[:, 1:]
  local = np.concatenate([np.broadcast_to(np.eye(3), (hi - lo, 1, 3, 3)), local], axis=1)
  local[:, soma["finger_mask"].astype(bool)] = np.eye(3)
  hips, root = soma["hips_index"], 0
  offset = human.pos[lo:hi, order[hips]] - human.pos[lo:hi, order[root]]
  hips_pos = np.einsum("tji,tj->ti", rotation[:, root], offset)

  scale = float(soma["smpl_scale"])
  tau = timing.source_frames(hi - lo, human.fps, scale)
  feet = [public.index(name) for name in ("LeftToeBase", "RightToeBase", "LeftFoot", "RightFoot")]
  targets, normals, foot_points = [], [], []
  for chunk in range(0, len(tau), soma_reader.CHUNK):
    t = tau[chunk : chunk + soma_reader.CHUNK]
    first, last = int(t[0]), int(np.ceil(t[-1]))
    rot, pos = timing.resample(local[first : last + 1], hips_pos[first : last + 1], t - first)
    transforms = soma_reader.forward_kinematics(rot, pos, soma)
    vertices = soma_reader.to_retarget_frame(soma_reader.skin(soma_reader.skinning_rig(transforms, soma), soma), soma)
    targets.append(soma_reader.slot_points(vertices, soma))
    normals.append(soma_reader.slot_normals(vertices, soma))
    foot_points.append(soma_reader.to_retarget_frame(transforms[:, feet][..., :3, 3], soma))
  targets, foot_points = np.concatenate(targets), np.concatenate(foot_points)
  floor = soma_reader.estimate_floor(targets / scale, robot.slots["body_names"], robot.slots["foot_body_names"])
  down = np.array([0.0, 0.0, scale * floor["z0"]])
  source = Source(
    fps=timing.OUTPUT_FPS,
    targets=targets - down,
    normal_targets=np.concatenate(normals),
    toe=foot_points[:, :2] - down,
    heel=foot_points[:, 2:] - down,
  )
  return Clip(
    source=source, name=f"{lo}_{hi}", info=dict(scale=scale, source_floor=floor), files={"soma_rig": SOMA_RIG}
  )


def body19_clip(
  human: Human, objects: Objects | None, lo: int, hi: int, robot: Robot, meshes: dict[str, Path]
) -> roto.omni.ObjectClip:
  """Return the omniroto clip of frames [lo, hi) of a human by its 19 bodies, with the objects that have a mesh.

  An object goes into the clip if it has a pose in every frame of the span, filled or tracked.
  """
  bodies = [BODY19[human.skeleton][body] for body in body19.BODIES]
  index = [human.names.index(name) for name in bodies]
  arrays = {
    "bodies": np.asarray(body19.BODIES),
    "fps": np.float64(human.fps),
    "pos": human.pos[lo:hi, index],
    "quat": human.rest_normalized(bodies)[lo:hi],
    "rest": human.rest_pos[index],
  }
  if objects is not None:
    count = len(objects.names)
    scale = np.ones(count) if objects.scale is None else objects.scale
    arrays |= {
      "obj_names": np.asarray(objects.names),
      "obj_types": np.asarray(objects.types),
      "obj_pos": np.nan_to_num(objects.pos[:, lo:hi]),
      "obj_quat": np.nan_to_num(objects.quat[:, lo:hi]),
      "obj_valid": ~np.isnan(objects.quat[:, lo:hi, 0]),
      "obj_scale": np.broadcast_to(scale[:, None], (count, hi - lo)),
    }
  # body19 reads a file: write the span to a temporary one.
  with tempfile.TemporaryDirectory() as folder:
    path = Path(folder) / "span.npz"
    np.savez(path, **arrays)
    return body19.load_clip(path, robot, SOMA_RIG, meshes=meshes)


def solve_span(
  human: Human, objects: Objects | None, start: float, end: float, source: str, robot: Robot, meshes: dict[str, Path]
) -> Solution:
  """Solve the robot motion of the span from `start` to `end` (inclusive), source seconds."""
  begin = clock.perf_counter()
  lo, hi = round(start * human.fps), round(end * human.fps) + 1
  omni = source in OMNI_SOURCES
  if human.skeleton == "soma":
    clip = soma_clip(human, lo, hi, robot)
  else:
    clip = body19_clip(human, objects, lo, hi, robot, meshes)
    clip = clip if omni else body19.without_objects(clip)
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
    start=lo / human.fps,
    scale=float(clip.info["scale"]),
    floor=float(clip.info["source_floor"]["z0"]),
    qpos=qpos,
    objects=names,
    info=record,
  )


def joint_names(robot: Robot) -> list[str]:
  """Return the hinge joints of the robot, in qpos order after the root."""
  model = kin.load_model(robot.model_path)
  return [model.joint(j).name for j in range(1, model.njnt)]


def write_lite(stream: rr.RecordingStream, names: list[str], solutions: list[Solution]) -> None:
  """Write the robot motion of each kept span: the root, the joints, and the facts of each span."""
  stream.log("/lite/info", rr.AnyValues(joint_names=names), static=True)
  stream.log(
    "/lite/spans",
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
    send_root(stream, "/lite/root", indexes, solution.qpos[:, :3], solution.qpos[:, 3:7])
    send_scalars(stream, "/lite/joint_positions", indexes, solution.qpos[:, 7:], names)


def read_lite(recording: Recording) -> tuple[list[str], list[Solution]]:
  """Return the joint names and the solutions of a lite-layer recording. A solution keeps float32 precision."""
  names = recording.static["/lite/info"]["joint_names"]
  spans = recording.static["/lite/spans"]
  root, joints = recording.series["/lite/root"], recording.series["/lite/joint_positions"]
  scale = float(recording.properties["retargeting"]["scale"][0])
  solutions, first = [], 0
  for start, frames, floor, objects, info in zip(
    spans["start_s"], spans["frames"], spans["floor_m"], spans["object_names"], spans["info"]
  ):
    rows = slice(first, first + int(frames))
    qpos = np.concatenate(
      [root["translation"][rows], root["quaternion"][rows][:, [3, 0, 1, 2]], joints["scalars"][rows]], axis=1
    ).astype(np.float64)
    solutions.append(Solution(float(start), scale, float(floor), qpos, objects.split(), json.loads(info)))
    first += int(frames)
  return names, solutions


def span_rows(segment: str, solutions: list[Solution]) -> list[dict]:
  """Return the rows of `spans/lite.parquet` of a segment: one per solved span, with its QA record.

  The bounds are robot time, as the `time` timeline of the robot layers. The human time of each span is beside them.
  """
  rows = []
  for index, solution in enumerate(solutions):
    human_time, robot_time = solution.times()
    info = solution.info
    rows.append(
      {
        "rerun_segment_id": segment,
        "rerun_span_id": f"{segment}/lite/{index}",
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
    "time_scale": float(np.sqrt(solutions[0].scale)),
    "spans": len(solutions),
    "robot_duration_s": float(sum(len(s.qpos) - 1 for s in solutions)) / timing.OUTPUT_FPS,
    "omniroto_version": version["version"],
    "omniroto_commit": version["commit"],
  }
