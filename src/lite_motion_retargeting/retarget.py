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
from .robot import CACHE, robot_dir
from .spans import SHORT_GAP, longer

ROBOT_STATURE = 1.42
SOMA_RIG = CACHE / "soma_rig.npz"
OMNI_SOURCES = ("robomocap", "omomo", "hiphi", "parahome")
REAL_TIME_SOURCES = ("mmd",)
AUTHORED_FLOOR_SOURCES = ("mmd",)
OMNI_MAX_ITER = 100
PARKED = 10.0
FPS = 50


@dataclass
class Solution:
  start: float
  scale: float
  time_scale: float
  floor: float
  qpos: np.ndarray
  objects: list[str]
  info: dict

  def steps(self) -> np.ndarray:
    return round(self.time_scale * self.start * FPS) + np.arange(len(self.qpos))

  def times(self) -> tuple[np.ndarray, np.ndarray]:
    robot_time = self.steps() / FPS
    return robot_time / self.time_scale, robot_time


def load_robot() -> Robot:
  robot = roto.load_robot(robot_dir())
  return replace(robot, soma={**robot.soma, "robot_height": np.float64(ROBOT_STATURE)})


def omniroto_version() -> dict:
  distribution = importlib.metadata.distribution("roto-motion")
  url = json.loads(distribution.read_text("direct_url.json") or "{}")
  return {"version": distribution.version, "commit": url.get("vcs_info", {}).get("commit_id", "")}


def robot_steps(start: float, end: float, time_scale: float) -> np.ndarray:
  return np.arange(np.ceil(time_scale * start * FPS - 1e-9), np.floor(time_scale * end * FPS + 1e-9) + 1).astype(
    np.int64
  )


def soma_clip(names: list[str], rotation: np.ndarray, pos: np.ndarray, robot: Robot) -> Clip:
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


def rest_floor(rest_pos: np.ndarray, robot: Robot) -> float:
  soma = soma_reader.bound_rig(robot, SOMA_RIG)
  offsets, weights, _ = body19.rest_skin(soma, rest_pos)
  vertices = body19.skin(rest_pos[None], np.eye(3)[None, None].repeat(len(rest_pos), axis=1), offsets, weights)
  feet = np.isin(robot.slots["body_names"], robot.slots["foot_body_names"])
  return float(soma_reader.slot_points(vertices, soma)[0, feet, 2].min())


def on_authored_floor(clip: Clip, z0: float) -> Clip:
  """Put the floor at `z0` in place of the estimate, which takes a dip of the toes below the stage for the floor."""
  estimate = clip.info["source_floor"]
  up = np.array([0.0, 0.0, clip.info["scale"] * (estimate["z0"] - z0)])
  source = clip.source
  return replace(
    clip,
    source=replace(source, targets=source.targets + up, toe=source.toe + up, heel=source.heel + up),
    info=clip.info | {"source_floor": estimate | {"z0": z0, "estimated_z0": estimate["z0"], "note": "ok"}},
  )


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
  rotation, pos = sample(human, lo, hi, frames, joints)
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
    tracked = np.isfinite(objects.quat[:, lo:hi]).all(axis=(1, 2))
    placed = np.isfinite(objects.box_center).all(axis=1)
    keep = tracked & placed & np.isin(objects.types, list(meshes))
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
  with tempfile.TemporaryDirectory() as folder:
    path = Path(folder) / "span.npz"
    np.savez(path, **arrays)
    clip = body19.load_clip(path, robot, SOMA_RIG, meshes=meshes, out_fps=FPS)
  hands = [kin.load_model(robot.model_path).body(f"{side}_hand").id for side in ("left", "right")]
  for scene_object in clip.objects:
    held = objects.held_by[int(scene_object.name.split("_", 1)[0]), nearest]
    scene_object.holds = {hand: (held & bit > 0).astype(np.float64) for hand, bit in zip(hands, (1, 2))}
  if len(clip.source.targets) != len(frames):
    raise RuntimeError(f"body19 gave {len(clip.source.targets)} frames for {len(frames)} samples")
  return clip


def solve_span(
  human: Human, objects: Objects | None, start: float, end: float, source: str, robot: Robot, meshes: dict[str, Path]
) -> Solution:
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
  if source in AUTHORED_FLOOR_SOURCES:
    clip = on_authored_floor(clip, rest_floor(human.rest_pos[joints].astype(np.float64), robot))
  problem = roto.build_problem(clip, robot)
  qpos, info = (
    roto.omni.solve(problem, roto.omni.OmniConfig(max_iter=OMNI_MAX_ITER))
    if omni
    else roto.solve(problem, roto.SqpConfig())
  )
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
  model = kin.load_model(robot.model_path)
  return [model.joint(j).name for j in range(1, model.njnt)]


def write_robot(stream: rr.RecordingStream, names: list[str], solutions: list[Solution]) -> None:
  stream.log(f"/{ROBOT_LAYER}/info", rr.AnyValues(joint_names=names), static=True)
  stream.log(
    f"/{ROBOT_LAYER}/spans",
    rr.AnyValues(
      start_s=[solution.start for solution in solutions],
      frames=[len(solution.qpos) for solution in solutions],
      floor_m=[solution.floor for solution in solutions],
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
