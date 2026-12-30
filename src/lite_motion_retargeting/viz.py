import shutil
from collections.abc import Container
from pathlib import Path

import numpy as np
import rerun as rr
import rerun.blueprint as rrb
from rerun.mjcf import MjcfTree

from .human import BODY19, Audio, Camera, Human, Objects, body19_joints, matrices
from .meshes import drawn_mesh
from .recording import APPLICATION_ID, timelines, xyzw
from .retarget import Solution
from .robot import robot_dir
from .s0 import FPS, Span

WORLD = "world"
CAMERA = "/camera"
LENS = "/camera/lens"
AUDIO = "/audio"
CAMERA_IMAGE = (1920, 1080)
# How far the 3D view starts from a robot without objects, in meters.
EYE_DISTANCE = 2.2
DRAW_FPS = 30
ROBOT_NAME = "lite_pro"
OBJECT_COLOR = (90, 140, 230)
FURNITURE_COLOR = (150, 160, 180, 70)
BODY19_STICKS = (
  ("pelvis", "left_hip"),
  ("left_hip", "left_knee"),
  ("left_knee", "left_foot"),
  ("left_foot", "left_toe"),
  ("pelvis", "right_hip"),
  ("right_hip", "right_knee"),
  ("right_knee", "right_foot"),
  ("right_foot", "right_toe"),
  ("pelvis", "waist"),
  ("waist", "chest"),
  ("chest", "neck"),
  ("neck", "head"),
  ("chest", "left_shoulder"),
  ("left_shoulder", "left_elbow"),
  ("left_elbow", "left_hand"),
  ("chest", "right_shoulder"),
  ("right_shoulder", "right_elbow"),
  ("right_elbow", "right_hand"),
)


def robot_tree() -> MjcfTree:
  return MjcfTree.from_file_path(
    robot_dir() / "lite_pro_visual.xml", ROBOT_NAME, static_transform_entity_path=f"/{ROBOT_NAME}/tf_static"
  )


def write_assets(dataset: Path, meshes: dict[str, Path]) -> None:
  folder = dataset / "assets"
  folder.mkdir(parents=True, exist_ok=True)
  with rr.RecordingStream(APPLICATION_ID, recording_id=f"{ROBOT_NAME}_asset") as stream:
    stream.save(str(folder / f"{ROBOT_NAME}.rrd"))
    robot_tree().log_to_recording(stream)
  if not meshes:
    return
  (folder / "objects").mkdir(exist_ok=True)
  with rr.RecordingStream(APPLICATION_ID, recording_id="objects_asset") as stream:
    stream.save(str(folder / "objects.rrd"))
    for kind, mesh in meshes.items():
      shutil.copyfile(mesh, folder / "objects" / f"{kind}.obj")
      stream.log(f"/objects/{kind}", rr.Asset3D(path=folder / "objects" / f"{kind}.obj"), static=True)


def dataset_meshes(dataset: Path) -> dict[str, Path]:
  return {path.stem: path for path in sorted((dataset / "assets" / "objects").glob("*.obj"))}


def _send_sticks(
  stream: rr.RecordingStream, entity: str, indexes: list, points: np.ndarray, pairs: np.ndarray, color: list[int]
) -> None:
  stream.log(entity, rr.CoordinateFrame(frame=WORLD), static=True)
  stream.log(entity, rr.LineStrips3D.from_fields(colors=color, radii=0.008), static=True)
  strips = np.stack([points[:, pairs[:, 0]], points[:, pairs[:, 1]]], axis=2).astype(np.float32)
  stream.send_columns(
    entity,
    indexes=indexes,
    columns=rr.LineStrips3D.columns(strips=list(strips.reshape(-1, 2, 3))).partition([len(pairs)] * len(points)),
  )


def _write_objects(
  stream: rr.RecordingStream,
  indexes: list,
  objects: Objects,
  frames: np.ndarray,
  scale: float,
  down: np.ndarray,
  meshes: dict[str, Path],
  furniture: Container[str],
) -> None:
  """An object with a mesh is drawn by its shape, one with only a size as a box, and any other by its markers."""
  shaped = np.isin(objects.types, list(meshes))
  boxed = ~np.isnan(objects.box_size[:, 0])
  known = ~np.isnan(objects.quat[:, frames, 0])
  quat = np.where(known[..., None], objects.quat[:, frames], np.array([1.0, 0.0, 0.0, 0.0]))
  pos = scale * (objects.pos[:, frames] - down[None])

  for index in np.flatnonzero(shaped & boxed):
    kind, seen = objects.types[index], known[index]
    vertices, triangles, normals, size = drawn_mesh(meshes[kind])
    entity = f"/viz/objects/shapes/{objects.names[index]}"
    color = FURNITURE_COLOR if kind in furniture else OBJECT_COLOR
    # A mesh can have its own unit. The box is in meters.
    metric = scale * np.linalg.norm(objects.box_size[index]) / np.linalg.norm(size)
    stream.log(entity, rr.CoordinateFrame(frame=WORLD), static=True)
    stream.log(
      entity,
      rr.Mesh3D(
        vertex_positions=metric * vertices, triangle_indices=triangles, vertex_normals=normals, albedo_factor=color
      ),
      static=True,
    )
    # The viewer draws a mesh without a pose at the origin, so a lost object gets no size instead.
    stream.send_columns(
      entity,
      indexes=indexes,
      columns=rr.InstancePoses3D.columns(
        translations=np.where(seen[:, None], pos[index], 0.0).astype(np.float32),
        quaternions=xyzw(quat[index]),
        scales=np.repeat(seen[:, None], 3, axis=1).astype(np.float32),
      ),
    )

  shown = known & (boxed & ~shaped)[:, None]
  if shown.any():
    centers = pos + np.einsum("ntij,nj->nti", matrices(quat), scale * np.nan_to_num(objects.box_center))
    stream.log("/viz/objects/boxes", rr.CoordinateFrame(frame=WORLD), static=True)
    stream.log("/viz/objects/boxes", rr.Boxes3D.from_fields(colors=OBJECT_COLOR, fill_mode="solid"), static=True)
    order = np.swapaxes(shown, 0, 1)
    sizes = np.broadcast_to(scale * objects.box_size[:, None], centers.shape)
    stream.send_columns(
      "/viz/objects/boxes",
      indexes=indexes,
      columns=rr.Boxes3D.columns(
        centers=np.swapaxes(centers, 0, 1)[order].astype(np.float32),
        half_sizes=(np.swapaxes(sizes, 0, 1)[order] / 2.0).astype(np.float32),
        quaternions=xyzw(np.swapaxes(quat, 0, 1)[order]),
      ).partition(order.sum(axis=1)),
    )
  if objects.markers.shape[2]:
    markers = objects.markers[:, frames]
    markers = scale * (np.where(~boxed[:, None, None, None], markers, np.nan) - down[None, :, None])
    markers = np.swapaxes(markers, 0, 1).reshape(len(frames), -1, 3)
    seen = ~np.isnan(markers[..., 0])
    stream.log("/viz/objects/markers", rr.CoordinateFrame(frame=WORLD), static=True)
    stream.log("/viz/objects/markers", rr.Points3D.from_fields(colors=OBJECT_COLOR, radii=0.015), static=True)
    stream.send_columns(
      "/viz/objects/markers",
      indexes=indexes,
      columns=rr.Points3D.columns(positions=markers[seen].astype(np.float32)).partition(seen.sum(axis=1)),
    )


def write_viz(
  stream: rr.RecordingStream,
  tree: MjcfTree,
  joint_names: list[str],
  solutions: list[Solution],
  spans: list[Span],
  human: Human,
  objects: Objects | None,
  text: list[tuple[float, str]],
  meshes: dict[str, Path],
  furniture: Container[str] = (),
) -> None:
  for solution in solutions:
    indexes = timelines(solution.times()[1])
    frames = len(solution.qpos)
    stream.send_columns(
      "/viz/base",
      indexes=indexes,
      columns=rr.Transform3D.columns(
        translation=solution.qpos[:, :3].astype(np.float32),
        quaternion=xyzw(solution.qpos[:, 3:7]),
        child_frame=["pelvis"] * frames,
        parent_frame=[WORLD] * frames,
      ),
    )
    for column, name in enumerate(joint_names):
      stream.send_columns(
        f"/viz/joints/{name}",
        indexes=indexes,
        columns=tree.get_joint_by_name(name).compute_transform_columns(solution.qpos[:, 7 + column], clamp=False),
      )

  scale = solutions[0].scale
  frames = np.arange(0, len(human.pos), max(1, round(human.fps / DRAW_FPS)))
  human_time = frames / human.fps
  floor = np.zeros(len(human_time))
  for solution in solutions:
    span_time, _ = solution.times()
    floor[(human_time >= span_time[0] - 1e-6) & (human_time <= span_time[-1] + 1e-6)] = solution.floor
  down = np.stack([np.zeros_like(floor), np.zeros_like(floor), floor], axis=1)
  indexes = timelines(solutions[0].time_scale * human_time)
  points = scale * (human.pos[frames] - down[:, None])
  pairs = np.array([(parent, child) for child, parent in enumerate(human.parents) if parent >= 0])
  _send_sticks(stream, "/viz/human/skeleton", indexes, points, pairs, [255, 150, 40])
  index = dict(zip(BODY19[human.skeleton], body19_joints(human, BODY19[human.skeleton])))
  pairs = np.array([(index[a], index[b]) for a, b in BODY19_STICKS])
  _send_sticks(stream, "/viz/human/body19", indexes, points, pairs, [40, 180, 255])

  starts = np.array([start for start, _ in text])
  stream.send_columns(
    "/viz/text",
    indexes=timelines(solutions[0].time_scale * starts),
    columns=rr.TextDocument.columns(text=[words for _, words in text]),
  )

  contacts = [(span, span.masks[:, 2:]) for span in spans]
  stream.log("/viz/contacts", rr.CoordinateFrame(frame=WORLD), static=True)
  stream.log("/viz/contacts", rr.Points3D.from_fields(colors=[230, 50, 50], radii=0.02), static=True)
  for span, planted in contacts:
    stream.send_columns(
      "/viz/contacts",
      indexes=timelines(span.step / FPS),
      columns=rr.Points3D.columns(positions=span.soles[planted].astype(np.float32)).partition(planted.sum(axis=1)),
    )

  if objects is not None:
    _write_objects(stream, indexes, objects, frames, scale, down, meshes, furniture)


def write_camera(stream: rr.RecordingStream, solutions: list[Solution], time: np.ndarray, camera: Camera) -> None:
  """The camera at `time` (human seconds), placed around the robot as the source places it around the human."""
  first = solutions[0]
  span = np.searchsorted([solution.start for solution in solutions], time + 1e-6, side="right") - 1
  floor = np.array([solution.floor for solution in solutions])[np.maximum(span, 0)]
  indexes = timelines(first.time_scale * time)
  pos = first.scale * (camera.pos - floor[:, None] * [0.0, 0.0, 1.0])
  stream.send_columns(
    CAMERA,
    indexes=indexes,
    columns=rr.Transform3D.columns(
      translation=pos.astype(np.float32),
      quaternion=xyzw(camera.quat),
      child_frame=["camera"] * len(time),
      parent_frame=[WORLD] * len(time),
    ),
  )
  width, height = CAMERA_IMAGE
  focal = height / 2.0 / np.tan(camera.fov_y / 2.0)
  image_from_camera = np.zeros((len(time), 3, 3), dtype=np.float32)
  image_from_camera[:, 0, 0] = image_from_camera[:, 1, 1] = focal
  image_from_camera[:, :, 2] = [width / 2.0, height / 2.0, 1.0]
  stream.send_columns(
    LENS,
    indexes=indexes,
    columns=rr.Pinhole.columns(
      image_from_camera=image_from_camera,
      resolution=[CAMERA_IMAGE] * len(time),
      camera_xyz=[rr.ViewCoordinates.RDF] * len(time),
      child_frame=["camera_image"] * len(time),
      parent_frame=["camera"] * len(time),
    ),
  )


def write_audio(stream: rr.RecordingStream, solutions: list[Solution], audio: Audio) -> None:
  """The music of the take. The viewer plays it from the time at which it is logged, at normal speed."""
  sound = rr.AssetAudio(path=audio.path)
  stream.send_columns(
    AUDIO,
    indexes=timelines(np.array([solutions[0].time_scale * audio.start])),
    columns=rr.AssetAudio.columns(blob=sound.blob, media_type=sound.media_type.as_arrow_array().to_pylist()),
  )


def _with_audio(dataset: Path, view: rrb.View | rrb.Container) -> rrb.View | rrb.Container:
  """A view only plays the music that it shows, so a dataset with music gets a strip with the waveform."""
  if not (dataset / "audio").exists():
    return view
  return rrb.Vertical(view, rrb.AudioView(origin=AUDIO, name="Music"), row_shares=[8, 1])


def write_camera_blueprint(dataset: Path) -> None:
  rrb.Blueprint(
    _with_audio(
      dataset,
      rrb.Spatial3DView(
        origin="/",
        name="Camera",
        contents=[f"/{ROBOT_NAME}/**", "/viz/base", "/viz/joints/**", LENS],
        spatial_information=rrb.SpatialInformation(target_frame=WORLD),
        eye_controls=rrb.EyeControls3D(tracking_entity=LENS),
        # The view needs the lens to follow it, but would draw its frustum around the picture.
        overrides={LENS: rr.Pinhole.from_fields(color=[0, 0, 0, 0], line_width=0.0)},
      ),
    ),
    rrb.BlueprintPanel(state="collapsed"),
    rrb.SelectionPanel(state="collapsed"),
    rrb.TimePanel(state="collapsed", timeline="time"),
  ).save(APPLICATION_ID, dataset / "camera.rbl")


def write_blueprint(dataset: Path) -> None:
  rrb.Blueprint(
    _with_audio(
      dataset,
      rrb.Horizontal(
        rrb.Spatial3DView(
          origin="/",
          name="Lite Pro",
          contents=[f"/{ROBOT_NAME}/**", "/viz/**"],
          spatial_information=rrb.SpatialInformation(target_frame=WORLD),
          overrides={
            "/viz/human/body19": rrb.EntityBehavior(visible=False),
            # The view has no distance setting. It stands off by 1.5 times the half-diagonal of what it draws, which
            # cuts off the head and feet of a lone robot. Two invisible points above and below the pelvis make it step
            # back: the viewer counts points as twice as far apart as they are, hence the 3.
            "/viz/base": [
              rr.CoordinateFrame(frame="pelvis"),
              rr.Points3D(np.outer([-1.0, 1.0], [0.0, 0.0, EYE_DISTANCE / 3.0]), radii=0.0, colors=[0, 0, 0, 0]),
            ],
          },
        ),
        rrb.Vertical(
          rrb.TimeSeriesView(origin="/s0/velocity_labels", name="velocity labels"),
          rrb.TextDocumentView(origin="/viz/text", name="task"),
          row_shares=[3, 1],
        ),
        column_shares=[3, 1],
      ),
    ),
    rrb.TimePanel(state="expanded", timeline="time"),
  ).save(APPLICATION_ID, dataset / "blueprint.rbl")
