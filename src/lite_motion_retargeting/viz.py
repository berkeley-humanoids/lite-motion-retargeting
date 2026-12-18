"""What the viewer draws: the viz layer of a segment, the shared assets of a dataset, and its blueprint.

The viz layer draws in the robot world: the robot, the human scaled into that world as a stick figure, the objects as
boxes around their meshes (markers for an object without a mesh), and the planted soles. Its `time` is robot time, as
in the other robot layers: one second of the human lasts `time_scale` seconds, in step with the robot.
"""

import shutil
from pathlib import Path

import numpy as np
import rerun as rr
import rerun.blueprint as rrb
from rerun.mjcf import MjcfTree

from .human import BODY19, Human, Objects, body19_joints, matrices
from .recording import APPLICATION_ID, timelines, xyzw
from .retarget import ROBOT, Solution
from .s0 import FPS, Span

WORLD = "world"
# Hz. The rate at which the viz layer draws the human and the objects.
DRAW_FPS = 30
ROBOT_NAME = "lite_pro"
# The sticks of the 19 bodies of omniroto: a simpler figure than the full source skeleton.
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
  """Load the viewer model of the robot under `/lite_pro`, with its frames named after its bodies.

  The viewer model has the bodies and joints of the omniroto model, and the meshes of the hands. The omniroto model
  draws each hand as a hull of vertices, which the MJCF loader of Rerun skips.
  """
  return MjcfTree.from_file_path(
    ROBOT / "lite_pro_visual.xml", ROBOT_NAME, static_transform_entity_path=f"/{ROBOT_NAME}/tf_static"
  )


def write_assets(dataset: Path, meshes: dict[str, Path]) -> None:
  """Write `assets/lite_pro.rrd`, and copy the object meshes to `assets/objects/` and into `assets/objects.rrd`.

  The retargeting reads the copied meshes, so a dataset holds all that it needs.
  """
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


def write_viz(
  stream: rr.RecordingStream,
  tree: MjcfTree,
  joint_names: list[str],
  solutions: list[Solution],
  spans: list[Span],
  human: Human,
  objects: Objects | None,
  text: list[tuple[float, str]],
) -> None:
  """Write the robot of each solved span, the human, the objects and the planted soles in the robot world, and the
  task text of the base layer, all on robot time."""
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

  # The human and the objects map to the robot world by the scale of the segment and the floor of each span.
  scale = solutions[0].scale
  # The viewer needs no more than DRAW_FPS of the human and the objects.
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

  if objects is None:
    return
  boxed = ~np.isnan(objects.box_size[:, 0])
  known = ~np.isnan(objects.quat[:, frames, 0])
  shown = known & boxed[:, None]
  # A lost object has no pose. The identity stands in for its rotation; the viewer does not show it.
  quat = np.where(known[..., None], objects.quat[:, frames], np.array([1.0, 0.0, 0.0, 0.0]))
  centers = scale * (objects.pos[:, frames] - down[None]) + np.einsum(
    "ntij,nj->nti", matrices(quat), scale * np.nan_to_num(objects.box_center)
  )
  stream.log("/viz/objects/boxes", rr.CoordinateFrame(frame=WORLD), static=True)
  stream.log("/viz/objects/boxes", rr.Boxes3D.from_fields(colors=[90, 140, 230], fill_mode="solid"), static=True)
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
    stream.log("/viz/objects/markers", rr.Points3D.from_fields(colors=[90, 140, 230], radii=0.015), static=True)
    stream.send_columns(
      "/viz/objects/markers",
      indexes=indexes,
      columns=rr.Points3D.columns(positions=markers[seen].astype(np.float32)).partition(seen.sum(axis=1)),
    )


def write_blueprint(dataset: Path) -> None:
  """Write `blueprint.rbl`: the robot and the human in 3D, beside the velocity labels and the task text.

  The 19-body figure is hidden: show it in the viewer to see what omniroto reads.
  """
  rrb.Blueprint(
    rrb.Horizontal(
      rrb.Spatial3DView(
        origin="/",
        name="Lite Pro",
        contents=[f"/{ROBOT_NAME}/**", "/viz/**"],
        spatial_information=rrb.SpatialInformation(target_frame=WORLD),
        overrides={"/viz/human/body19": rrb.EntityBehavior(visible=False)},
      ),
      rrb.Vertical(
        rrb.TimeSeriesView(origin="/s0/velocity_labels", name="velocity labels"),
        rrb.TextDocumentView(origin="/viz/text", name="task"),
        row_shares=[3, 1],
      ),
      column_shares=[3, 1],
    ),
    rrb.TimePanel(state="expanded", timeline="time"),
  ).save(APPLICATION_ID, dataset / "blueprint.rbl")
