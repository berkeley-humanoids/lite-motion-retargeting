"""Write a take as one segment of a Rerun catalog dataset: one directory per layer, one recording per segment.

A dataset holds one source. The segment ID is the recording ID of each layer of the segment:

    base/<segment>.rrd        the source as published, at the source rate, and the task text
    human/<segment>.rrd       the bodies of the source as world poses, and its repaired objects,
                              at the source rate (a G1 source writes g1/ in its place)
    retargeted/<segment>.rrd  the Lite Pro root and joints that the IK reached, and its goals, 50 Hz
    s0/<segment>.rrd          what System 0 trains on, 50 Hz (``s0.py``)
    viz/<segment>.rrd         what the viewer draws, 50 Hz
    spans/human.parquet       the span table of the human layers (``spans.py``)
    assets/lite_pro.rrd       the Lite Pro MJCF, static, shared by every segment
    assets/objects.rrd        the mesh of each object type, for a source with objects
    blueprint.rbl             the viewer layout

A catalog query merges every layer of a segment, so each layer writes under its own entity
root. Every layer has the ``time`` timeline, the duration from the start of the take. The
50 Hz layers also have the ``step`` timeline, a dense frame index from 0, which the dataloader
samples by. Every recording holds the recording properties of its segment in the ``motion``
group, the facts of the source, so a recording read on its own still says what it is. The
retargeted, s0 and viz layers add the ``retargeting`` group, the facts of the retarget.

The data layers store poses as ``Transform3D`` for one body and ``InstancePoses3D`` for many,
with no frame names, and the names of the bodies and joints as static ``AnyValues`` in
``/<layer>/info``. Each ``Scalars`` entity also names its series with a static
``SeriesLines``, which the plots show. One row of ``InstancePoses3D`` holds every body of a frame, which takes
half the space of one entity per body. Only the viz layer uses named frames, because the
MJCF asset draws the robot from them. The asset logs every MJCF frame relation as static, at
the zero pose. The viz layer logs the relations that move, over time, on entities of its
own, which Rerun takes over the static ones. The MJCF names its root frame ``world``, and
every layer draws in it.

A source with objects adds them to four layers: ``/base/objects`` as published, at the source
rate, unless the base channels hold them; ``/human/objects`` repaired where the tracker lost
them, with the track state of each pose (``sources/object_repair.py``); ``/retargeted/objects``
in the room of the robot at 50 Hz, which is the room of the capture scaled as the robot path
is; and boxes and markers in ``/viz/objects``. The ``types`` of ``/<layer>/objects/info`` name
the meshes in ``assets/objects.rrd``.

Arrays here use wxyz quaternions. The recordings store xyzw, as Rerun does.
"""

from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import rerun as rr
import rerun.blueprint as rrb
from lite_description import get_mjcf_path
from rerun.mjcf import MjcfTree

from .kinematics import quat_matrices
from .s0 import KEY_BODIES, MASKS, VELOCITY_LABELS, S0Fields
from .sources.base import Base
from .sources.robomocap import Objects
from .store import FPS

APPLICATION_ID: str = "motion-dataset"
ROBOT: str = "lite_pro"
WORLD: str = "world"

#: The layer of the source bodies of a human source.
HUMAN: str = "human"


def layer_path(out: Path, layer: str, segment: str) -> Path:
    return out / layer / f"{segment}.rrd"


@contextmanager
def open_layer(out: Path, layer: str, segment: str, properties: dict[str, dict]) -> Iterator[rr.RecordingStream]:
    """Open the recording of one layer of a segment, and write its recording properties, one group per key.

    The recording file goes in place only when it is complete, so a run that stopped leaves no
    file that looks whole.
    """
    path = layer_path(out, layer, segment)
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_name(f"{path.name}.part")
    with rr.RecordingStream(APPLICATION_ID, recording_id=segment) as stream:
        stream.save(str(part))
        stream.send_recording_name(segment)
        for group, values in properties.items():
            # AnyValues drops an empty string, unless the process logged a non-empty string under
            # the same name before. A one-element list keeps it.
            values = {key: [value] if isinstance(value, str) else value for key, value in values.items()}
            stream.send_property(group, rr.AnyValues(**values))
        yield stream
    part.replace(path)


def timelines(frames: int, fps: float, step: bool) -> list[rr.TimeColumn]:
    """Return ``time`` for ``frames`` samples at ``fps``, and ``step`` if ``step``."""
    index = np.arange(frames)
    columns = [rr.TimeColumn("time", duration=index / fps)]
    if step:
        columns.append(rr.TimeColumn("step", sequence=index))
    return columns


def _xyzw(quat: np.ndarray) -> np.ndarray:
    return np.ascontiguousarray(quat[..., [1, 2, 3, 0]], dtype=np.float32)


def _send_scalars(
    stream: rr.RecordingStream, entity: str, indexes: list[rr.TimeColumn], values: np.ndarray, names: list[str]
) -> None:
    """Send ``(T, N)`` values as Scalars, one row of N values per frame, with a name for each series."""
    stream.log(entity, rr.SeriesLines(names=names), static=True)
    stream.send_columns(
        entity,
        indexes=indexes,
        columns=rr.Scalars.columns(scalars=values.astype(np.float64).reshape(-1)).partition([values.shape[1]] * len(values)),
    )


def _poses(pos: np.ndarray, quat: np.ndarray) -> rr.ComponentColumnList:
    """Return ``(T, B, 3)`` positions and wxyz ``(T, B, 4)`` as InstancePoses3D, one row of B poses per frame."""
    return rr.InstancePoses3D.columns(
        translations=pos.reshape(-1, 3).astype(np.float32), quaternions=_xyzw(quat).reshape(-1, 4)
    ).partition([pos.shape[1]] * len(pos))


def _root(pos: np.ndarray, quat: np.ndarray) -> rr.ComponentColumnList:
    """Return the root pose ``(T, 3)`` and wxyz ``(T, 4)`` as Transform3D, with no frame names."""
    return rr.Transform3D.columns(translation=pos.astype(np.float32), quaternion=_xyzw(quat))


def write_base(stream: rr.RecordingStream, base: Base, first: int, frames: int, text: list[tuple[float, str]]) -> None:
    """Write the base layer of a take: its static values, its channels as published, and its text.

    Each channel goes to ``/base/channels`` as one float32 component, one row of values per
    frame, from frame ``first`` of the source. A loader can drop NaN frames at the start of a
    take, and ``first`` keeps the base layer on the same ``time`` as the other layers.
    """
    stream.log("/base/info", rr.AnyValues(**base.info, first_frame=first), static=True)
    indexes = timelines(frames, base.rate, step=False)
    for name, channel in base.channels.items():
        values = channel[first:first + frames].reshape(frames, -1).astype(np.float32)
        stream.send_columns(
            "/base/channels",
            indexes=indexes,
            columns=rr.AnyValues.columns(**{name: values.reshape(-1)}).partition([values.shape[1]] * frames),
        )
    starts, texts = zip(*text, strict=True)
    stream.send_columns(
        "/base/text",
        indexes=[rr.TimeColumn("time", duration=np.asarray(starts, dtype=np.float64))],
        columns=rr.TextDocument.columns(text=list(texts)),
    )


def write_objects(stream: rr.RecordingStream, layer: str, objects: Objects, fps: float, info: dict) -> None:
    """Write the objects of a take under ``/<layer>/objects``: their poses, and what tracked and held them.

    ``info`` adds static values to ``/<layer>/objects/info``, such as the scale of the room.
    Poses hold NaN where an object has no pose. ``markers`` holds the marker positions of each
    object, ``N * K * 3`` values per frame, NaN where unseen. ``scale`` holds the scale of each
    mesh, and ``state`` the track state of each pose, if the objects have them.
    """
    frames = objects.valid.shape[1]
    stream.log(f"/{layer}/objects/info", rr.AnyValues(
        names=list(objects.names),
        types=list(objects.types),
        pose_frames=list(objects.pose_frames),
        sources=list(objects.sources),
        box_centers_m=objects.box_center.reshape(-1),
        box_sizes_m=objects.box_size.reshape(-1),
        markers_per_object=objects.markers.shape[2],
        **info,
    ), static=True)
    indexes = timelines(frames, fps, step=layer != "base")
    pos, quat = np.swapaxes(objects.pos, 0, 1), np.swapaxes(objects.quat, 0, 1)
    stream.send_columns(f"/{layer}/objects/poses", indexes=indexes, columns=_poses(pos, np.nan_to_num(quat)))
    series = {"valid": objects.valid, "quality": objects.quality, "held_by": objects.held_by, "scale": objects.scale, "state": objects.state}
    for name, values in series.items():
        if values is not None:
            _send_scalars(stream, f"/{layer}/objects/{name}", indexes, values.T.astype(np.float64), list(objects.names))
    if objects.markers.shape[2]:
        markers = np.swapaxes(objects.markers, 0, 1).reshape(frames, -1)
        stream.send_columns(
            f"/{layer}/objects/markers", indexes=indexes,
            columns=rr.AnyValues.columns(positions_m=markers.reshape(-1)).partition([markers.shape[1]] * frames),
        )


def room_objects(objects: Objects, scale: float, lift: float, fps: float, frames: int) -> Objects:
    """Return the objects in the room of the robot, at :data:`store.FPS` over ``frames`` frames.

    The room is the capture scaled by ``scale`` about the origin and raised by ``lift``, as the
    retarget maps the source. Each frame takes the nearest source frame.
    """
    index = np.clip(np.round(np.arange(frames) / FPS * fps).astype(int), 0, objects.valid.shape[1] - 1)
    offset = np.array([0.0, 0.0, lift], dtype=np.float32)
    return objects._replace(
        pos=scale * objects.pos[:, index] + offset,
        quat=objects.quat[:, index],
        valid=objects.valid[:, index],
        quality=objects.quality[:, index],
        held_by=objects.held_by[:, index],
        box_center=scale * objects.box_center,
        box_size=scale * objects.box_size,
        markers=scale * objects.markers[:, index] + offset,
        scale=None if objects.scale is None else scale * objects.scale[:, index],
        state=None if objects.state is None else objects.state[:, index],
    )


def write_bodies(
    stream: rr.RecordingStream, layer: str, names: tuple[str, ...], parents: list[str], pos: np.ndarray, quat: np.ndarray, fps: float
) -> None:
    """Write the bodies of a source as world poses: ``(T, B, 3)`` and wxyz ``(T, B, 4)``, z up, metres."""
    stream.log(f"/{layer}/info", rr.AnyValues(body_names=list(names), parent_names=parents), static=True)
    stream.send_columns(f"/{layer}/poses", indexes=timelines(len(pos), fps, step=False), columns=_poses(pos, quat))


def write_filled(stream: rr.RecordingStream, filled: np.ndarray, fps: float) -> None:
    """Write which frames ``(T,)`` of the human layer the loader filled, as 0 or 1."""
    _send_scalars(stream, f"/{HUMAN}/filled", timelines(len(filled), fps, step=False), filled[:, None].astype(np.float64), ["filled"])


def write_retargeted(
    stream: rr.RecordingStream,
    joint_names: tuple[str, ...],
    base_pos: np.ndarray,
    base_quat: np.ndarray,
    joint_pos: np.ndarray,
    goal_links: tuple[str, ...],
    goal_sources: tuple[str, ...],
    goal_pos: np.ndarray,
    goal_quat: np.ndarray,
    goal_errors: np.ndarray,
    fps: int,
) -> None:
    """Write what the IK reached, its goal for each link, and how far it stayed from each goal.

    ``goal_errors`` ``(T, 2G)`` holds the position error of each goal in metres, then its
    rotation error in radians.
    """
    stream.log("/retargeted/info", rr.AnyValues(
        joint_names=list(joint_names), goal_links=list(goal_links), goal_sources=list(goal_sources),
    ), static=True)
    indexes = timelines(len(joint_pos), fps, step=True)
    stream.send_columns("/retargeted/root", indexes=indexes, columns=_root(base_pos, base_quat))
    _send_scalars(stream, "/retargeted/joint_positions", indexes, joint_pos, list(joint_names))
    stream.send_columns("/retargeted/goals", indexes=indexes, columns=_poses(goal_pos, goal_quat))
    _send_scalars(stream, "/retargeted/goal_errors", indexes, goal_errors, [
        *(f"{link}_position" for link in goal_links), *(f"{link}_rotation" for link in goal_links),
    ])


def write_hold(stream: rr.RecordingStream, weight: np.ndarray) -> None:
    """Write how far each arm followed the scaled human arm to hold an object, left first, from 0 to 1."""
    _send_scalars(stream, "/retargeted/hold", timelines(len(weight), FPS, step=True), weight, ["left", "right"])


def write_s0(
    stream: rr.RecordingStream,
    joint_names: tuple[str, ...],
    base_pos: np.ndarray,
    base_quat: np.ndarray,
    joint_pos: np.ndarray,
    fields: S0Fields,
    offsets: np.ndarray,
    fps: int,
) -> None:
    """Write the System 0 layer: the root, the joints, the key bodies, the velocity labels and the masks."""
    stream.log("/s0/info", rr.AnyValues(
        joint_names=list(joint_names),
        key_bodies=list(KEY_BODIES),
        key_body_position_bodies=[position for position, _ in KEY_BODIES.values()],
        key_body_rotation_bodies=[rotation for _, rotation in KEY_BODIES.values()],
        key_body_offsets_wxyz=offsets.reshape(-1),
        velocity_labels=list(VELOCITY_LABELS),
        masks=list(MASKS),
    ), static=True)
    indexes = timelines(len(joint_pos), fps, step=True)
    stream.send_columns("/s0/root", indexes=indexes, columns=_root(base_pos, base_quat))
    _send_scalars(stream, "/s0/root_velocity", indexes, fields.root_velocity, ["vx", "vy", "vz", "wx", "wy", "wz"])
    _send_scalars(stream, "/s0/joint_positions", indexes, joint_pos, list(joint_names))
    _send_scalars(stream, "/s0/joint_velocities", indexes, fields.joint_velocity, list(joint_names))
    stream.send_columns("/s0/key_bodies", indexes=indexes, columns=_poses(fields.key_pos, fields.key_quat))
    _send_scalars(stream, "/s0/velocity_labels", indexes, fields.velocity_labels, list(VELOCITY_LABELS))
    _send_scalars(stream, "/s0/masks", indexes, fields.masks, list(MASKS))


def write_viz(
    stream: rr.RecordingStream,
    tree: MjcfTree,
    joint_names: tuple[str, ...],
    joint_pos: np.ndarray,
    base_pos: np.ndarray,
    base_quat: np.ndarray,
    stick: np.ndarray,
    stick_bones: list[tuple[int, int]],
    soles: np.ndarray,
    contacts: np.ndarray,
    fps: int,
) -> None:
    """Write what the viewer draws: the robot, the source as a stick figure, and the feet in contact.

    The robot is the MJCF asset, moved by the base pose and the joints in ``joint_names``.
    ``stick`` ``(T, B, 3)`` holds the source bodies at 50 Hz, and ``stick_bones`` the pairs of
    bodies that a line joins. ``soles`` ``(T, 2, 3)`` holds the lowest sole point of each foot,
    and ``contacts`` ``(T, 2)`` tells which of them is in contact.
    """
    frames = len(joint_pos)
    indexes = timelines(frames, fps, step=True)
    stream.send_columns("/viz/base", indexes=indexes, columns=rr.Transform3D.columns(
        translation=base_pos.astype(np.float32), quaternion=_xyzw(base_quat),
        child_frame=["pelvis"] * frames, parent_frame=[WORLD] * frames,
    ))
    for column, name in enumerate(joint_names):
        joint = tree.get_joint_by_name(name)
        stream.send_columns(
            f"/viz/joints/{name}", indexes=indexes,
            columns=joint.compute_transform_columns(joint_pos[:, column].astype(np.float64), clamp=False),
        )

    for entity in ("/viz/stick", "/viz/contacts"):
        stream.log(entity, rr.CoordinateFrame(frame=WORLD), static=True)
    parent, child = np.asarray(stick_bones).T
    bones = np.stack([stick[:, parent], stick[:, child]], axis=2).astype(np.float32)
    stream.log("/viz/stick", rr.LineStrips3D.from_fields(colors=[255, 150, 40], radii=0.008), static=True)
    stream.send_columns(
        "/viz/stick", indexes=indexes,
        columns=rr.LineStrips3D.columns(strips=list(bones.reshape(-1, 2, 3))).partition([len(stick_bones)] * frames),
    )
    stream.log("/viz/contacts", rr.Points3D.from_fields(colors=[230, 50, 50], radii=0.02), static=True)
    stream.send_columns(
        "/viz/contacts", indexes=indexes,
        columns=rr.Points3D.columns(positions=soles[contacts].astype(np.float32)).partition(contacts.sum(axis=1)),
    )


def write_viz_objects(stream: rr.RecordingStream, objects: Objects, fps: int) -> None:
    """Draw the objects in the room of the robot: a box around each scanned object, and the
    markers of each object without an aligned scan, such as a table."""
    frames = objects.valid.shape[1]
    indexes = timelines(frames, fps, step=True)
    for entity in ("/viz/objects/boxes", "/viz/objects/markers"):
        stream.log(entity, rr.CoordinateFrame(frame=WORLD), static=True)
    boxed = objects.valid & ~np.isnan(objects.box_size[:, 0])[:, None]
    rotation = quat_matrices(np.nan_to_num(objects.quat))
    centers = objects.pos + np.einsum("ntij,nj->nti", rotation, np.nan_to_num(objects.box_center))
    sizes = np.broadcast_to(objects.box_size[:, None], centers.shape)
    order = np.swapaxes(boxed, 0, 1)
    stream.log("/viz/objects/boxes", rr.Boxes3D.from_fields(colors=[90, 140, 230], fill_mode="solid"), static=True)
    stream.send_columns("/viz/objects/boxes", indexes=indexes, columns=rr.Boxes3D.columns(
        centers=np.swapaxes(centers, 0, 1)[order].astype(np.float32),
        half_sizes=(np.swapaxes(sizes, 0, 1)[order] / 2.0).astype(np.float32),
        quaternions=_xyzw(np.swapaxes(objects.quat, 0, 1)[order]),
    ).partition(order.sum(axis=1)))

    unboxed = objects.valid & np.isnan(objects.box_size[:, 0])[:, None]
    points = np.where(unboxed[..., None, None], objects.markers, np.nan)
    points = np.swapaxes(points, 0, 1).reshape(frames, -1, 3)
    seen = ~np.isnan(points[..., 0])
    stream.log("/viz/objects/markers", rr.Points3D.from_fields(colors=[90, 140, 230], radii=0.015), static=True)
    stream.send_columns("/viz/objects/markers", indexes=indexes, columns=rr.Points3D.columns(
        positions=points[seen].astype(np.float32),
    ).partition(seen.sum(axis=1)))


def write_asset(out: Path) -> Path:
    """Write ``assets/lite_pro.rrd``: the Lite Pro MJCF with its geometry, and every frame relation at the zero pose."""
    path = out / "assets" / f"{ROBOT}.rrd"
    path.parent.mkdir(parents=True, exist_ok=True)
    with rr.RecordingStream(APPLICATION_ID, recording_id=f"{ROBOT}_asset") as stream:
        stream.save(str(path))
        robot_tree().log_to_recording(stream)
    return path


def write_object_asset(out: Path, meshes: dict[str, Path]) -> Path:
    """Write ``assets/objects.rrd``: the mesh of each object type under ``/objects/<type>``, static."""
    path = out / "assets" / "objects.rrd"
    path.parent.mkdir(parents=True, exist_ok=True)
    with rr.RecordingStream(APPLICATION_ID, recording_id="objects_asset") as stream:
        stream.save(str(path))
        for kind, mesh in meshes.items():
            stream.log(f"/objects/{kind}", rr.Asset3D(path=mesh), static=True)
    return path


def robot_tree() -> MjcfTree:
    """Load the Lite Pro MJCF under ``/lite_pro``, with its frames named after its bodies."""
    return MjcfTree.from_file_path(get_mjcf_path(ROBOT), ROBOT, static_transform_entity_path=f"/{ROBOT}/tf_static")


def write_blueprint(out: Path) -> Path:
    """Write ``blueprint.rbl``: the robot and the stick figure in 3D, beside the labels and the task text."""
    path = out / "blueprint.rbl"
    rrb.Blueprint(
        rrb.Horizontal(
            rrb.Spatial3DView(
                origin="/",
                name="Lite Pro",
                contents=[f"/{ROBOT}/**", "/viz/**"],
                spatial_information=rrb.SpatialInformation(target_frame=WORLD),
                overrides={f"/{ROBOT}/collision_geometries": rrb.EntityBehavior(visible=False)},
            ),
            rrb.Vertical(
                rrb.TimeSeriesView(origin="/s0/velocity_labels", name="velocity labels"),
                rrb.TextDocumentView(origin="/base/text", name="task"),
                row_shares=[3, 1],
            ),
            column_shares=[3, 1],
        ),
        rrb.TimePanel(state="expanded"),
    ).save(APPLICATION_ID, path)
    return path
