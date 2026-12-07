from pathlib import Path

import numpy as np
import pyarrow as pa
import rerun as rr
import rerun.blueprint as rrb
from rerun.chunk import RrdReader

from .kinematics import quat_mul
from .robots import model_hash

# The control rate of the training environment.
FPS: int = 50

# The layers of a motion share this id and recording_id=name, so the viewer merges them
# into one recording.
APPLICATION_ID: str = "lite-motion-tracking"

# Loaders index by frame. Time aligns layers that have different rates.
TIMELINE_FRAME: str = "frame"
TIMELINE_TIME: str = "time"

BASE_LAYER: str = "base"
WORLD_FRAME: str = "world"

AXIS_LENGTH: float = 0.12


def write_base_layer(
    root: Path,
    name: str,
    fps: int,
    joint_names: tuple[str, ...],
    joint_pos: np.ndarray,
    body_names: tuple[str, ...],
    body_pos: np.ndarray,
    body_quat: np.ndarray,
) -> Path:
    # The body poses use the frame convention of the source, not of the robot.
    path = root / BASE_LAYER / f"{name}.rrd"
    path.parent.mkdir(parents=True, exist_ok=True)
    with rr.RecordingStream(APPLICATION_ID, recording_id=name) as stream:
        stream.save(str(path), _base_blueprint())
        stream.send_recording_name(name)
        stream.send_property("motion", rr.AnyValues(
            fps=fps, joint_names=list(joint_names), body_names=list(body_names)
        ))
        if joint_names:
            _send_joints(stream, BASE_LAYER, fps, joint_names, joint_pos)
        _send_bodies(stream, f"{BASE_LAYER}/body", fps, body_names, body_pos, body_quat)
    return path


def write_robot_layer(
    root: Path,
    name: str,
    urdf_path: Path,
    fps: int,
    joint_names: tuple[str, ...],
    joint_pos: np.ndarray,
    body_names: tuple[str, ...],
    source_body_names: tuple[str, ...],
    body_pos: np.ndarray,
    body_quat: np.ndarray,
    geometry: bool,
    metrics: dict[str, float],
    active_joints: tuple[str, ...],
) -> Path:
    # body_pos and body_quat are the goal poses, not the poses that the solve reached.
    robot = _robot_name(urdf_path)
    tree = _urdf_tree(urdf_path, robot)
    indexes = _indexes(joint_pos.shape[0], fps)

    path = root / robot / f"{name}.rrd"
    path.parent.mkdir(parents=True, exist_ok=True)
    with rr.RecordingStream(APPLICATION_ID, recording_id=name) as stream:
        stream.save(str(path), _robot_blueprint(robot))
        stream.send_recording_name(name)
        stream.send_property(robot, rr.AnyValues(
            robot=robot,
            model=model_hash(urdf_path.parent.parent / "mjcf" / f"{urdf_path.stem}.xml"),
            fps=fps,
            joint_names=list(joint_names),
            body_names=list(body_names),
            source_body_names=list(source_body_names),
            active_joint_names=list(active_joints),
        ))
        stream.send_property("metrics", rr.AnyValues(**metrics))
        if geometry:
            tree.log_urdf_to_recording(recording=stream)
        _send_joints(stream, robot, fps, joint_names, joint_pos)
        _send_bodies(stream, f"{robot}/goal", fps, body_names, body_pos, body_quat)

        # A Transform3D row holds one parent-child relation, so each joint gets its own send.
        for joint in tree.joints():
            if joint.name not in joint_names:
                continue
            angles = joint_pos[:, joint_names.index(joint.name)].astype(np.float64)
            stream.send_columns(
                f"/{robot}/tf",
                indexes=indexes,
                columns=joint.compute_transform_columns(angles, clamp=False),
            )

        # The root goal is the solved base pose, so it places the robot.
        root_link = tree.root_link().name
        placement = body_names.index(root_link)
        stream.send_columns(
            f"/{robot}/tf",
            indexes=indexes,
            columns=_pose_columns(
                body_pos[:, placement], body_quat[:, placement], f"{robot}/{root_link}"
            ),
        )
    return path


def read_robot_layer(path: Path, robot: str) -> dict:
    columns: dict[str, list[pa.RecordBatch]] = {}
    properties = None
    for chunk in RrdReader(path).stream():
        entity = chunk.entity_path
        if entity == f"/__properties/{robot}":
            properties = chunk.to_record_batch().to_pydict()
        elif entity == f"/{robot}/joint/positions" or entity.startswith(f"/{robot}/goal/poses/"):
            columns.setdefault(entity, []).append(chunk.to_record_batch())
    if properties is None:
        raise SystemExit(f"{path} has no /__properties/{robot}, so it is not a robot layer.")

    def values(entity: str, component: str, width: int) -> np.ndarray:
        table = pa.Table.from_batches(columns[entity]).sort_by("frame")
        flat = table.column(component).combine_chunks().flatten()
        if pa.types.is_fixed_size_list(flat.type):
            flat = flat.flatten()
        return flat.to_numpy().astype(np.float32).reshape(-1, width)

    joint_names = properties["joint_names"][0]
    bodies = properties["body_names"][0]
    poses = [f"/{robot}/goal/poses/{body}" for body in bodies]
    goal_quat = np.stack([values(entity, "Transform3D:quaternion", 4) for entity in poses], axis=1)
    return {
        "fps": properties["fps"][0][0],
        "model": properties["model"][0][0] if "model" in properties else None,
        "joint_names": joint_names,
        "active": properties["active_joint_names"][0] if "active_joint_names" in properties else None,
        "bodies": bodies,
        "sources": properties["source_body_names"][0],
        "joint_pos": values(f"/{robot}/joint/positions", "Scalars:scalars", len(joint_names)),
        "goal_pos": np.stack([values(entity, "Transform3D:translation", 3) for entity in poses], axis=1),
        "goal_quat": goal_quat[..., [3, 0, 1, 2]],  # Rerun stores xyzw.
    }


def write_asset(root: Path, urdf_path: Path) -> Path:
    # An asset holds static data only. The viewer attaches it to every motion, whatever the
    # recording id of the motion.
    robot = _robot_name(urdf_path)
    tree = _urdf_tree(urdf_path, robot)
    path = root / "assets" / f"{robot}.rrd"
    path.parent.mkdir(parents=True, exist_ok=True)
    with rr.RecordingStream(APPLICATION_ID, recording_id=f"{robot}_geometry") as stream:
        stream.save(str(path))
        tree.log_urdf_to_recording(recording=stream)
    return path


def write_blueprint(root: Path, urdf_path: Path) -> Path:
    robot = _robot_name(urdf_path)
    path = root / "blueprints" / f"{robot}.rbl"
    path.parent.mkdir(parents=True, exist_ok=True)
    _robot_blueprint(robot).save(APPLICATION_ID, path)
    return path


def _robot_name(urdf_path: Path) -> str:
    return rr.urdf.UrdfTree.from_file_path(urdf_path).name


def _urdf_tree(urdf_path: Path, robot: str) -> rr.urdf.UrdfTree:
    return rr.urdf.UrdfTree.from_file_path(
        urdf_path,
        frame_prefix=f"{robot}/",
        static_transform_entity_path=f"{robot}/tf_static",
    )


def _send_joints(
    stream: rr.RecordingStream,
    layer: str,
    fps: int,
    joint_names: tuple[str, ...],
    joint_pos: np.ndarray,
) -> None:
    frames = joint_pos.shape[0]
    indexes = _indexes(frames, fps)
    joint_vel = np.zeros_like(joint_pos)
    joint_vel[1:] = np.diff(joint_pos, axis=0) * fps
    rows = [len(joint_names)] * frames
    for entity, values in (("positions", joint_pos), ("velocities", joint_vel)):
        stream.send_columns(
            f"/{layer}/joint/{entity}",
            indexes=indexes,
            columns=rr.Scalars.columns(scalars=values.reshape(-1)).partition(rows),
        )


def _indexes(frames: int, fps: int) -> list[rr.TimeColumn]:
    steps = np.arange(frames)
    return [
        rr.TimeColumn(TIMELINE_FRAME, sequence=steps),
        rr.TimeColumn(TIMELINE_TIME, duration=steps / float(fps)),
    ]


def _pose_columns(pos: np.ndarray, quat: np.ndarray, child_frame: str) -> rr.ComponentColumnList:
    frames = len(pos)
    return rr.Transform3D.columns(
        translation=pos,
        # Rerun stores xyzw.
        quaternion=np.ascontiguousarray(quat[..., [1, 2, 3, 0]], dtype=np.float32),
        child_frame=[child_frame] * frames,
        parent_frame=[WORLD_FRAME] * frames,
    )


def _axis_triad() -> rr.Arrows3D:
    return rr.Arrows3D(
        vectors=np.eye(3) * AXIS_LENGTH,
        colors=[[255, 70, 70], [70, 220, 70], [90, 140, 255]],
    )


def _velocities(
    pos: np.ndarray, quat: np.ndarray, fps: int
) -> tuple[np.ndarray, np.ndarray]:
    linear = np.zeros_like(pos)
    linear[1:] = np.diff(pos, axis=0) * fps

    step = quat_mul(quat[1:], quat[:-1] * (1.0, -1.0, -1.0, -1.0))
    # Take the short way. A sign flip between frames otherwise reads as an almost full turn.
    step = np.where(step[..., :1] < 0.0, -step, step)
    axis = step[..., 1:]
    sin_half = np.linalg.norm(axis, axis=-1)
    angle = 2.0 * np.arctan2(sin_half, step[..., 0])
    # angle / sin_half goes to 2 as the step goes to zero.
    scale = np.divide(
        angle, sin_half, out=np.full_like(angle, 2.0), where=sin_half > 1e-12
    )
    angular = np.zeros_like(pos)
    angular[1:] = axis * (scale * fps)[..., None]
    return linear, angular


def _send_bodies(
    stream: rr.RecordingStream,
    group: str,
    fps: int,
    body_names: tuple[str, ...],
    body_pos: np.ndarray,
    body_quat: np.ndarray,
) -> None:
    frames = body_pos.shape[0]
    indexes = _indexes(frames, fps)
    for i, body in enumerate(body_names):
        # A frame has one parent, so the group prefix keeps a goal apart from its link.
        frame = f"{group}/{body}"
        stream.send_columns(
            f"/{group}/poses/{body}",
            indexes=indexes,
            columns=_pose_columns(body_pos[:, i], body_quat[:, i], frame),
        )
        stream.log(
            f"/{group}/frames/{body}",
            _axis_triad(),
            rr.CoordinateFrame(frame=frame),
            static=True,
        )

    linear, angular = _velocities(body_pos, body_quat, fps)
    rows = [len(body_names)] * frames
    for entity, vectors in (("linear", linear), ("angular", angular)):
        # Below a posed entity, the arrows would inherit its pose. Every 3D entity must name
        # a frame, or the viewer shows an error.
        stream.log(
            f"/{group}/{entity}_velocities",
            rr.CoordinateFrame(frame=WORLD_FRAME),
            static=True,
        )
        stream.send_columns(
            f"/{group}/{entity}_velocities",
            indexes=indexes,
            columns=rr.Arrows3D.columns(
                origins=body_pos.reshape(-1, 3), vectors=vectors.reshape(-1, 3)
            ).partition(rows),
        )


def _hidden_velocities(group: str) -> dict[str, rrb.EntityBehavior]:
    # The arrows are meters long and cover the robot. Hide them, not exclude them, so they
    # stay one click away.
    return {
        f"/{group}/{quantity}_velocities": rrb.EntityBehavior(visible=False)
        for quantity in ("linear", "angular")
    }


def _base_blueprint() -> rrb.Blueprint:
    return rrb.Blueprint(
        rrb.Spatial3DView(
            origin="/", name="source", overrides=_hidden_velocities(f"{BASE_LAYER}/body")
        ),
        rrb.TimePanel(state="expanded"),
    )


def _robot_blueprint(robot: str) -> rrb.Blueprint:
    hidden = (
        _hidden_velocities(f"{BASE_LAYER}/body") | _hidden_velocities(f"{robot}/goal")
    )
    return rrb.Blueprint(
        rrb.Horizontal(
            rrb.Spatial3DView(origin="/", name=robot, overrides=hidden),
            rrb.TimeSeriesView(origin=f"/{robot}/joint/positions", name="joint angles"),
            column_shares=[3, 1],
        ),
        rrb.TimePanel(state="expanded"),
    )
