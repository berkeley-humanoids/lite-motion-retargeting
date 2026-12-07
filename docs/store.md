# The file format

`store.py` writes the store, `dataset/`, as one directory per layer, and one [Rerun](https://rerun.io) file per motion in each layer:

| Path | What it holds |
|---|---|
| `base/<motion>.rrd` | The source clip as published, at its own rate. |
| `lite_pro/<motion>.rrd` | The retargeted motion at 50 Hz: the joints, the goal of each link, the metrics, and the joints that the source drives. |
| `assets/lite_pro.rrd` | The robot geometry, once for every motion. |
| `blueprints/lite_pro.rbl` | The viewer layout. |

`cards/lafan1.md` documents the store. [Entity paths](#entity-paths) lists every entity path and property.

Training and deployment read the robot layer. The robot layer is self-contained: its joints reset the robot, and its body poses are the goal. The goal uses the frame convention of the Lite links, so a reward compares the goal with the robot directly. To draw the robot, the viewer also needs the geometry, from the asset or from the motion file. The robot layer stores no reached pose, because the reached pose is the forward kinematics of the joints beside it.

## Open a motion

`rerun --asset` attaches the 9 MB robot geometry of the asset to the motion that you open. Put the blueprint last, because blueprints do not merge, and the viewer uses the last one that it loads:

```bash
uv run rerun dataset/*/amass_CMU_07_07_01_poses_120_jpos.rrd \
    --asset dataset/assets/lite_pro.rrd dataset/blueprints/lite_pro.rbl
```

Only the native viewer loads assets. The card of a Hub dataset with `geometry=True` opens a motion in the web viewer, so each of its motions carries its own copy of the geometry. See [Publish to the Hub](publish.md).

## Entity paths

The base layer and the robot layer store bodies and joints the same way:

| Entity path | Type | What it holds |
|---|---|---|
| `/base/body/poses/<body>` | Transform3D | The pose of one source body, a row per frame |
| `/base/body/frames/<body>` | Axis triad, static | A triad bound to the frame of that body |
| `/base/body/linear_velocities` | Arrows3D | A row per frame, an arrow per body |
| `/base/body/angular_velocities` | Arrows3D | The same, for the angular velocity |
| `/<robot>/goal/...` | The same four | The goal of each link, where the link is meant to be |
| `/<layer>/joint/positions` | Scalars | A row per frame, a scalar per joint |
| `/<layer>/joint/velocities` | Scalars | The same, for the joint velocities |
| `/<robot>/tf` | Transform3D | A transform per joint, and the root placement |
| `/<robot>/tf_static` | Transform3D, static | The fixed transforms of the URDF |
| `/<robot>/visual_geometries/...` | Meshes | The geometry of the URDF, named by `rr.urdf` |

A pose names a transform frame and does not use the entity hierarchy. The layer prefixes the frame name, so a source body and a robot link of the same name stay apart, and so do `<robot>/goal/<link>` and the `<robot>/<link>` of the joint chain. The goal of the root link is the solved base pose, so it places the robot. Every entity in 3D names a frame. The viewer draws an error in place of an entity that names none.

Every layer of one motion shares an `application_id` and a `recording_id`, so the viewer opens the layers of a motion as one recording. Rerun stores each rotation as xyzw. The arrays that `store.py` takes are wxyz.

Each layer also holds properties:

| Property | Layer | What it holds |
|---|---|---|
| `motion` | Base | `fps`, `joint_names`, `body_names` |
| `<robot>` | Robot | `robot`, `model` (the `robots.model_hash` of the MJCF), `fps`, `joint_names`, `body_names`, `source_body_names` (the source body of each goal), `active_joint_names` (the joints that the source drives) |
| `metrics` | Robot | The numbers of `retargeting.metrics.motion_metrics` |

`rerun --asset` needs Rerun 0.38.1 or later.

## Readers

`store.py` is the only module that writes Rerun data, and it uses only `rerun-sdk`. The layout on disk matches the motion store of [MikuMotionTools](https://github.com/T-K-233/MikuMotionTools), so its `MotionStore` reads these files.

The training repo, [Lite-Motion-Tracking](https://github.com/Berkeley-Humanoids/Lite-Motion-Tracking), reads the robot layer with `src/lite_motion_tracking/motion/rrd_motion.py`.
