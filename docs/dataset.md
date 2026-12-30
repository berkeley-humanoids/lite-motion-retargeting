# Dataset format

The terms are those of Rerun datasets. A **dataset** holds the takes of one source. A **segment** is one take; its ID is
the recording ID and the file stem. A **layer** is one stage of the pipeline; each segment has one **recording** (an
`.rrd` file) per layer. **Properties** are static facts of a recording, in groups. A **span table** lists time spans
of the segments.

```
<dataset>/
  base/<segment>.rrd        human/<segment>.rrd        lite_pro/<segment>.rrd
  s0/<segment>.rrd          viz/<segment>.rrd
  spans/human.parquet       spans/lite_pro.parquet
  assets/lite_pro.rrd       assets/objects.rrd         assets/objects/<type>.obj
  blueprint.rbl             failed.txt
```

## Conventions

- World: z up, metres, right-handed, the floor at z = 0.
- Recordings store quaternions as xyzw (Rerun). Python arrays in this repo are wxyz.
- Timelines: `time` (duration, seconds) in every layer, on the clock of that layer: human time in base and human,
  robot time in lite_pro, s0, viz, camera and audio. `step` (sequence, 50 Hz index, `time = step / 50`) in s0.
- Each segment stores `time_scale` in its retargeting properties. Robot time equals `time_scale * human time`.
  MMD keeps `time_scale = 1` to stay in sync with music. Other sources use `sqrt(s)` for robot-to-human scale s.
- The robot frames sit on the 50 Hz steps of robot time, in lite_pro and s0 alike: frame `step` is at robot time `step / 50`
  and at human time `step / (50 time_scale)`. The bridge samples the human at those times, from the source rate, and
  omniroto solves the frames at 50 Hz. The samples follow the skeleton: a rotation spline of each local rotation, a
  cubic spline of each root position, and the offset of each joint in the frame of its parent linearly, then forward
  kinematics. An object takes a cubic spline of its position and a rotation spline. So bone lengths hold, and a 30 Hz
  source (LAFAN1, OMOMO) has no velocity kink at its frames. On 30 Hz copies of 90 and 120 Hz pilots, this halves the
  body position error of slerp and linear positions (99th percentile 0.4 to 1.3 mm against 1.2 to 2.7 mm).
- Robot body frames are the link frames of lite_description: in the A pose, each one is parallel to the world axes.
  The `/s0/key_bodies` rotations are those link frames, with no offset.

## Layers

| Layer | Timelines | Entities |
| --- | --- | --- |
| base | time (human) | `/base/info` (static facts of the source), `/base/channels` (one float32 component per channel, as published), `/base/text` (task text over time) |
| human | time (human) | `/human/info` (body names, parents), `/human/rest` (T-pose), `/human/poses` (world pose of each body), `/human/filled`, `/human/objects/{info,poses,valid,held_by,state,markers}` |
| lite_pro | time (robot) | `/lite_pro/info` (joint names), `/lite_pro/spans` (start, frames, floor, object names and solver facts of each span), `/lite_pro/root`, `/lite_pro/joint_positions` (50 Hz) |
| s0 | time (robot), step | `/s0/info`, `/s0/root`, `/s0/root_velocity`, `/s0/joint_positions`, `/s0/joint_velocities`, `/s0/key_bodies`, `/s0/velocity_labels`, `/s0/masks` (50 Hz) |
| viz | time (robot) | `/viz/base`, `/viz/joints/<joint>` (robot), `/viz/human/skeleton`, `/viz/human/body19` (hidden by default), `/viz/objects/{shapes/<object>,boxes,markers}`, `/viz/contacts`, `/viz/text` |
| camera | time (robot) | `/camera` (pose), `/camera/lens` (pinhole), only for takes with a camera file (50 Hz) |
| audio | time (robot) | `/audio` (the sound file, logged at the time at which it starts), only for takes with music |

The layer that omniroto fills is named after its robot: `lite_pro` holds the motion of the Berkeley Humanoid Lite Pro.

The human layer keeps the T-pose of each body: facing +x, the left arm along +y, palms down. A rest-normalized
rotation (world rotation times the inverse rest rotation) is the identity in the T-pose for every source.

The human layer fills the jumps of the source. Where a body turns faster than 30 rad/s from one frame to the next, a
slerp of its world rotation replaces the jump, at 24 rad/s or less and over 0.5 s or less. One slerp bridges a flip
pair: a jump that the next jump of the same body undoes within 0.5 s. The bodies below a filled body move with it.
Every body is filled, fingers too, and `/human/filled` marks the filled frames.

## Properties

- `motion` (every layer): source, skeleton, source rate, frames, duration, split, filled time, jumps per minute of
  the source (before the fill),
  objects, `mirror`, `keyword_ok`, and source facts such as the SEED category, the RoboMoCap primitive, or the HiPHI
  frame, lexical unit and anonymous performer ID.
- `retargeting` (robot layers): robot, mode (`roto` or `omniroto`), scale, time scale, span count, robot duration,
  omniroto version and commit. s0 adds the SuperMimic measurements and `drop_reason`: the first check that fails (`keyword`,
  `elevated_support`, `ground_penetration`, `floating_feet`), or empty.

## Spans

`spans/human.parquet` has one row per span, in human time: `rerun_segment_id`, `rerun_span_id`, `time:start` and `time:end`
(inclusive), `kind` (`kept`, `dropped`, `trial` or `reset`), `reason`, `text`. The dropped reasons:

| Reason | When |
| --- | --- |
| `filled` | More than 0.5 s in a row is filled (no pose, or a pose that jumped). |
| `seated` | A chair carries the person (ParaHome). The human layer keeps this time. |
| `jump` | A body turns faster than 30 rad/s between two frames, at a jump that the fill could not remove. |

A `trial` is an annotated trial, and a `reset` is the time outside the trials (RoboMoCap, ParaHome). The RoboMoCap
actor walks back or puts the objects back there, so the task text does not describe the motion. A kept span runs
through both. To use only the trials, take the parts of the robot spans inside the `trial` rows.

A lost object does not drop a span. `/human/objects/state` tells how each object pose was found: 0 tracked, 1 resting,
2 in the hands, 3 lost. The pose of a lost object is a blend between two tracked poses. If an object is lost for more
than 0.5 s, the robot solve ignores it there.

The robot layers hold only the kept spans of 2 s or more, one omniroto solve per span. OmniRoto mode stops a solve
after 100 iterations (omniroto's default is 30), roto mode after 30. `spans/lite_pro.parquet` has
one row per solved span: its bounds in robot time, its bounds in human time (`human_time_start_s`, `human_time_end_s`),
its scale, floor, mode, solver facts and omniroto QA record (JSON).

## Splits

A source split is kept (RoboMoCap, OMOMO). Otherwise a fixed hash of the group key gives 90% train, 5% val and 5% test.
Takes of one group (a SEED take, its mirror and its cuts) get one split. The HiPHI and ParaHome group is the performer,
so a test performer has no motion in training.
