# Retargeting

This repo retargets motion to Lite Pro with four methods. Each method is a subpackage of `src/lite_motion_retargeting/retargeting/`:

| Method | Package | Command | What it does |
|---|---|---|---|
| IK | `ik/` | `uv run retarget` | The default. Per-frame inverse kinematics on every clip of a source. It writes the store, `dataset/`. |
| ReActor | `reactor/` | `uv run reactor` | Tracks the goals of an IK store with a policy in physics, and writes a new store. See [ReActor](reactor.md). |
| Interaction mesh | `mesh/` | None yet: call `retargeting.mesh.solver.solve` | Per-frame optimization that keeps the interaction mesh of the human with the floor or with objects, with rotation goals. A C++ core solves it. See [How the interaction mesh retargets a clip](#how-the-interaction-mesh-retargets-a-clip). |
| UMR | `umr/` | Its own scripts | An outside kinematic retargeter that matches surface points of an SMPL-X body to the robot. It runs in an environment of its own. See [UMR](umr.md). |

`retargeting/metrics.py` measures a motion of any method. `uv run compare` measures the methods on the same frames. See [Compare the methods](comparison.md).

## How the IK retargets a clip

A source runs at 30 to 250 Hz. `uv run retarget` writes every motion at 50 Hz, the control rate of the training environment. It resamples the source first, so the IK solves every frame that reaches the file. As a result, the body poses stay the exact kinematics of the joints beside them. The loader of the source decides which of two paths a clip takes: the human path or the G1 path.

### A human clip

1. **One skeleton.** `sources/human.py` defines one human skeleton, and a reader of each format, such as `sources/bvh.py`, reads a clip into the world poses of that skeleton. The skeleton follows the keypoints of the Lite conventions: pelvis, hips, knees, feet, toes, waist, chest, neck, head, shoulders, elbows and hands. Each rotation is rest-normalized: it is identity when the body stands in a T-pose that faces +x. Thus, a new format needs only a reader.
2. **Goals.** `retargeting.ik.human.goals` builds a goal skeleton with the proportions of Lite and the joint rotations of the human. Its pelvis follows the human pelvis, scaled by the mean of two ratios of Lite to the human in the T-pose: the shoulder height and the arm span. One scale for the whole body keeps the human and the objects that it moves in proportion. Every other joint hangs from the joint above it by the Lite segment between them, and that segment turns as the human segment turns. Each Lite link in `retargeting.ik.human.LITE_PAIRS` gets a goal pose: the pelvis, thighs, shins, feet, chest, head, upper arms, forearms and hands.
3. **Foot planting.** A skeleton with other proportions does not step where the human steps. `kinematics.planted` finds the frames where a human foot stands on the floor, from the speed and height of its ankle and toe. Then `retargeting.ik.human.plant` shifts the goal skeleton, frame by frame, so that a planted foot keeps its sole point in place and on the floor. It also lifts a foot whose sole would dip through the floor.
4. **IK.** Per-frame [`mink`](https://github.com/kevinzakka/mink) IK with a free base moves Lite onto the goals, in position and orientation. Each frame starts from the solution of the frame before. The thigh, shin, upper arm and forearm goals pin the twist of each limb. Without these goals, the IK drifted along a joint limit onto another branch of the hip, then snapped back in one frame. No joint turns faster than the smaller of its velocity limit in the Lite Pro URDF and 20 rad/s (`robots.MAX_JOINT_SPEED`): 9.55 rad/s at the hips and knees, 4.19 rad/s at the neck, and 20 rad/s at the arms and wrists. The URDF arm limits of 33 to 50 rad/s allow an arm that passes the T-pose, where the shoulder pitch and yaw of Lite share an axis, to swap the two joints within a few frames. On the 77 LAFAN1 takes with the URDF limits alone, the fastest joint of a take reaches 31 rad/s on average, against 19 rad/s with a flat limit of 20 rad/s.

The goals are the interface that all methods share. [ReActor](reactor.md) tracks them in simulation in place of the IK.

### A G1 clip

1. **Direct remap.** `lite_q = sign * g1_q + offset`, from the table in `retargeting.ik.g1.G1_TO_LITE`.
2. **IK refinement.** Per-frame IK moves the result toward the pelvis-local poses of both feet and both hands of the G1, in position and orientation. A per-DoF posture cost holds the solution near the result of step 1. Thus, this step adjusts the pose but does not rearrange it.

### Both paths

**Grounding.** A constant shift of the pelvis height per clip puts the lowest point of the Lite soles on the floor in the median frame. Each source puts the G1 at its own height, and AMASS puts the pelvis at the floor. Thus, `retargeting/` measures the shift on the Lite result. The median ignores the few frames where a heel or a toe dips through the floor.

**Driven joints.** A source drives only the Lite joints that it has data for, and every other joint holds its default, 0. A G1 source drives the 29 joints of `retargeting.ik.g1.G1_TO_LITE`, and has no neck, ankle yaw or fingers. A human source drives every joint between the pelvis and a link with a goal: 34 joints for LAFAN1, which has no fingers. The robot layer keeps the driven joints as `active_joint_names`. Thus, a motion with fewer driven joints can still train the robot that it covers, such as a G1 motion for the legs of the Lite Biped. The [motion browser](browser.md) shows the driven joints of each motion.

The IK solves against the Lite Pro MJCF of `lite-description`, and the robot layer draws the URDF of the same package. Thus, a new version of `lite-description` gives new motions.

## How the interaction mesh retargets a clip

`retargeting.mesh.solver.solve` is the interaction-mesh retargeter of [OmniRetarget](https://omniretarget.github.io), as holosoma implements it in `InteractionMeshRetargeter` (Apache-2.0), with rotation goals and a swing-foot height term. It takes the human poses of `sources/human.py`, the planted mask of each foot, the scale, the frame rate, and the objects of the clip.

1. **Scale and floor.** `solve` scales the human about the origin. Then it lifts the clip so that the lowest toe of the clip is on the floor. It returns this lift: the robot world is `scale * source + lift` along z. The objects get the same transform.
2. **Interaction mesh.** Each frame tetrahedralizes the 19 human keypoints together with fixed points: a 15 x 15 grid on the floor over 2 m x 2 m, or 100 surface points per object. The Laplacian coordinate of each vertex is its offset from the mean of its neighbors. The robot keypoints aim at the Laplacian coordinates of the human mesh.
3. **Per-frame optimization.** Each frame takes up to 10 steps, and the first frame 50. Each step solves a quadratic program (QP) with a trust region of 0.2. The cost holds the Laplacian error (weight 10), the change from the frame before (0.2), the rotation of the hands, head and chest, and of a foot while it swings (1), and the height of a swinging foot (100). The constraints are the joint limits, no penetration of the floor or of the objects, 2 cm between the links of `retargeting.mesh.robot.self_collision_pairs`, no slide of a planted foot, and the speed limit of each joint. If the QP is infeasible, the step drops the self-collision rows, then also the collision rows, as holosoma does.
4. **C++ core.** `mesh/meshfast.cpp` solves the QPs with the Goldfarb-Idnani dual active-set method, and the trust region exactly. `mesh/delaunay.h` tetrahedralizes with exact predicates. The floor grid has fixed edges, so its tetrahedra do not change from frame to frame. The core takes about 0.8 ms per frame on one core of an AMD Threadripper PRO 5995WX, with 48 segments in parallel at 50 Hz.

The first call compiles the core with `g++` against the MuJoCo library of the environment, into `.cache/meshfast/`. This needs Linux, `g++`, and an x86-64 CPU with AVX.

On the 177 LAFAN1 and RoboMoCap segments of the comparison, `solve` without the speed limits below gives bit-identical output to the reference implementation of the core. A test build of that implementation checked the optimality conditions of every QP and the Delaunay property of every tetrahedralization of these segments.

After the first frame, no joint turns faster than the smaller of the velocity limit of the Lite Pro URDF and 20 rad/s. The MJCF has no velocity field, so `robots.lite_joint_speed_limits` reads the URDF. The measurements below use the URDF limits alone. On the 177 segments at 30 Hz, the limit binds in 2.7% of the frames, mostly at the knees and the neck. It changes the foot slide, the penetration, the limb angles, the rotation errors and the hand contact by 2% or less. The arm limits are 33 to 43 rad/s, so the limit does not stop a jump of the arm to another branch near the T-pose, where the shoulder pitch and the shoulder yaw of Lite share an axis. At 30 Hz, 99 of the 177 segments have at least one frame with an arm, wrist or ankle-roll joint faster than 20 rad/s. The branch also depends on the frame rate.

## Metrics

`retargeting.metrics.motion_metrics` measures every motion. The robot layer keeps the numbers as its `metrics` property, and a run prints their mean:

| Metric | What it measures |
|---|---|
| `foot_error_cm`, `hand_error_cm` | Mean distance from a goal to its link |
| `foot_angle_deg`, `hand_angle_deg` | Mean angle between a goal and its link |
| `foot_slide_cm_s` | Mean horizontal speed of the touching sole point, while the source stands on that foot |
| `foot_slide_median_cm_s` | Median of the same speed |
| `near_floor_slide_cm_s`, `near_floor_slide_median_cm_s` | Mean and median of the same speed, while the sole is within 1 cm of the floor, whatever the source does |
| `planted_gap_cm` | Mean distance from the lowest sole point to the floor, while the source stands on that foot |
| `penetration_cm` | 95th percentile, over frames, of the deepest sole point below the floor |
| `joint_speed_max` | Fastest joint between two frames, rad/s |

The lowest sole point is exact: `kinematics.sole` takes the collision capsules of each foot as segments with a radius, and boxes as their corners. A metric over an empty set, such as the slide of a motion that never touches the floor, is NaN.

The IK plants the feet where the source stands, and `foot_slide_cm_s` measures the slide on the same frames. Thus `foot_slide_cm_s` measures what the IK aims for. A method that does not plant the feet, such as ReActor, can still keep the feet still where the source stands, so the metric applies to it too. `near_floor_slide_cm_s` uses the height of the robot sole instead, so it does not depend on the mask of the source. But height alone decides it, so it also counts a swing foot that passes close to the floor.

The human path and the G1 path aim at different goals, so you cannot compare their goal errors. You can compare the floor metrics and the joint speed. This table gives their means over the 40 LAFAN1 takes that both sources hold, with the current Lite Pro model:

| Path | Foot slide | Planted gap | Penetration | Fastest joint |
|---|---|---|---|---|
| `lafan1bvh`, human | 2.6 cm/s | 0.40 cm | 1.05 cm | 19 rad/s |
| `lafan1`, G1 | 9.2 cm/s | 1.52 cm | 4.07 cm | 21 rad/s |

The human path has less foot slide, a smaller planted gap, and less penetration on 39 or more of the 40 takes.

## Code layout

The package, `src/lite_motion_retargeting/`, follows the layout of [mjlab](https://github.com/mujocolab/mjlab). `scripts/` holds a module per command, and `pyproject.toml` lists the commands. The other modules are the library that the commands share:

| Module | What it does |
|---|---|
| `sources/` | The sources, the rule that names a motion, and a reader per format: `g1.py` for the G1 sources, `bvh.py` for LAFAN1 and BONES-SEED, and `smplx.py` for AMASS SMPL-X. `human.py` defines the human skeleton that every human reader maps onto. |
| `retargeting/` | The four methods, and `metrics.py`. `ik/g1.py` is the G1 path, and `ik/human.py` the human path. `mesh/` is the interaction mesh: the robot model in `robot.py`, the solve in `solver.py`, and the C++ core. `reactor/` is the mjlab environment of ReActor: its terms in `mdp.py`, its configs in `env_cfg.py`, and the motions that it reads in `library.py`. `umr/` holds the config of UMR for Lite Pro, the scripts that prepare its input, and the reader of its motions. |
| `robots.py` | Loads the Lite and G1 models, and names their joints and bodies. |
| `kinematics.py` | Resampling, forward kinematics, the soles, and foot contacts. |
| `store.py` | Writes the layers of a motion, and reads a robot layer back. See [The file format](store.md). |
| `browser.py` | Writes the motions and the robot meshes for the [motion browser](browser.md). |
| `hub.py` | Lists the Hub datasets, and names the Space. See [Publish to the Hub](publish.md). |
