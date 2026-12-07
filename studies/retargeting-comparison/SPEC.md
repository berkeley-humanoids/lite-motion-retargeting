# Retargeting comparison: shared spec

Work root: `$RETARGET_CMP`. The folder is private (mode 700). Keep it that way.

## Goal

Retarget the same human test segments onto Berkeley Humanoid Lite Pro with several methods. Each method writes its robot motion in one common format. A separate scoring step (not yours) measures every method on the robot side: foot slide, floor penetration, hand-object gap, object penetration, self-collision, joint speed, limb-direction fidelity and cost.

## Test sets

`sets.json` lists the source files per source. `inputs/<source>/<segment>.npz` holds one input per segment. `inputs/failed.txt` lists export failures. The export is done when `inputs/failed.txt` exists.

| Source key | Segments | Rate | Objects | Notes |
|---|---|---|---|---|
| `omomo` | 602 (release test split) | 30 Hz | 1 object (mop and vacuum: 2 parts) | SMPL-X 1.1, gendered, 16 betas |
| `lafan1bvh` | 77 | 30 Hz | none | |
| `robomocap` | 100 (60 carries, 40 other) | 120 Hz | several per session | `held_by` labels |
| `seed` | 1,000 (456 floor work, 544 standing) | 120 Hz | none | |

## Input file

`inputs/<source>/<segment>.npz`, all arrays at the source rate, world frame z up, metres, floor at z = 0:

- `fps`, `segment`, `source`, `source_path` (the source file).
- `bodies` (19,): `pelvis, left_hip, left_knee, left_foot, left_toe, right_hip, right_knee, right_foot, right_toe, waist, chest, neck, head, left_shoulder, left_elbow, left_hand, right_shoulder, right_elbow, right_hand`. A body is the frame at a joint and turns with the segment below it (`left_knee` sits at the knee and turns with the shin).
- `pos` (T, 19, 3) world positions.
- `quat` (T, 19, 4) wxyz, rest-normalized: the world rotation of the body times the inverse of its world rotation in the T-pose. Identity means "as in the T-pose": standing, facing +x, left along +y, arms out sideways.
- `rest` (19, 3): each body in that T-pose, on the floor.
- `filled` (T,): frames that the loader filled because the source had no pose there.
- `room_scale`: the pelvis-height ratio of Lite Pro to this human (our IK's scale).
- With objects: `obj_names`, `obj_types` (key into `meshes.json`), `obj_pos` (N, T, 3), `obj_quat` (N, T, 4) wxyz, `obj_valid` (N, T), `obj_state` (N, T: 0 tracked, 1 resting, 2 pinned to the hands, 3 lost), `obj_held_by` (N, T: 0 none, 1 left, 2 right, 3 both; all 0 for OMOMO, which has no hold labels), `obj_box_center`, `obj_box_size`, and for OMOMO `obj_scale` (N, T): the mesh scale per frame. A mesh vertex `v` is at `obj_scale * R(obj_quat) v + obj_pos`. Objects with no mesh (RoboMoCap tables) have `obj_types` not in `meshes.json`.

`meshes.json` maps `{source: {object type: mesh path}}`.

OMOMO's `source_path` is a plain `.npz` (no pickle) with the SMPL-X parameters: `betas` (1, 16), `gender`, `trans` (T, 3), `root_orient` (T, 3), `pose_body` (T, 63), and the object `obj_scale`, `obj_trans`, `obj_rot`.

## Robot

Lite Pro MJCF: `lite_description/robots/lite_pro/mjcf/lite_pro.xml` in the installed `lite-description` package. URDF: `.../lite_pro/urdf/lite_pro.urdf`. Copy the robot files into your own folder if a method writes next to them. Do not edit the originals.

- 74 hinge joints. Legs 7 each (hip pitch/roll/yaw, knee, ankle yaw/pitch/roll), waist 3, arms 7 each (shoulder pitch/roll/yaw, elbow, wrist yaw/roll/pitch), neck 3, 40 finger joints.
- The zero pose is a T-pose facing +x (same as the human rest convention).
- Keep the 40 finger joints at 0. No method drives fingers.
- 35 collision geoms (33 capsules, 2 spheres). The pelvis is the floating base body (`pelvis`).

## Output file

`outputs/<method>/<source>/<segment>.npz`:

- `fps`: the rate of the arrays. Any rate is fine. Frame 0 must be time 0 of the source segment. If you drop frames at the start, set `time_offset_s`.
- `base_pos` (T, 3) and `base_quat` (T, 4) wxyz: the pose of the Lite Pro `pelvis` body in the world.
- `joint_names` (J,): Lite Pro MJCF joint names (all 74, fingers included at 0).
- `joint_pos` (T, J): radians.
- `obj_pos` (N, T, 3), `obj_quat` (N, T, 4), `obj_scale` (N, T): the objects as your method places them in the robot's world, same order as the input. `obj_scale` multiplies the source mesh (for OMOMO include the source mesh scale). A method that ignores objects places them by the transform it applies to the human: scale about the origin by the same factor it scales the human root path, plus any shift it applies to the whole motion (for example a vertical ground offset). Write that transform in `world_scale` and `world_offset` (3,).
- `seconds`: wall time to solve this segment, without imports and model loading. `device`: `cpu` or the GPU name.
- Optional `notes`.

Write `outputs/<method>/README.md`: method, code commit, every setting you chose and why, the scale rule, the ground rule, the object rule, failures, total time.

## Rules

- Data: OMOMO and BONES-SEED (`seed`) are private. Keep every file under `$RETARGET_CMP`. Do not copy data off the work machine, do not upload, do not push.
- Code licenses: GMR is MIT, holosoma is Apache-2.0, HOI-Retarget is BSD-3-Clause, UMR is MIT. Do not use GMR's LAFAN1 BVH helper (CC BY-NC-ND). Do not download the HOI-Retarget dataset.
- Do not change the shared Lite-Motion-Retargeting (LMR) checkout or its venv. Make your own venv under `envs/<method>` with `uv`. You may install the LMR package from that checkout into your venv (`uv pip install -e <LMR checkout>`) if you need its readers.
- CPU: the work machine has 128 cores and other users. Use at most the worker count your brief gives. GPU: only the GPUs your brief gives.
- Do not stop processes you did not start. Do not use `pkill -f` or `pgrep -f` with a pattern that also appears in your own command line.
- Before the full run, run 3 segments per source and check: no NaN, joints inside the MJCF limits, the lowest sole point near the floor while the human stands, the pelvis height time-aligned with the human (lag 0), and `seconds` recorded. Report these checks.
