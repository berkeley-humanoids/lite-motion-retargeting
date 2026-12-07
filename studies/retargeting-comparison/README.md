# Retargeting comparison for Lite Pro

This folder archives a study that compared six methods that retarget human motion onto Lite Pro. Each method retargeted the same test segments of four motion sources. One scorer then measured every result on the robot side. The results page is [Lite Pro Retargeting](https://claude.ai/artifact/2qd9YrjpNBHGbvFzLUnFFs).

**This branch is an archive.** The branch `study/retargeting-comparison` is never merged into `main`. It keeps the scripts, the configs and the aggregate results of the study, which ran in December 2026. The archived files differ from the files of the run only in file paths, host names and segment names. Four scripts now take their segment names as arguments. The study ran with the Lite-Motion-Retargeting (LMR) package of the `feat/layered-dataset` branch (pull request #11), not with the `src/` of this branch.

## Methods

The study compared these six methods:

| Method | Result key | Code in this folder | Sources |
|---|---|---|---|
| Rotation-copy IK | `ours`, `ours_tcal` | `tools/run_ours.py`, `tools/tcal.py` | All four |
| GMR | `gmr`, `gmr_tcal` | `ext/gmr/` | All four |
| HOI-Retarget | `hoi_retarget`, `hoi_retarget_tcal` | `ext/hoi_retarget/` | OMOMO |
| UMR | `umr` | `umr_work/` | OMOMO |
| Interaction mesh | `mesh` | `ext/holosoma/lite_pro/run_mesh.py` | All four |
| Mesh + rotation, our approach | `mesh_rot0`, `mesh_rot0.1`, `mesh_rot1`, `mesh_rot10` | `ext/holosoma/lite_pro/rot_mesh.py` | Pilot only |

The result keys are the folder names of the run. The key `ours` is the Rotation-copy IK of LMR, not our approach. A key that ends in `_tcal` is a run with the T-pose calibration. The number after `mesh_rot` is the rotation weight `w`.

- Rotation-copy IK is the per-frame IK of LMR. It copies the rest-normalized rotation of each human body onto its Lite link and plants the feet. For a source with objects, it retargets into the scaled room with the holds.
- GMR is [General Motion Retargeting](https://github.com/YanjieZe/GMR). `scripts/make_lite_pro.py` derives a Lite Pro model and two IK configs from the Lite zero pose. `scripts/human19_to_robot_dataset.py` gives GMR the 19 bodies of the comparison inputs.
- HOI-Retarget is [HOI-Retarget](https://github.com/leggedrobotics/hoi-retarget). Its stage 1 is GMR IK with object scaling, and its stage 2 is a contact optimization over windows of frames. It reads SMPL-X, so it ran on OMOMO only. `cmp/setup_lite_pro.py` installs the Lite Pro assets from the GMR setup, and `cmp/run_omomo.py` runs each segment.
- UMR is [UMR](https://github.com/hanyang9/UMR). It matches points on the surface of an SMPL-X body to points on the surface of the robot. It reads only SMPL-X, so it ran on OMOMO only. `umr_work/tools/convert_omomo.py` writes its input, `umr_work/run_full.sh` runs it, and `umr_work/tools/export_umr.py` writes its output in the common format.
- Interaction mesh is the interaction-mesh retargeter of [OmniRetarget](https://omniretarget.github.io), as [holosoma](https://github.com/amazon-far/holosoma) implements it, with its default weights, step size, iteration counts and tolerances. `build_robot.py` builds the holosoma copy of the Lite Pro model: a free joint, rigid fingers, a ground plane and sole points.
- Mesh + rotation is our approach. It adds two cost terms to each step of the Interaction mesh solver. The rotation term, with weight `w`, pulls the hands, the head and the chest to their goal rotations in every frame, and each foot while it swings. The swing-foot height term keeps the sole of a swinging foot at least as high above the floor as the scaled human toe is above its planted height. With `w = 0`, only the height term acts. Mesh + rotation reads the inputs with the T-pose calibration. The code of holosoma does not change.

## Sources

The study used four sources:

| Source key | Source | Segments | Rate | Objects |
|---|---|---|---|---|
| `lafan1bvh` | LAFAN1 | 77, all takes | 30 Hz | None |
| `robomocap` | RoboMoCap | 100 of the test split: 60 carries, 40 other takes | 120 Hz | Several per session |
| `omomo` | OMOMO | 602, the test split of the release | 30 Hz | One per segment. The mop and the vacuum have two parts. |
| `seed` | BONES-SEED | 1,000: 456 floor work, 544 standing | 120 Hz | None |

A carry is a RoboMoCap take in which a hand holds an object for 2 s or more. The BONES-SEED floor-work set holds the 456 takes that the version 3 filter of the motion dataset dropped for floor penetration. The standing set holds 544 kept takes of the test split. `tools/export_inputs.py` picked the sets with random seed 0 and wrote one input file per segment. `SPEC.md` gives the format of the input files and the output files.

## T-pose calibration

Rotation-copy IK and GMR put a Lite link at the rest-normalized human rotation times the rotation of that link in the Lite zero pose. HOI-Retarget uses GMR IK in its stage 1. Thus, the T-pose of the source must agree with the Lite zero pose. It does not quite agree: a human elbow or knee bends about an axis that differs from the Lite joint axis, and a human foot stands flat at a tilt.

`tools/tcal.py` measures these constants per source and writes them to `tcal.json`. Then it turns the rest frame of each body onto the frame of its Lite link:

- Upper arm, forearm, thigh and shin: the rest segment turns onto the Lite segment, and the elbow or knee axis turns as close as it can onto the Lite joint axis.
- Hand: the correction of its forearm, so that the wrist keeps its rest angle.
- Foot and toe: a turn about z that points the rest toe forward, then the median tilt of the foot while it stands flat.
- Pelvis, waist, chest, neck and head: no correction.

The calibration cut the median limb error of each method that copies rotations:

| Method | Source | Without calibration | With calibration |
|---|---|---|---|
| Rotation-copy IK | LAFAN1 | 5.2° | 2.8° |
| Rotation-copy IK | RoboMoCap | 4.8° | 2.7° |
| Rotation-copy IK | OMOMO | 10.7° | 6.2° |
| Rotation-copy IK | BONES-SEED | 5.1° | 2.1° |
| GMR | LAFAN1 | 5.7° | 4.3° |
| GMR | RoboMoCap | 5.7° | 5.1° |
| GMR | OMOMO | 12.4° | 6.8° |
| GMR | BONES-SEED | 4.6° | 3.9° |
| HOI-Retarget | OMOMO | 13.9° | 9.8° |

## Measures

`tools/score.py` resamples each output to 30 Hz and measures it on the robot side. `tools/summarize.py` pools the samples of each source over the segments that all listed methods finished. This README uses these names:

| Measure | Definition | Key in the results |
|---|---|---|
| Limb error | Median angle between a robot limb and its human limb | `limb_median_deg` |
| Under the floor | Share of frames in which a collision geom is more than 1 cm below the floor | `floor_frames_over_1cm` |
| Self overlap | Share of frames in which two collision geoms that must not touch overlap by more than 1 cm | `self_frames_over_1cm` |
| Foot slide p95 | 95th percentile of the horizontal speed of the lowest sole point, while that point is within 1 cm of the sole level of the segment | `slide_level_p95_cm_s` |
| Joint speed p99 | 99th percentile of the fastest joint between two frames, without the fingers | `speed_p99_rad_s` |
| Hand touching | Share of hold frames in which the signed distance from a hand to the held object is between -1 cm and 2 cm | `hold_contact` |
| Hand inside | Share of hold frames in which a hand is more than 1 cm inside the held object | `hold_inside_over_1cm` |
| Body in object | Share of frames in which a collision geom is more than 1 cm inside an object | `object_frames_over_1cm` |
| Cost | Solve time per minute of motion, without imports and model loading | `seconds_per_min` |

The hold frames of RoboMoCap come from its labels. OMOMO has no hold labels. `tools/hold_rule.py` fits a hold rule on the RoboMoCap labels, and the scorer applies that rule to OMOMO.

`tools/eval_ee.py` adds two measures that the scorer does not have:

- Rotation error: the median angle between a link and its goal rotation, for the hands, the head, the chest and the feet. The goal is the calibrated human rotation times the rotation of the link in the Lite zero pose. A foot counts only while the human toe moves.
- Swing drag: the share of swing frames in which the robot foot is less than 1 cm above the floor. A swing frame is a frame in which the scaled human toe is more than 3 cm above its planted height.

## Results

Each table pools all segments of one source. The rows of Rotation-copy IK, GMR and HOI-Retarget use the runs with the T-pose calibration. `results/summary_6.json` holds every measure, also for the runs without the calibration and for the subsets of RoboMoCap and BONES-SEED.

LAFAN1, 77 segments, 276 min:

| Method | Limb error | Under the floor | Self overlap | Foot slide p95 | Joint speed p99 | Cost |
|---|---|---|---|---|---|---|
| Rotation-copy IK | 2.8° | 14.3% | 18.7% | 44 cm/s | 14.4 rad/s | 36 s |
| GMR | 4.3° | 0.3% | 17.6% | 31 cm/s | 15.0 rad/s | 11 s |
| Interaction mesh | 6.7° | 0.3% | 2.5% | 108 cm/s | 11.6 rad/s | 679 s |

RoboMoCap, 100 segments, 207 min:

| Method | Limb error | Under the floor | Self overlap | Foot slide p95 | Joint speed p99 | Hand touching | Hand inside | Body in object | Cost |
|---|---|---|---|---|---|---|---|---|---|
| Rotation-copy IK | 2.7° | 3.7% | 50.2% | 27 cm/s | 6.3 rad/s | 19.3% | 57.9% | 55.1% | 31 s |
| GMR | 5.1° | 29.5% | 16.7% | 31 cm/s | 6.4 rad/s | 10.0% | 57.7% | 51.7% | 9 s |
| Interaction mesh | 5.7° | 0.4% | 0.4% | 49 cm/s | 5.9 rad/s | 25.1% | 0.1% | 1.7% | 866 s |

OMOMO, 602 segments, 56 min:

| Method | Limb error | Under the floor | Self overlap | Foot slide p95 | Joint speed p99 | Hand touching | Hand inside | Body in object | Cost |
|---|---|---|---|---|---|---|---|---|---|
| Rotation-copy IK | 6.2° | 1.6% | 20.1% | 10 cm/s | 6.6 rad/s | 29.4% | 57.1% | 47.6% | 33 s |
| GMR | 6.8° | 52.6% | 19.1% | 13 cm/s | 6.6 rad/s | 22.1% | 26.8% | 21.8% | 11 s |
| HOI-Retarget | 9.8° | 18.9% | 15.9% | 117 cm/s | 5.3 rad/s | 52.3% | 41.8% | 41.1% | 825 s |
| UMR | 14.1° | 0.0% | 0.5% | 142 cm/s | 6.2 rad/s | 8.0% | 2.6% | 3.6% | 101 s |
| Interaction mesh | 8.7° | 0.1% | 3.8% | 122 cm/s | 6.7 rad/s | 55.4% | 0.2% | 0.2% | 778 s |

BONES-SEED, 1,000 segments, 136 min:

| Method | Limb error | Under the floor | Self overlap | Foot slide p95 | Joint speed p99 | Cost |
|---|---|---|---|---|---|---|
| Rotation-copy IK | 2.1° | 48.2% | 52.5% | 19 cm/s | 13.6 rad/s | 39 s |
| GMR | 3.9° | 31.8% | 37.4% | 13 cm/s | 13.3 rad/s | 14 s |
| Interaction mesh | 8.8° | 1.2% | 11.7% | 63 cm/s | 10.7 rad/s | 793 s |

The tables show these results:

- Interaction mesh has the fewest frames with self overlap on LAFAN1, RoboMoCap and BONES-SEED. On OMOMO, only UMR has fewer.
- Interaction mesh has almost no hand or body inside an object. It costs 58 to 92 times as much as GMR. Its cost is that of the Python solver of holosoma.
- Interaction mesh has a high foot slide p95: 49 to 122 cm/s. The pilot below traced most of this slide to a swinging foot that drags along the floor.
- Rotation-copy IK has the smallest limb error in each source. But it has the most self overlap on RoboMoCap and BONES-SEED, and 48.2% of the BONES-SEED frames are under the floor.
- On OMOMO, HOI-Retarget touches the object in 52.3% of the hold frames, but its hand is inside the object in 41.8%. Interaction mesh touches it in 55.4%, with the hand inside in 0.2%.

## Pilot of Mesh + rotation

The pilot ran Mesh + rotation with the rotation weights `w` = 0, 0.1, 1 and 10. It used 60 segments: 15 of OMOMO, 10 of LAFAN1, 10 of RoboMoCap and 25 of BONES-SEED, 44 min in total. The table pools all 60 segments. Hand touching pools the segments with objects. The hand rotation error is the mean of the medians of the left hand and the right hand.

| Method | Hand rotation error | Head rotation error | Swing drag | Limb error | Foot slide p95 | Self overlap | Joint speed p99 | Hand touching |
|---|---|---|---|---|---|---|---|---|
| Interaction mesh | 47.9° | 47.1° | 10.0% | 6.1° | 61 cm/s | 2.7% | 10.0 rad/s | 20% |
| Mesh + rotation, `w` = 0 | 47.8° | 47.3° | 2.8% | 6.2° | 7 cm/s | 2.7% | 9.9 rad/s | 20% |
| Mesh + rotation, `w` = 0.1 | 2.8° | 4.9° | 3.0% | 6.3° | 7 cm/s | 3.1% | 10.4 rad/s | 66% |
| Mesh + rotation, `w` = 1 | 0.4° | 0.7° | 3.6% | 7.0° | 7 cm/s | 3.8% | 13.6 rad/s | 66% |
| Mesh + rotation, `w` = 10 | 0.04° | 0.09° | 3.2% | 7.7° | 8 cm/s | 7.0% | 16.1 rad/s | 65% |
| Rotation-copy IK | 0.3° | 0.3° | 13.0% | 2.8° | 21 cm/s | 24.4% | 12.3 rad/s | 13% |
| GMR | Not measured | Not measured | Not measured | 4.6° | 24 cm/s | 17.4% | 12.6 rad/s | 12% |

The study chose `w` = 1 for our approach. Compared with Interaction mesh, Mesh + rotation with `w` = 1 has these changes:

- The hand rotation error falls from 48° to 0.4°.
- The swing drag falls from 10% to 3.6%, and the foot slide p95 falls from 61 cm/s to 7 cm/s.
- Hand touching rises from 20% to 66%.
- The limb error rises from 6.1° to 7.0°.
- The joint speed p99 rises from 10.0 rad/s to 13.6 rad/s.

The swing-foot height term alone, at `w` = 0, gives most of the drop in foot slide. The rotation term gives the drop in rotation error and the rise in hand touching.

## Files

| Path | Content |
|---|---|
| `SPEC.md` | The shared spec of the study: the test sets, the input format, the output format and the rules |
| `tools/` | Input export, the Rotation-copy IK runner, the T-pose calibration, the scorer, the summaries, the checks and the Rerun recordings |
| `ext/gmr/` | The GMR files of the study, at their paths in the GMR repository |
| `ext/hoi_retarget/` | The HOI-Retarget files of the study, at their paths in the HOI-Retarget repository |
| `ext/holosoma/lite_pro/` | The Interaction mesh and Mesh + rotation runners, and the holosoma copy of the Lite Pro model |
| `umr_work/` | The UMR config, batch config, run script and conversion tools |
| `patches/` | The changes to the upstream files of GMR, HOI-Retarget and UMR |
| `sets.json` | The source file of each LAFAN1 and RoboMoCap segment, relative to the LMR cache. The RoboMoCap list gives the 60 carries first. |
| `meshes.json` | The mesh file of each object type, relative to `$RETARGET_CMP` |
| `tcal.json` | The T-pose constants of each source: the foot tilts and the hinge axes |
| `lists/` | Segment lists. Each file keeps only its LAFAN1 and RoboMoCap lines. |
| `results/summary_6.json` | Every measure per method, source and subset, on the 1,779 segments of the main run |
| `results/summary_tcal.json` | Rotation-copy IK and GMR, with and without the calibration, on the 220 segments of `lists/tcal_list.txt` |
| `results/summary_rot_pilot.json` | The pilot, per source and subset |
| `results/pooled_rot_pilot.json` | The pilot, all sources together, from `tools/pool_all.py` |
| `results/eval_ee_all.json` | Rotation error and swing drag on the pilot, from `tools/eval_ee.py` |
| `results/hold_rule.json` | The hold rule fit on the RoboMoCap labels, and its result on OMOMO |
| `results/tpose_check.json` | The T-pose of each source against the Lite zero pose, from `tools/tpose_check.py` |

The three segment lists are these:

- `lists/tcal_full_list.txt`: all 1,779 segments. The file keeps 177 lines.
- `lists/tcal_list.txt`: the 220 segments of the calibration check. The file keeps 60 lines.
- `lists/rot_pilot_list.txt`: the 60 segments of the pilot. The file keeps 20 lines.

## Run the study again

The scripts read the work folder from the environment variable `RETARGET_CMP`. The default is the current folder. The object paths in `meshes.json` are relative, so run each script from `$RETARGET_CMP`.

1. Make a private work folder, and set `RETARGET_CMP` to it.
2. Clone each upstream repository of the table below into its folder in `$RETARGET_CMP`, at its commit.
3. Apply the patch of each repository.
4. Copy the contents of this folder into `$RETARGET_CMP`. The method files go to their paths in the upstream checkouts.
5. Set `LITE_PRO_DIR` to the `lite_description/robots/lite_pro` folder of the installed `lite-description` package.
6. Set `LMR_CACHE` to the `.cache` folder of an LMR checkout of `feat/layered-dataset`.
7. Set `LMR_SRC` to the `src` folder of the same checkout.
8. Put the OMOMO object meshes in `objects/omomo/` and the RoboMoCap object meshes in `objects/robomocap/`.
9. In the LMR checkout, run `.venv/bin/python $RETARGET_CMP/tools/export_inputs.py $RETARGET_CMP`. The script writes `sets.json` and `inputs/`.
10. Make one virtual environment per method in `envs/<method>`.
11. Run each method. The usage line at the top of each runner gives its arguments.
12. Run `tools/score.py` on each method, then `tools/summarize.py`.

`tools/export_inputs.py` reads the properties of the version 3 BONES-SEED build from `logs/props_v3_seed.csv` in the LMR checkout.

| Repository | Folder | Commit | License | Patch |
|---|---|---|---|---|
| [GMR](https://github.com/YanjieZe/GMR) | `ext/gmr` | 25f56db | MIT | `patches/gmr_params.patch` |
| [HOI-Retarget](https://github.com/leggedrobotics/hoi-retarget) | `ext/hoi_retarget` | b341dad | BSD-3-Clause | `patches/hoi_retarget.patch` |
| [holosoma](https://github.com/amazon-far/holosoma) | `ext/holosoma` | 8c8ed46b | Apache-2.0 | None |
| [UMR](https://github.com/hanyang9/UMR) | `umr_work/UMR` | d1cdaed | MIT | `patches/umr_solve_time.patch` |

`patches/gmr_params.patch` adds Lite Pro to the robot tables of GMR. `patches/hoi_retarget.patch` adds Lite Pro to the robot tables and profiles of HOI-Retarget, and finds the frames of the Lite Pro bodies by their body type. `patches/umr_solve_time.patch` records the solve time of each motion, and does not change the solution. The patches contain lines of the upstream files, and those lines keep their upstream licenses.

## What this archive leaves out

This archive does not include these files:

- The data of OMOMO and BONES-SEED, and their segment names. The lists and `sets.json` keep only LAFAN1 and RoboMoCap.
- The per-segment files of every source: `inputs/`, `tcal_inputs/`, `outputs/`, `scores/` and `viz/`.
- The run notes of each method, `outputs/<method>/README.md`, because they name OMOMO and BONES-SEED segments.
- The generated robot assets: the meshes in `ext/holosoma/lite_pro/robot/lite_pro/`, and the Lite Pro assets of GMR, HOI-Retarget and UMR. The setup scripts make them again. The UMR assets also hold one scene file per OMOMO segment.
- The object meshes and the SMPL-X body models. Get them from their sources under their own licenses.

## Credits

- LAFAN1 by Ubisoft La Forge.
- RoboMoCap by BitRobot, CC BY 4.0.
- OMOMO by Li et al.: Jiaman Li, Jiajun Wu and C. Karen Liu, "Object Motion Guided Human Motion Synthesis", ACM Transactions on Graphics (SIGGRAPH Asia 2023).
- Motion Data by Bones Studio (BONES-SEED).

The OMOMO data and the BONES-SEED data are not included in this archive. The results give only aggregate numbers for these two sources.
