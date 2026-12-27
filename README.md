# Lite Motion Retargeting

Lite Motion Retargeting (LMR) converts human motion datasets into Rerun datasets for the Berkeley Humanoid Lite Pro.
[omniroto](https://github.com/T-K-233/omniroto) does the retargeting. The datasets follow the Fluctlight motion
dataset format (`docs/dataset.md`): one Rerun dataset per source, one segment per take, one recording per segment and
layer.

```
source files --read--> base, human --omniroto--> lite_pro --> s0, viz
```

The `lite_pro` layer is named after its robot, the Berkeley Humanoid Lite Pro.

The `human` layer holds each take in one world for all sources: z up, metres, the floor at z = 0, every joint of the
source skeleton. The robot layers read only the `human` layer. The `time` timeline of each layer runs on its own clock:
human time in `base` and `human`, robot time in the robot layers. MMD keeps human time for music sync.
Other sources multiply it by `sqrt(scale)`. The bridge samples the skeleton with splines at 50 Hz on the robot clock.
Omniroto solves at that rate.

## Sources

| Dataset | Takes | Skeleton | omniroto input | Mode | Terms |
| --- | --- | --- | --- | --- | --- |
| `lafan1` | 77 BVH, 30 Hz | LAFAN1, 22 joints | 19 bodies | roto | CC BY-NC-ND 4.0, Ubisoft La Forge |
| `seed` | 142,220 BVH, 120 Hz | SOMA Uniform, 78 joints | SOMA rig | roto | BONES-SEED terms, no redistribution, credit Bones Studio |
| `robomocap` | 4,746 sessions, 120 Hz | Nokov, 23 joints, objects | 19 bodies + objects | OmniRoto | CC BY 4.0, credit BitRobot |
| `omomo` | 5,882 sequences, 30 Hz | SMPL-X, 24 joints, objects | 19 bodies + objects | OmniRoto | no stated terms: keep private |
| `hiphi` | 17,626 BVH (mirrors left out), 90 Hz | Noitom, 55 joints, objects | 19 bodies + objects | OmniRoto | ModalityNet Open Research License: non-commercial, no redistribution, credit HiPHI, Noitom Robotics |
| `mmd` | VMD files, 30 or 60 Hz | MMD semi-standard bones on a VRM character, 34 joints | 19 bodies | roto | the terms of each motion author, mostly no redistribution: keep private |
| `parahome` | 207 sequences of household activities, 30 Hz | SMPL-X, 52 joints with fingers, objects | 19 bodies + hand-held objects | OmniRoto | CC BY-NC-SA 4.0, credit ParaHome, SNU VCLab |

RoboMoCap uses four families: locomotion primitives, locomotion posture and dynamics, locomanipulation, and dynamic and
recovery. See [source inputs](docs/sources.md) for preparation and conventions.

## Setup

Python 3.14 and [uv](https://docs.astral.sh/uv/).

```bash
uv sync
```

The retargeting needs omniroto's SOMA rig at `.cache/soma_rig.npz`. It holds the BONES-SEED SOMA shapes, so it is not
in git. Build it with `roto prepare --bones-seed <seed folder> --soma-rig .cache/soma_rig.npz` from an omniroto
checkout, or copy it. The reference rig has md5 `b4d94b898fd5b5c48f32c9b9b903894b`.

## Run

```bash
uv run download --dataset lafan1                         # into .cache/lafan1
uv run build --dataset lafan1 --out motion_rrd/lafan1     # all layers
uv run build --dataset seed --out motion_rrd/seed --layers s0 viz --workers 48  # rebuild robot layers only
uv run serve --datasets lafan1=motion_rrd/lafan1          # catalog server on 127.0.0.1:51234
rerun rerun+http://localhost:51234                        # Rerun 0.44 viewer
```

The same address works in a browser. Open `http://localhost:51234` for the catalog, or
`http://localhost:51234/<dataset>/<segment>` for one motion, a link that stays valid when the server restarts. The
server listens on 127.0.0.1 only. To reach it from other machines, forward the port over a private network.

A dataset with a `camera` layer has a second blueprint, `camera`, in the blueprint menu of the top bar. It shows the
robot through the authored camera. Drag the view to leave the camera, and reset the blueprint to follow it again.

A dataset with an `audio` layer shows the waveform of the music below both views, and plays it with the dance.

`--segments` and `--limit` build part of a dataset. A failed segment goes to `failed.txt`, and the build goes on. The
`viz` layer draws the human on robot time, in step with the robot.

By default the build divides the available CPUs among active solver workers, up to 16 threads each.
Use `--threads 1` for the previous CPU budget or set an explicit limit on shared machines.
The wheel bundles the Lite Pro assets. Keep the private SOMA rig in `.cache/soma_rig.npz` under the working directory
for a wheel install, or under the repository root for an editable install.

Run `uv run pytest` for regressions and `uv run tools/prove_invariants.py` for the algebraic checks.
See the [audit](docs/audit.md) for performance measurements, assumptions and coverage gaps.

## Layout

| Path | What it holds |
| --- | --- |
| `src/lite_motion_retargeting/sources/` | One reader per source: download, takes, base layer, human layer, objects, labels |
| `src/lite_motion_retargeting/human.py` | The types of a take, and the 19-body map of each skeleton |
| `src/lite_motion_retargeting/objects.py` | Repair of object poses from the hands |
| `src/lite_motion_retargeting/spans.py` | Span tables: kept and dropped spans of the human layer |
| `src/lite_motion_retargeting/layers.py` | Write the base and human layers, read the human layer |
| `src/lite_motion_retargeting/retarget.py` | The omniroto bridge and the lite_pro layer |
| `src/lite_motion_retargeting/s0.py` | The s0 layer at 50 Hz, and the SuperMimic filter |
| `src/lite_motion_retargeting/viz.py` | The viz layer, the dataset assets, and the blueprint |
| `src/lite_motion_retargeting/robot.py` | The omniroto asset of Lite Pro, composed from lite_description |
| `src/lite_motion_retargeting/recording.py` | Read and write Rerun recordings |
| `src/lite_motion_retargeting/scripts/` | `download`, `build`, `serve` |
| `assets/lite_pro/` | The omniroto data of Lite Pro: slots, SOMA binding, hull colliders |
| `docs/dataset.md` | The dataset format |

## Constraints

- BONES-SEED, OMOMO, HiPHI and MMD data must stay private: do not upload or publish them, or datasets built from them.
- The HiPHI Hub repo is gated: accept its license on the Hub and log in before `uv run download --dataset hiphi`. Its
  originals unpack to about 430 GB.
- The catalog server registers the base layer of every segment, 0.1 MB of memory each, and the other layers of a segment
  when a viewer opens it. A dataframe query finds only those layers: read the files to use the whole dataset. Raise
  `ulimit -n` above the number of segments.
- omniroto pins numpy, scipy and mujoco-core to exact versions, so that a solve gives the same result on each run.
