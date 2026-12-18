# Source inputs

Use `uv run download --dataset NAME --root DIR` to fetch or unpack a source. Then run
`uv run build --dataset NAME --root DIR --out OUT`. The default source directory is `.cache/NAME`.
Keep restricted inputs and derived datasets private. The README lists credits and terms.

| Source | Inputs and conventions |
| --- | --- |
| lafan1 | Ubisoft BVH takes under `bvh/`, in centimetres at 30 Hz. |
| seed | Accept the BONES-SEED terms and sign into Hugging Face. Use SOMA Uniform at 120 Hz. Toe joints define the floor. |
| hiphi | Accept the HiPHI terms and sign into Hugging Face. Originals require about 430 GB. The reader skips mirrors and uses Spine1 for a short spine. |
| robomocap | BitRobot sessions use the rate from `meta.json` and offsets from `motions/skeleton.npz`. Keep marker tracks with the object tracks. |
| omomo | Place the [release](https://github.com/lijiaman/omomo_release) at `omomo_data.tar.gz` and licensed SMPL-X 1.1 models at `smplx/SMPLX_FEMALE.npz` and `smplx/SMPLX_MALE.npz`. Only unpack trusted inputs. |
| mmd_motions | Supply a VRM 1.0 humanoid as `character.vrm` and one ASCII-named `SEGMENT.vmd` per dance. |

## MMD

An optional `SEGMENT.json` accepts `title`, `author`, `url`, `text` and `fps`. Set `{"fps": 60}` for a 60 Hz
recording. The default is 30 Hz. Robot playback follows the music clock.

The VMD decoder reads bone curves and IK switches. The MMD reader maps the character into a 35-degree A-pose
at 0.065 metres per motion unit. It lowers the pelvis for straight-leg overreach when possible. The base layer
retains stage placement and finger keys. Human and robot playback omit the stage transform so camera cuts
do not teleport the dancer.

## RoboMoCap

Marker layouts are in millimetres. A fit requires a maximum error below 10 mm. An object with an unresolved
rigid-body frame remains visible through its markers. Only placed objects with available meshes and continuous
poses enter the solve. Some source tracks still overlap the actor's legs. In the earlier 1,323-session comparison
the marker correction reduced jumps of at least 5 cm from 1,127 to 596 overall, while 93 sessions got worse.
The reader does not discard a track solely because a leg intersects it.

## Adding a reader

Register the module and credit in `sources/__init__.py`. Implement `download`, `takes`, `segment_name` and
`read_take`. Segment IDs must be unique within the dataset. Readers with objects provide `object_meshes`.
Use the [dataset conventions](dataset.md) and add round-trip tests for the new skeleton and clock.
