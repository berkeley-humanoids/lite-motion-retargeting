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
| parahome | The download fetches the 3 GB release and converts it. Place the SMPL-X models as for omomo. |
| mmd | Supply a VRM 1.0 humanoid as `character.vrm` and one ASCII-named `SEGMENT.vmd` per dance. |

## MMD

An optional `SEGMENT.json` accepts `title`, `author`, `url`, `text` and `fps`. Set `{"fps": 60}` for a 60 Hz
recording. The default is 30 Hz. Robot playback follows the music clock.

The VMD decoder reads bone curves and IK switches. The MMD reader maps the character into a 35-degree A-pose
at 0.065 metres per motion unit. It lowers the pelvis for straight-leg overreach when possible. The base layer
retains stage placement and finger keys. Human and robot playback omit the stage transform so camera cuts
do not teleport the dancer.

A camera VMD goes to `cameras/SEGMENT.vmd`, on the clock of the dance. The `camera` layer holds it in the robot frame:
its position takes the scale and floor of the retargeting, so the robot fills the picture as the dancer does. Two keys
on successive frames are a cut. If the camera was made for a taller or shorter model, set `camera_height` in
`SEGMENT.json` to raise it by that many motion units. The eyes of Lite Pro stand at 19.7 units. If it was made
for another cut of the song, set `camera_start` to the motion frame at which the camera starts and `camera_rate` to its
speed on the clock of the dance. A camera that follows a dancer whose stage bone moves needs that move taken out, as
playback omits it. Add a camera to a built dataset with
`uv run build --dataset mmd --out motion_rrd/mmd --layers camera --segments SEGMENT`.

Music goes to `audio/SEGMENT.ogg` (or `.mp3`, `.flac`, `.m4a`, `.wav`), and the `audio` layer holds the file as it is. It
starts with the dance, or at `audio_start` seconds if `SEGMENT.json` sets that. A negative value skips the start of the
file.

## RoboMoCap

Marker layouts are in millimetres. A fit requires a maximum error below 10 mm. An object with an unresolved
rigid-body frame remains visible through its markers. Only placed objects with available meshes and continuous
poses enter the solve. Some source tracks still overlap the actor's legs. In the earlier 1,323-session comparison
the marker correction reduced jumps of at least 5 cm from 1,127 to 596 overall, while 93 sessions got worse.
The reader does not discard a track solely because a leg intersects it.

## ParaHome

38 people do household activities in one room, 8.1 hours in 207 sequences. The release is pickled, so the download reads
it with an unpickler that accepts only arrays and tensors. It also merges the vertices of the scanned meshes, up to
120 MB each, on a grid of 100 cells along the diagonal. An articulated object is one object per part.

The SMPL-X fits jitter by 1 to 2 mm above 5 Hz, and the joints of the release do not. `cleanup.py` takes that out with
a 5 Hz low-pass that adds no delay. The hands then follow the joints of the release more closely, also in the fastest
motion.

The wrists follow the joints of the release to about a centimetre, but the feet do not follow the floor: they stand up
to 3 cm above it, sink 3 to 10 cm into it in a crouch, and wander. `cleanup.py` holds each resting foot in place at its
rest height, and makes it flat if it tilts by less than 15 degrees. Inverse kinematics of the leg takes up the change.
Where a leg is too short, the whole upper body sinks with it, by a median of 8 mm and a 95th percentile of 35 mm. That
also lowers the hands against the objects. The base layer keeps the poses of the release.

The solve uses only the objects that people carry (`SOLVED_OBJECTS`). omniroto takes an object as its convex hull, and
people reach into the furniture. All objects are in the human and viz layers. The time on the chair is dropped as
`seated`, because the robot scene has no chair. That is a pelvis less than 0.72 m above the ankles and 0.45 m from the
middle of the chair. People sit up to 0.41 m from it, and hardly anyone crouches within 0.5 m.

## Adding a reader

Register the module and credit in `sources/__init__.py`. Implement `download`, `takes`, `segment_name` and
`read_take`. Segment IDs must be unique within the dataset. Readers with objects provide `object_meshes`.
Use the [dataset conventions](dataset.md) and add round-trip tests for the new skeleton and clock.
