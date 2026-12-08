# The motion browser

`site/` is the motion browser: a static page that lists every motion in `dataset/` as a card. When you point at a card, the card plays its motion. When you open a card, the page shows a stage with a timeline, frame stepping, the path of the pelvis, and the command that opens the motion in Rerun. To open a motion directly, add `#<motion>` to the end of the address. Previous and Next step through the filtered cards, or through all motions if the open motion is not in the filter.

```bash
uv run build-site                      # dataset/ -> site/data/
uv run serve                           # then open http://localhost:8000
```

`uv run build-site` reads the robot layer of each motion, which is the layer that training reads. It writes the layer for the page as float32 rows, with the motions end to end in a few packs per source. [Data format](#data-format) describes the files. The page loads the robot meshes once. It reads a motion only when the card of that motion comes into view, as a byte range of its pack. Serve the page with `uv run serve`, or with another server that answers range requests, such as Caddy. `python -m http.server` answers a range request with the whole file.

`--sources lafan1` builds a page with LAFAN1 only. For a page that other people can reach, build with `--sources kimodo kimodolh2 kimodolh3`. The licenses of LAFAN1, AMASS and MotionDecode do not allow you to share their motions with the public.

The page shows the joints that each motion drives, and how many joints of each Lite variant the motion drives. It also filters the motions by the joint groups that they drive.

## Data format

| File | What it holds |
|---|---|
| `site/data/index.json.gz` | The motions: name, source, category, length and the location of each in its pack |
| `site/data/robot.json` | The link tree of the URDF, and a mesh per visual |
| `site/data/robot.bin` | The meshes: float32 xyz vertices, then uint32 triangles, each in the frame of its link |
| `site/data/packs/<source>-<n>.bin` | The motions of a source, end to end |

For each motion, a pack holds float32 rows at the rate of the robot layer. Then it holds the rows of the busiest 4 s again, as the preview that a card plays. A motion no longer than the preview has no preview, and its card plays the whole motion. An index entry gives each location as `[pack, offset, bytes]`, and the page reads it as a byte range. A file per motion would put more files in a Hub repo than the Hub accepts.

A row is the pelvis position (xyz), the pelvis rotation (xyzw, the order of three.js), then the angle of each joint that the motion moves. An index entry names its joints by a position in `joint_sets`, and the joints that its source drives by a position in `active_sets`. A joint that the entry does not name, such as a finger, stays at 0. The index also lists the joints of each joint group in `groups` and of each Lite variant in `robots`.

## Two views

The page plays a motion in two views. **Animation** plays it on a character, and the page shows this view first. **URDF** plays it on the robot of the URDF. The character is the VRM 1.0 model at `site/character.vrm`, which git does not track. Without this file, the page shows only the robot. If `site/` holds the file, `uv run publish` uploads it to the Space.

The character uses the joint angles unchanged. Each joint turns its bone about the axis that the joint has in the URDF at rest, where the character and the robot both stand in a T-pose. At the waist, neck, shoulders, wrists, hips and ankles, the robot stacks three joints at one point. There, the bone is a ball joint and uses all three angles, in the order that the URDF chains them. A finger uses its two knuckle joints the same way. The pelvis of the robot moves the hips of the character, so that the hip joints of the two line up and both stand with their soles on the floor.

## Collections

`site/collections.json` lists the collections that the page reads: folders of motion data, `data/` by default. A collection can also be on the Hub, because the Hub answers range requests from any site. The [Lite Motions](https://huggingface.co/spaces/Berkeley-Humanoids/Lite-Motions) Space works this way: its `collections.json` points at `web/` of each Hub dataset, as of the last commit to that repo. A collection marked `"private": true` loads only for a visitor who signs in with Hugging Face. The page reads it with the token of that account, so a private repo shows only to the people who can read it. After the sign-in, the Hub sends the visitor back to the page without the hash, so the open motion closes. The page merges the collections into one list, and draws the robot of the first.
