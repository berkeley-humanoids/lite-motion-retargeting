"""The motion sources. Each module reads one source and has the same functions:

- `download(root)`: fetch the source into `root`, or unpack what the user put there.
- `takes(root) -> list[Path]`: the files of the takes, one per segment.
- `segment_name(path) -> str`: the segment ID of a take, unique in its dataset.
- `read_take(path, root) -> Take`: the base layer, the human layer, the objects and the labels of a take.
- `object_meshes(root) -> dict[str, Path]`: the OBJ mesh of each object type, for a source with objects.
"""

from types import ModuleType

from . import hiphi, lafan1, mmd, omomo, robomocap, seed

SOURCES: dict[str, ModuleType] = {
  "lafan1": lafan1,
  "seed": seed,
  "robomocap": robomocap,
  "omomo": omomo,
  "hiphi": hiphi,
  "mmd_motions": mmd,
}
# The license of each source, and the credit it asks for.
LICENSES = {
  "lafan1": "CC BY-NC-ND 4.0, Ubisoft La Forge",
  "seed": "BONES-SEED terms, no redistribution, credit Bones Studio",
  "robomocap": "CC BY 4.0, credit BitRobot",
  "omomo": "no stated terms, private",
  "hiphi": "ModalityNet Open Research License, non-commercial, no redistribution, credit HiPHI, Noitom Robotics",
  "mmd_motions": "the terms of each motion author, mostly no redistribution: keep private",
}
