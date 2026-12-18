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
LICENSES = {
  "lafan1": "CC BY-NC-ND 4.0, Ubisoft La Forge",
  "seed": "BONES-SEED terms, no redistribution, credit Bones Studio",
  "robomocap": "CC BY 4.0, credit BitRobot",
  "omomo": "no stated terms, private",
  "hiphi": "ModalityNet Open Research License, non-commercial, no redistribution, credit HiPHI, Noitom Robotics",
  "mmd_motions": "the terms of each motion author, mostly no redistribution: keep private",
}
