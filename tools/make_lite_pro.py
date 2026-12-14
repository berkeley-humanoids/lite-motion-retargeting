"""Write the omniroto model of Lite Pro from lite_description: `python tools/make_lite_pro.py <mjcf> <urdf> <out>`.

<mjcf> is Lite Pro with the relaxed hands, as `lite_description.get_mjcf_path("lite_pro", hand="relaxed")` writes it,
with absolute mesh paths. <urdf> is `lite_description/robots/lite_pro/urdf/lite_pro.urdf`. The model is the MJCF with a
free joint on the pelvis, no actuators, and its meshes copied to `meshes/`. The script writes it twice:
`lite_pro_retarget.xml`, which the other steps of the asset in `assets/lite_pro/README.md` change, and
`lite_pro_visual.xml`, the viewer model, without the collision geoms. The viewer model keeps the meshes of the hands,
which the hand hulls of the retarget model replace. The script copies the URDF beside them.
"""

import re
import shutil
import sys
from pathlib import Path

source, urdf, out = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
(out / "meshes").mkdir(parents=True, exist_ok=True)


def copy_mesh(match: re.Match) -> str:
  mesh = Path(match.group(1))
  shutil.copy2(mesh, out / "meshes" / mesh.name)
  return f'file="{mesh.name}"'


xml = re.sub(r'file="(/[^"]+)"', copy_mesh, source.read_text())
xml = re.sub(r'<mujoco model="[^"]*">', '<mujoco model="lite_pro">', xml, count=1)
xml = re.sub(r"<compiler ", '<compiler meshdir="meshes/" ', xml, count=1)
xml = xml.replace('<body name="pelvis">', '<body name="pelvis">\n      <freejoint name="floating_base_joint" />', 1)
xml = re.sub(r"\n\s*<actuator>.*?</actuator>", "", xml, flags=re.S)
(out / "lite_pro_retarget.xml").write_text(xml)
(out / "lite_pro_visual.xml").write_text(re.sub(r'\n\s*<geom [^>]*group="3"[^>]*/>', "", xml))
shutil.copy2(urdf, out / "lite_pro.urdf")
print(f"{len(list((out / 'meshes').glob('*.stl')))} meshes")
