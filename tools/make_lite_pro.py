# Write the input of omniroto's tools from the installed lite_description: python tools/make_lite_pro.py <work folder>
import re
import shutil
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import lite_description

from lite_motion_retargeting.robot import lite_pro

urdf = lite_description.get_urdf_path("lite_pro")
out = Path(sys.argv[1])
(out / "meshes").mkdir(parents=True, exist_ok=True)


def copy_mesh(match: re.Match) -> str:
  mesh = Path(match.group(1))
  shutil.copy2(mesh, out / "meshes" / mesh.name)
  return f'file="{mesh.name}"'


xml = re.sub(r'file="(/[^"]+)"', copy_mesh, ET.tostring(lite_pro(), encoding="unicode"))
xml = re.sub(r'<mujoco model="[^"]*">', '<mujoco model="lite_pro">', xml, count=1)
xml = re.sub(r"<compiler ", '<compiler meshdir="meshes/" ', xml, count=1)
xml = xml.replace('<body name="pelvis">', '<body name="pelvis">\n      <freejoint name="floating_base_joint" />', 1)
xml = re.sub(r"\n\s*<actuator>.*?</actuator>", "", xml, flags=re.S)
(out / "lite_pro_retarget.xml").write_text(xml)
shutil.copy2(urdf, out / "lite_pro.urdf")
print(f"{len(list((out / 'meshes').glob('*.stl')))} meshes")
