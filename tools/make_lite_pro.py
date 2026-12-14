"""Write the omniroto model of Lite Pro from lite_description: `python tools/make_lite_pro.py <lite_pro.xml> <out>`.

The model is `lite_pro.xml` with a free joint on the pelvis, the finger joints removed (the fingers stay at zero), no
actuators, and `meshdir="meshes/"`. The script writes it twice: `lite_pro_retarget.xml`, which the other steps of the
asset in `assets/lite_pro/README.md` change, and `lite_pro_visual.xml`, the viewer model, without the collision geoms.
The viewer model keeps the meshes of the hands, which the hand hulls of the retarget model replace. The script copies
the visual STL meshes and the URDF beside them.
"""

import re
import shutil
import sys
from pathlib import Path

source, out = Path(sys.argv[1]), Path(sys.argv[2])
(out / "meshes").mkdir(parents=True, exist_ok=True)
xml = source.read_text()
xml = xml.replace('meshdir="../meshes/visual/"', 'meshdir="meshes/"')
xml = xml.replace('<body name="pelvis">', '<body name="pelvis">\n      <freejoint name="floating_base_joint" />', 1)
fingers = len(re.findall(r'<joint name="(left|right)_finger\d_j\d"', xml))
xml = re.sub(r'\n\s*<joint name="(left|right)_finger\d_j\d"[^>]*/>', "", xml)
xml = re.sub(r"\n\s*<actuator>.*?</actuator>", "", xml, flags=re.S)
(out / "lite_pro_retarget.xml").write_text(xml)
(out / "lite_pro_visual.xml").write_text(re.sub(r'\n\s*<geom [^>]*group="3"[^>]*/>', "", xml))
for mesh in (source.parent.parent / "meshes" / "visual").glob("*.stl"):
  shutil.copy2(mesh, out / "meshes" / mesh.name)
shutil.copy2(source.parent.parent / "urdf" / "lite_pro.urdf", out / "lite_pro.urdf")
print(f"{fingers} finger joints removed")
