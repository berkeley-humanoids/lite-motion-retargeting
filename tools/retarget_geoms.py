# Write assets/lite_pro/retarget_geoms.xml from the model that omniroto's tools built on lite_description, and check
# that the model of robot_dir() compiles to that model: python tools/retarget_geoms.py <work>/lite_pro_retarget.xml
import importlib.metadata
import json
import os
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco
import numpy as np

from lite_motion_retargeting.robot import ROBOT, lite_pro, robot_dir, tree_fingerprint, visual_model

built_path = sys.argv[1]
built, root = ET.parse(built_path).getroot(), lite_pro()
base = visual_model(root)
url = json.loads(importlib.metadata.distribution("lite-description").read_text("direct_url.json") or "{}")
geoms = ET.Element(
  "retarget_geoms", lite_description=url.get("vcs_info", {}).get("commit_id", ""), tree=tree_fingerprint(root)
)
known = {mesh.get("name") for mesh in base.find("asset")}
ET.SubElement(geoms, "asset").extend(mesh for mesh in built.find("asset") if mesh.get("name") not in known)
bodies = {body.get("name"): body for body in base.iter("body")}
for body in built.iter("body"):
  ours, theirs = body.findall("geom"), bodies[body.get("name")].findall("geom")
  drop = [geom.get("mesh") for geom in theirs if all(geom.attrib != other.attrib for other in ours)]
  added = [(index, geom) for index, geom in enumerate(ours) if all(geom.attrib != other.attrib for other in theirs)]
  if drop or added:
    spec = ET.SubElement(geoms, "body", name=body.get("name"))
    if drop:
      spec.set("drop", " ".join(drop))
    for index, geom in added:
      ET.SubElement(spec, "geom", {"index": str(index), **geom.attrib})
ET.indent(geoms, space="  ")
ET.ElementTree(geoms).write(ROBOT / "retarget_geoms.xml", encoding="unicode")


# Compile from the folder of the model, so that both models hold the same mesh paths.
def compile_model(path: Path) -> mujoco.MjModel:
  os.chdir(path.parent)
  return mujoco.MjModel.from_xml_path(path.name)


expected = compile_model(Path(built_path).resolve())
composed = compile_model(robot_dir().resolve() / "lite_pro_retarget.xml")
differ = [
  name
  for name in dir(expected)
  if not name.startswith("_")
  and isinstance(getattr(expected, name), (np.ndarray, int))
  and not np.array_equal(getattr(expected, name), getattr(composed, name))
]
print(f"{len(geoms.findall('body'))} bodies with geoms of omniroto; fields that differ from {built_path}: {differ}")
sys.exit(1 if differ else 0)
