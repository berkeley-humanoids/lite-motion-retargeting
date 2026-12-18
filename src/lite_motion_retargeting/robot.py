import copy
import hashlib
import os
import shutil
import xml.etree.ElementTree as ET
from functools import cache
from pathlib import Path

import lite_description

PACKAGE = Path(__file__).resolve().parent
PACKAGED = (PACKAGE / "assets" / "lite_pro").is_dir()
# omniroto's data for Lite Pro: the slots, their SOMA binding, and retarget_geoms.xml, the geoms that omniroto built on
# the model of lite_description. The model itself comes from lite_description.
ROBOT = (PACKAGE if PACKAGED else PACKAGE.parents[1]) / "assets" / "lite_pro"
CACHE = (Path.cwd() if PACKAGED else PACKAGE.parents[1]) / ".cache"
HAND = "relaxed"
# rad/s. The velocity bound of each joint is min(URDF, VELOCITY_CAP).
VELOCITY_CAP = 20.0
SLOT_FILES = ("retarget_slots.npz", "soma_targets.npz")


def lite_pro() -> ET.Element:
  # lite_description generates the hands with the installed mujoco, in a cache that all environments share, and each
  # mujoco version writes other numbers. Generate them in our cache, with the mujoco of uv.lock.
  previous = os.environ.get("XDG_CACHE_HOME")
  os.environ["XDG_CACHE_HOME"] = str(CACHE)
  try:
    return ET.parse(lite_description.get_mjcf_path("lite_pro", hand=HAND)).getroot()
  finally:
    if previous is None:
      del os.environ["XDG_CACHE_HOME"]
    else:
      os.environ["XDG_CACHE_HOME"] = previous


def tree_fingerprint(root: ET.Element) -> str:
  # The slots, the binding and the hulls hold points in the body frames: they fit only this tree.
  parts = []
  for parent in root.iter():
    for body in parent.findall("body"):
      parts.append((parent.get("name"), body.get("name"), body.get("pos"), body.get("quat")))
      parts += [sorted(joint.attrib.items()) for joint in body.findall("joint")]
  parts += [sorted(exclude.attrib.items()) for exclude in root.iter("exclude")]
  return hashlib.sha256(repr(parts).encode()).hexdigest()


def velocity_limits(root: ET.Element) -> dict[str, float]:
  urdf = ET.parse(lite_description.get_urdf_path("lite_pro")).getroot()
  limits = {
    joint.get("name"): float(limit.get("velocity"))
    for joint in urdf.iter("joint")
    if (limit := joint.find("limit")) is not None
  }
  return {joint.get("name"): min(limits[joint.get("name")], VELOCITY_CAP) for joint in root.iter("joint")}


# The model without actuators and colliders, with a free root joint, and its meshes by file name under `meshes/`.
def visual_model(root: ET.Element) -> ET.Element:
  root = copy.deepcopy(root)
  root.set("model", "lite_pro")
  root.find("compiler").set("meshdir", "meshes/")
  for mesh in root.find("asset").iter("mesh"):
    mesh.set("file", Path(mesh.get("file")).name)
  root.remove(root.find("actuator"))
  root.find(".//body[@name='pelvis']").insert(0, ET.Element("freejoint", name="floating_base_joint"))
  for body in root.iter("body"):
    for geom in body.findall("geom[@group='3']"):
      body.remove(geom)
  return root


# The visual model with the geoms of retarget_geoms.xml, each at its index among the geoms of its body, and the
# velocity limits.
def retarget_model(root: ET.Element, geoms: ET.Element) -> ET.Element:
  model = visual_model(root)
  for spec in geoms.findall("body"):
    body = model.find(f".//body[@name='{spec.get('name')}']")
    for geom in body.findall("geom"):
      if geom.get("mesh") in spec.get("drop", "").split():
        body.remove(geom)
    for geom in spec.findall("geom"):
      kept, children = body.findall("geom"), list(body)
      index = int(geom.get("index"))
      at = children.index(kept[index]) if index < len(kept) else children.index(kept[-1]) + 1 if kept else len(children)
      body.insert(at, ET.Element("geom", {key: value for key, value in geom.attrib.items() if key != "index"}))
  model.find("asset").extend(copy.deepcopy(list(geoms.find("asset"))))
  custom = ET.SubElement(model, "custom")
  for joint, limit in velocity_limits(root).items():
    ET.SubElement(custom, "numeric", name=f"velocity_limit/{joint}", data=repr(limit))
  return model


def _write(path: Path, write) -> None:
  # Build workers write the same files at once: each writes a file of its own, then renames it.
  temporary = path.with_name(f".{path.name}.{os.getpid()}")
  write(temporary)
  os.replace(temporary, path)


# The omniroto asset folder of Lite Pro, in the cache: the two models, the slot files, and links to the meshes. Mesh
# paths relative to the folder keep the hash of the model, which each solve records, the same on every host.
@cache
def robot_dir() -> Path:
  geoms = ET.parse(ROBOT / "retarget_geoms.xml").getroot()
  root = lite_pro()
  if tree_fingerprint(root) != geoms.get("tree"):
    raise RuntimeError(
      f"lite_description changed the body tree of lite_pro since commit {geoms.get('lite_description')}: rebuild the "
      f"slots, the binding and the geoms in {ROBOT}, as its README says"
    )
  folder = CACHE / "lite_pro"
  (folder / "meshes").mkdir(parents=True, exist_ok=True)
  for mesh in root.find("asset").iter("mesh"):
    _write(folder / "meshes" / Path(mesh.get("file")).name, lambda path: path.symlink_to(mesh.get("file")))
  for name, model in (
    ("lite_pro_visual.xml", visual_model(root)),
    ("lite_pro_retarget.xml", retarget_model(root, geoms)),
  ):
    ET.indent(model, space="  ")
    _write(folder / name, lambda path: ET.ElementTree(model).write(path, encoding="unicode"))
  for name in SLOT_FILES:
    _write(folder / name, lambda path: shutil.copyfile(ROBOT / name, path))
  return folder
