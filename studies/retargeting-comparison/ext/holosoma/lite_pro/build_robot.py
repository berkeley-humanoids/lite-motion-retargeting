"""Build holosoma's copy of the Lite Pro model.

Changes against the original MJCF (the original is not edited):
- free joint (unnamed, as holosoma expects) on `pelvis`;
- the 40 finger joints removed, so the fingers are rigid at 0;
- actuators removed (holosoma is kinematic);
- a ground plane named `ground` (holosoma's ground rule);
- point bodies on the sole: 4 corners per foot with 5 mm collision spheres flush with the sole
  (foot sticking and ground contact) and one toe point for the toe keypoint (the
  equivalents of G1's ankle_roll_sphere links).
Writes robot/lite_pro_holosoma.xml and robot/config.json.
"""

import itertools
import json
import os
import shutil
import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco
import numpy as np

SRC = Path(os.environ["LITE_PRO_DIR"])
OUT = Path(__file__).resolve().parent / "robot"
SIDES = ("left", "right")

# Our 19 input bodies -> Lite Pro bodies (frames at the matching joints).
JOINTS_MAPPING = {
    "pelvis": "pelvis",
    "left_hip": "left_hip_pitch",
    "left_knee": "left_knee_pitch",
    "left_foot": "left_foot",
    "left_toe": "left_toe_link",
    "right_hip": "right_hip_pitch",
    "right_knee": "right_knee_pitch",
    "right_foot": "right_foot",
    "right_toe": "right_toe_link",
    "waist": "waist_yaw",
    "chest": "chest",
    "neck": "neck_yaw",
    "head": "head",
    "left_shoulder": "left_shoulder_roll",
    "left_elbow": "left_elbow_pitch",
    "left_hand": "left_hand",
    "right_shoulder": "right_shoulder_roll",
    "right_elbow": "right_elbow_pitch",
    "right_hand": "right_hand",
}

# Self-collision groups (bodies with collision capsules).
TRUNK = ["pelvis", "chest", "head"]
LEG = ["hip_roll", "hip_yaw", "knee_pitch", "foot"]
ARM = ["shoulder_yaw", "elbow_pitch", "hand"]
SC_TOLERANCE = 0.02  # holosoma SelfCollisionConfig default
SPHERE_RADIUS = 0.005  # G1 ankle_roll_sphere geoms


def self_collision_pairs():
    """Body pairs that are not joined by one joint chain link; see README."""
    legs = {s: [f"{s}_{b}" for b in LEG] for s in SIDES}
    arms = {s: [f"{s}_{b}" for b in ARM] for s in SIDES}
    pairs = []
    pairs += itertools.product(arms["left"], arms["right"])
    # Leg against leg, without hip roll against hip roll: the joint limits alone set their gap.
    pairs += [(a, b) for a, b in itertools.product(legs["left"], legs["right"]) if not (a.endswith("hip_roll") and b.endswith("hip_roll"))]
    for a, l in itertools.product(SIDES, SIDES):
        pairs += itertools.product(arms[a], legs[l])
    for s in SIDES:
        # Arm against trunk, except the upper arm against the chest it hangs from.
        pairs += [(b, t) for b in arms[s] for t in TRUNK if (b, t) != (f"{s}_shoulder_yaw", "chest")]
        # Leg against trunk, except hip roll and thigh against the pelvis.
        pairs += [(b, t) for b in legs[s] for t in TRUNK if not (t == "pelvis" and b in legs[s][:2])]
        # Within a limb: the distal segment against the proximal one.
        pairs += [(f"{s}_hand", f"{s}_shoulder_yaw"), (f"{s}_foot", f"{s}_hip_yaw")]
    return [tuple(p) for p in pairs]


def sole_points(m, d, side):
    """Corner and toe points of the sole in the foot frame."""
    foot = m.body(f"{side}_foot").id
    caps = [g for g in range(m.ngeom) if m.geom_bodyid[g] == foot and m.geom_type[g] == mujoco.mjtGeom.mjGEOM_CAPSULE]
    caps.sort(key=lambda g: d.geom_xpos[g][0])  # heel to toe in the zero pose (facing +x)
    R, p = d.xmat[foot].reshape(3, 3), d.xpos[foot]

    def ends(g):
        axis = d.geom_xmat[g].reshape(3, 3)[:, 2] * m.geom_size[g][1]
        a, b = d.geom_xpos[g] + axis, d.geom_xpos[g] - axis
        return sorted([a, b], key=lambda v: -v[1])  # +y end first

    heel, tip = caps[0], caps[-1]
    # The front corners sit on the front capsule of the flat sole (the two capsules before the tip rise).
    front = max((g for g in caps if abs(d.geom_xpos[g][2] - d.geom_xpos[heel][2]) < 1e-3), key=lambda g: d.geom_xpos[g][0])
    # Corner spheres touch the sole plane: the capsule end centre moved down by the radius difference.
    down = np.array([0.0, 0.0, m.geom_size[heel][0] - SPHERE_RADIUS])
    world = {
        f"{side}_foot_sphere_1_link": ends(heel)[0] - down,
        f"{side}_foot_sphere_2_link": ends(heel)[1] - down,
        f"{side}_foot_sphere_3_link": ends(front)[0] - down,
        f"{side}_foot_sphere_4_link": ends(front)[1] - down,
        f"{side}_toe_link": d.geom_xpos[tip].copy(),
    }
    return {k: R.T @ (v - p) for k, v in world.items()}


def main():
    if OUT.exists():
        shutil.rmtree(OUT)
    shutil.copytree(SRC, OUT / "lite_pro")
    src_xml = OUT / "lite_pro/mjcf/lite_pro.xml"

    m0 = mujoco.MjModel.from_xml_path(str(src_xml))
    d0 = mujoco.MjData(m0)
    mujoco.mj_forward(m0, d0)
    mjcf_joints = [m0.joint(j).name for j in range(m0.njnt)]
    points = {s: sole_points(m0, d0, s) for s in SIDES}

    tree = ET.parse(src_xml)
    root = tree.getroot()
    root.find("compiler").set("meshdir", str((OUT / "lite_pro/meshes/visual").resolve()))
    for body in root.iter("body"):
        for j in body.findall("joint"):
            if "finger" in j.get("name"):
                body.remove(j)
    root.remove(root.find("actuator"))
    world = root.find("worldbody")
    world.insert(0, ET.Element("geom", name="ground", type="plane", size="10 10 0.1", pos="0 0 0"))
    pelvis = world.find("body[@name='pelvis']")
    pelvis.insert(0, ET.Element("freejoint"))
    for side in SIDES:
        foot = next(b for b in root.iter("body") if b.get("name") == f"{side}_foot")
        for name, p in points[side].items():
            body = ET.SubElement(foot, "body", name=name, pos=" ".join(f"{v:.6f}" for v in p))
            if "sphere" in name:  # G1's corner spheres collide too; each corner gets its own ground row
                ET.SubElement(body, "geom", name=name, type="sphere", size=str(SPHERE_RADIUS), group="3", density="0")
    xml_path = OUT / "lite_pro_holosoma.xml"
    tree.write(xml_path)

    m = mujoco.MjModel.from_xml_path(str(xml_path))
    d = mujoco.MjData(m)
    d.qpos[3] = 1.0
    mujoco.mj_forward(m, d)
    joints = [m.joint(j).name for j in range(1, m.njnt)]
    assert m.joint(0).type == mujoco.mjtJoint.mjJNT_FREE and m.joint(0).name == ""
    assert m.nq == 7 + len(joints) == 7 + 34, m.nq

    # Height in the zero pose: lowest collision point (sole) to the top of the visual mesh (head).
    coll = [g for g in range(m.ngeom) if m.geom_contype[g] or m.geom_conaffinity[g]]
    coll = [g for g in coll if m.geom_type[g] != mujoco.mjtGeom.mjGEOM_PLANE]
    sole_z = min(d.geom_xpos[g][2] - m.geom_size[g][0] for g in coll if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_CAPSULE)
    top_z = -np.inf
    for g in range(m.ngeom):
        if m.geom_type[g] != mujoco.mjtGeom.mjGEOM_MESH:
            continue
        mid = m.geom_dataid[g]
        v = m.mesh_vert[m.mesh_vertadr[mid] : m.mesh_vertadr[mid] + m.mesh_vertnum[mid]]
        top_z = max(top_z, (v @ d.geom_xmat[g].reshape(3, 3).T + d.geom_xpos[g])[:, 2].max())
    for g in coll:  # also the collision capsules
        if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_CAPSULE:
            axis = d.geom_xmat[g].reshape(3, 3)[:, 2] * m.geom_size[g][1]
            top_z = max(top_z, d.geom_xpos[g][2] + abs(axis[2]) + m.geom_size[g][0])
        elif m.geom_type[g] == mujoco.mjtGeom.mjGEOM_SPHERE:
            top_z = max(top_z, d.geom_xpos[g][2] + m.geom_size[g][0])

    # Self-collision pairs: check each pair is clear in the zero pose.
    pairs = self_collision_pairs()
    body_geoms = {}
    for g in coll:
        body_geoms.setdefault(m.body(m.geom_bodyid[g]).name, []).append(g)
    fromto = np.zeros(6)
    clearance = {}
    for a, b in pairs:
        dist = min(mujoco.mj_geomDistance(m, d, ga, gb, 1.0, fromto) for ga in body_geoms[a] for gb in body_geoms[b])
        clearance[f"{a}|{b}"] = round(float(dist), 4)
        assert dist > SC_TOLERANCE, (a, b, dist)

    for k, v in JOINTS_MAPPING.items():
        assert mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, v) >= 0, v
    foot_links = [f"{s}_foot_sphere_{i}_link" for i in range(1, 5) for s in SIDES]
    config = {
        "xml": str(xml_path),
        "robot_height": round(float(top_z - sole_z), 4),
        "pelvis_height": round(float(-sole_z), 4),
        "robot_dof": len(joints),
        "joints": joints,
        "mjcf_joints": mjcf_joints,
        "joints_mapping": JOINTS_MAPPING,
        "foot_sticking_links": foot_links,
        "foot_points_in_foot_frame": {k: [round(float(x), 5) for x in v] for s in SIDES for k, v in points[s].items()},
        "self_collision_pairs": pairs,
        "self_collision_geom_pairs": sum(len(body_geoms[a]) * len(body_geoms[b]) for a, b in pairs),
        "self_collision_zero_pose_clearance": clearance,
        "joint_range": {n: [float(x) for x in m.joint(n).range] for n in joints},
    }
    (OUT / "config.json").write_text(json.dumps(config, indent=1))
    print(json.dumps({k: config[k] for k in ("robot_height", "pelvis_height", "robot_dof", "self_collision_geom_pairs")}))
    print("pairs", len(pairs), "min clearance", min(clearance.items(), key=lambda kv: kv[1]))
    for k, v in config["foot_points_in_foot_frame"].items():
        bid = m.body(k).id
        print(k, np.round(d.xpos[bid], 4))


if __name__ == "__main__":
    main()
