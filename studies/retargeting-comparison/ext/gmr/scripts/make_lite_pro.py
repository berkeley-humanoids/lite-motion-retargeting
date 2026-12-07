"""Add Lite Pro to GMR: a mocap MJCF and two IK configs, derived from the robot zero pose.

The mocap MJCF is the lite_description MJCF plus a free joint on the pelvis and, like GMR's
g1_mocap_29dof.xml, massless frames that carry IK and contact targets:
  - {left,right}_toe_link: on the sole midline at the same place as the G1 toe_link on the G1 sole
    (86.1 % of the sole length from the heel, 1.5 cm above the sole);
  - {left,right}_palm_pad: on the palm surface under the midpoint of the wrist and the middle-finger
    distal joint (the SMPL-X palm anchor that HOI-Retarget uses).
Both frames are world-aligned in the zero pose. Sibling bodies are sorted by the name of their
joint and the actuators follow the joints, so that MuJoCo numbers the joints as Pinocchio does from
the URDF (urdfdom keeps joints in a name-sorted map); HOI-Retarget needs the two orders to agree.

The IK configs copy smplx_to_g1.json (tables, weights, position offsets) with Lite Pro link names.
Rotation offsets come from the zero pose, which is a T-pose facing +x:
  - human19 (rest-normalized, identity = T-pose facing +x): offset = R_link(zero);
  - smplx (global joint rotations, identity = SMPL-X canonical T-pose, y up, facing +z):
    offset = R_c^-1 R_link(zero), R_c the canonical-to-world rotation of a T-pose facing +x.
The human scale table holds the values for a reference human; run scripts recompute it per segment
with scale_table().

Run: python scripts/make_lite_pro.py <reference human rest .npy (19, 3) or "none">
"""

import json
import os
import pathlib
import sys
import xml.etree.ElementTree as ET

import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation as R

HERE = pathlib.Path(__file__).resolve().parent
GMR_ROOT = HERE.parent
SRC = pathlib.Path(os.environ["LITE_PRO_DIR"])
OUT_XML = GMR_ROOT / "assets" / "lite_pro" / "lite_pro_mocap.xml"
CONFIGS = GMR_ROOT / "general_motion_retargeting" / "ik_configs"

# G1 toe_link on the G1 sole (g1_mocap_29dof.xml): sole x in [-0.055, 0.125], toe x 0.1,
# sole bottom z -0.035, toe z -0.02.
G1_TOE_FRACTION = (0.1 + 0.055) / (0.125 + 0.055)
G1_TOE_HEIGHT = -0.02 + 0.035

HUMAN19 = [
    "pelvis", "left_hip", "left_knee", "left_foot", "left_toe", "right_hip", "right_knee",
    "right_foot", "right_toe", "waist", "chest", "neck", "head", "left_shoulder", "left_elbow",
    "left_hand", "right_shoulder", "right_elbow", "right_hand",
]  # fmt: skip

# smplx_to_g1.json rows: G1 link -> (Lite Pro link, human19 body, SMPL-X joint).
LINKS = {
    "pelvis": ("pelvis", "pelvis", "pelvis"),
    "left_hip_roll_link": ("left_hip_roll", "left_hip", "left_hip"),
    "left_knee_link": ("left_knee_pitch", "left_knee", "left_knee"),
    "left_toe_link": ("left_toe_link", "left_toe", "left_foot"),
    "right_hip_roll_link": ("right_hip_roll", "right_hip", "right_hip"),
    "right_knee_link": ("right_knee_pitch", "right_knee", "right_knee"),
    "right_toe_link": ("right_toe_link", "right_toe", "right_foot"),
    "torso_link": ("chest", "chest", "spine3"),
    "left_shoulder_yaw_link": ("left_shoulder_yaw", "left_shoulder", "left_shoulder"),
    "left_elbow_link": ("left_elbow_pitch", "left_elbow", "left_elbow"),
    "left_wrist_yaw_link": ("left_hand", "left_hand", "left_wrist"),
    "right_shoulder_yaw_link": ("right_shoulder_yaw", "right_shoulder", "right_shoulder"),
    "right_elbow_link": ("right_elbow_pitch", "right_elbow", "right_elbow"),
    "right_wrist_yaw_link": ("right_hand", "right_hand", "right_wrist"),
}
# Lite Pro has a 3-DoF neck that the G1 lacks: the head follows the torso row's weights.
HEAD = ("head", "head", "head")

LEG_BODIES = ["pelvis", "left_hip", "right_hip", "left_knee", "right_knee", "left_toe", "right_toe",
              "chest", "head"]  # fmt: skip
ARM_BODIES = ["left_shoulder", "left_elbow", "left_hand", "right_shoulder", "right_elbow", "right_hand"]
# Robot joint centres that match the human arm bodies (zero pose).
ARM_JOINTS = {
    "left_shoulder": "left_shoulder_pitch", "left_elbow": "left_elbow_pitch", "left_hand": "left_hand",
    "right_shoulder": "right_shoulder_pitch", "right_elbow": "right_elbow_pitch", "right_hand": "right_hand",
}  # fmt: skip

# SMPL-X canonical frame (y up, facing +z, left +x) -> world (z up, facing +x, left +y).
R_C = R.from_matrix([[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])


def load(xml: str):
    model = mj.MjModel.from_xml_string(xml)
    data = mj.MjData(model)
    mj.mj_forward(model, data)
    return model, data


def capsule_ends(model, data, body):
    out = []
    for g in range(model.ngeom):
        if model.geom_bodyid[g] == model.body(body).id and model.geom_type[g] == mj.mjtGeom.mjGEOM_CAPSULE:
            axis = data.geom_xmat[g].reshape(3, 3)[:, 2] * model.geom_size[g][1]
            out.append((data.geom_xpos[g] - axis, data.geom_xpos[g] + axis, model.geom_size[g][0]))
    return out


def frame_xml(name, body, world_pos, model, data):
    """A massless child of ``body`` at ``world_pos`` (zero pose), world-aligned in the zero pose."""
    b = model.body(body).id
    rot = R.from_quat(data.xquat[b], scalar_first=True)
    pos = rot.inv().apply(world_pos - data.xpos[b])
    quat = rot.inv().as_quat(scalar_first=True)
    return f'<body name="{name}" pos="{" ".join(f"{v:.6f}" for v in pos)}" quat="{" ".join(f"{v:.6f}" for v in quat)}" />'


def build_xml() -> str:
    xml = (SRC / "mjcf" / "lite_pro.xml").read_text()
    xml = xml.replace('meshdir="../meshes/visual/"', f'meshdir="{SRC / "meshes" / "visual"}/"')
    xml = xml.replace('<body name="pelvis">', '<body name="pelvis">\n      <freejoint name="pelvis" />', 1)
    model, data = load(xml)
    frames = {}
    for side in ("left", "right"):
        caps = capsule_ends(model, data, f"{side}_foot")
        pts = np.array([p for a, b, r in caps for p in (a, b)])
        radius = caps[0][2]
        heel, toe = pts[:, 0].min() - radius, pts[:, 0].max() + radius
        sole = pts[:, 2].min() - radius
        toe_pos = np.array([heel + G1_TOE_FRACTION * (toe - heel), pts[:, 1].mean(), sole + G1_TOE_HEIGHT])
        frames[f"{side}_foot"] = frame_xml(f"{side}_toe_link", f"{side}_foot", toe_pos, model, data)

        caps = sorted(capsule_ends(model, data, f"{side}_hand"), key=lambda c: -c[2])[:2]  # palm capsules
        axis_mid = np.mean([0.5 * (a + b) for a, b, r in caps], axis=0)
        wrist = data.xpos[model.body(f"{side}_hand").id]
        dip = data.xpos[model.body(f"{side}_finger3_j4").id]  # middle finger, distal joint
        # The palm faces where the fingers flex: -z in the zero pose (checked by flexing finger3_j3).
        pad = np.array([axis_mid[0], 0.5 * (wrist[1] + dip[1]), axis_mid[2] - caps[0][2]])
        frames[f"{side}_hand"] = frame_xml(f"{side}_palm_pad", f"{side}_hand", pad, model, data)
    # GMR robot files stand the robot on the floor (g1_mocap_29dof.xml: pelvis pos="0 0 0.793"): IK starts there.
    sole = min(a[2] - r for b in ("left_foot", "right_foot") for a, _, r in capsule_ends(model, data, b))
    xml = xml.replace('<body name="pelvis">', f'<body name="pelvis" pos="0 0 {-sole:.6f}">', 1)
    lines = xml.splitlines()
    out = []
    for line in lines:
        out.append(line)
        for body, frame in frames.items():
            if line.strip().startswith(f'<body name="{body}"'):
                indent = line[: len(line) - len(line.lstrip())]
                out.append(indent + "  " + frame)
    return sort_joints("\n".join(out) + "\n")


def sort_joints(xml: str) -> str:
    root = ET.fromstring(xml)

    def key(body):
        joint = body.find("joint")
        return (joint if joint is not None else body).get("name")

    def visit(body):
        children = body.findall("body")
        for child in children:
            body.remove(child)
            visit(child)
        body.extend(sorted(children, key=key))

    for body in root.find("worldbody").findall("body"):
        visit(body)
    order = [j.get("name") for j in root.iter("joint")]
    actuator = root.find("actuator")
    motors = list(actuator)
    for motor in motors:
        actuator.remove(motor)
    actuator.extend(sorted(motors, key=lambda a: order.index(a.get("joint"))))
    ET.indent(root)
    return ET.tostring(root, encoding="unicode") + "\n"


def robot_zero(xml: str):
    model, data = load(xml)
    pos = {model.body(b).name: data.xpos[b].copy() for b in range(model.nbody)}
    rot = {model.body(b).name: R.from_quat(data.xquat[b], scalar_first=True) for b in range(model.nbody)}
    sole = min(a[2] - r for b in ("left_foot", "right_foot") for a, _, r in capsule_ends(model, data, b))
    return pos, rot, pos["pelvis"][2] - sole


def scale_table(rest: np.ndarray, robot_pos: dict, pelvis_height: float) -> dict:
    """Per-body human scale, from the human rest pose (19, 3) and the robot zero pose.

    Legs, root, torso and head: robot pelvis height / human pelvis height (both above the floor).
    Arms: least-squares s minimising sum |s h_i - r_i|^2 over the pelvis-relative shoulder, elbow and
    hand of the human (h) and the robot joint centres (r).
    """
    rest = dict(zip(HUMAN19, rest))
    s_leg = pelvis_height / rest["pelvis"][2]
    h = np.array([rest[b] - rest["pelvis"] for b in ARM_BODIES])
    r = np.array([robot_pos[ARM_JOINTS[b]] - robot_pos["pelvis"] for b in ARM_BODIES])
    s_arm = float((h * r).sum() / (h * h).sum())
    return {**{b: float(s_leg) for b in LEG_BODIES}, **{b: s_arm for b in ARM_BODIES}}


def config(robot_rot: dict, table: dict, human: str, height: float) -> dict:
    g1 = json.loads((CONFIGS / "smplx_to_g1.json").read_text())
    col = 1 if human == "human19" else 2
    to_smplx = {row[1]: row[2] for row in list(LINKS.values()) + [HEAD]}
    pre = R.identity() if human == "human19" else R_C.inv()

    def row(link, body, entry):
        rot = (pre * robot_rot[link]).as_quat(scalar_first=True)
        return [body, entry[1], entry[2], entry[3], [round(float(v), 8) for v in rot]]

    out = {
        "robot_root_name": "pelvis",
        "human_root_name": "pelvis",
        "ground_height": g1["ground_height"],
        "human_height_assumption": round(height, 4),
        "use_ik_match_table1": True,
        "use_ik_match_table2": True,
        "human_scale_table": {
            (b if human == "human19" else to_smplx[b]): round(v, 4) for b, v in table.items()
        },
    }
    if human == "smplx":
        out["ground_offset"] = 0.02  # HOI-Retarget's key, as in its smplx_to_g1.json
    for t in ("ik_match_table1", "ik_match_table2"):
        out[t] = {}
        for g1_link, names in LINKS.items():
            out[t][names[0]] = row(names[0], names[col], g1[t][g1_link])
        out[t][HEAD[0]] = row(HEAD[0], HEAD[col], g1[t]["torso_link"])
    return out


def main():
    xml = build_xml()
    OUT_XML.parent.mkdir(parents=True, exist_ok=True)
    OUT_XML.write_text(xml)
    pos, rot, pelvis_height = robot_zero(xml)
    rest = np.load(sys.argv[1]) if len(sys.argv) > 1 and sys.argv[1] != "none" else None
    if rest is None:  # placeholder table; run scripts always recompute it per segment
        table = {**{b: 1.0 for b in LEG_BODIES}, **{b: 1.0 for b in ARM_BODIES}}
        height = 1.0
    else:
        table = scale_table(rest, pos, pelvis_height)
        height = float(rest[HUMAN19.index("head")][2])
    for human in ("human19", "smplx"):
        path = CONFIGS / f"{human}_to_lite_pro.json"
        path.write_text(json.dumps(config(rot, table, human, height), indent=4) + "\n")
        print("wrote", path)
    print("wrote", OUT_XML, "pelvis height", round(pelvis_height, 4))
    for name in ("left_toe_link", "right_toe_link", "left_palm_pad", "right_palm_pad"):
        print(name, np.round(pos[name], 4))


if __name__ == "__main__":
    main()
