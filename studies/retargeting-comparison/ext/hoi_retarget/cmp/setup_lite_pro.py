"""Install Lite Pro assets into HOI-Retarget from the GMR Lite Pro setup (ext/gmr, make_lite_pro.py).

Writes assets/robots/lite_pro/{lite_pro_mocap.xml, lite_pro_hoi.urdf} and
hoi_retarget/gmr/ik_configs/smplx_to_lite_pro.json. The URDF is the lite_description URDF with
absolute mesh paths, its joints listed in MJCF order (Pinocchio then numbers the joints as
MuJoCo does; the lite_description URDF lists the neck before the right arm), and the two palm-pad
frames of the mocap MJCF as fixed links.
"""

import os
import pathlib
import shutil
import xml.etree.ElementTree as ET

import numpy as np
from scipy.spatial.transform import Rotation as R

HOI = pathlib.Path(__file__).resolve().parents[1]
GMR = HOI.parent / "gmr"
SRC = pathlib.Path(os.environ["LITE_PRO_DIR"])
OUT = HOI / "assets" / "robots" / "lite_pro"


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    mjcf = GMR / "assets" / "lite_pro" / "lite_pro_mocap.xml"
    shutil.copy2(mjcf, OUT / "lite_pro_mocap.xml")
    shutil.copy2(
        GMR / "general_motion_retargeting" / "ik_configs" / "smplx_to_lite_pro.json",
        HOI / "hoi_retarget" / "gmr" / "ik_configs" / "smplx_to_lite_pro.json",
    )
    pads = {}
    for body in ET.parse(mjcf).getroot().iter("body"):
        for child in body.findall("body"):
            if child.get("name", "").endswith("palm_pad"):
                pads[child.get("name")] = (body.get("name"), child.get("pos"), child.get("quat"))
    urdf = (SRC / "urdf" / "lite_pro.urdf").read_text().replace('filename="../meshes/', f'filename="{SRC}/meshes/')
    robot = ET.fromstring(urdf)
    order = [j.get("name") for j in ET.parse(mjcf).getroot().iter("joint")]
    joints = robot.findall("joint")
    for j in joints:
        robot.remove(j)
    joints.sort(key=lambda j: order.index(j.get("name")) if j.get("name") in order else len(order))
    robot.extend(joints)
    ET.indent(robot)
    urdf = '<?xml version="1.0" ?>\n' + ET.tostring(robot, encoding="unicode") + "\n"
    extra = []
    for name, (parent, pos, quat) in pads.items():
        rpy = R.from_quat(np.fromstring(quat, sep=" "), scalar_first=True).as_euler("xyz")
        extra.append(
            f'  <joint name="{name}_joint" type="fixed">\n'
            f'    <origin xyz="{pos}" rpy="{" ".join(f"{v:.6f}" for v in rpy)}" />\n'
            f'    <parent link="{parent}" />\n    <child link="{name}" />\n  </joint>\n'
            f'  <link name="{name}">\n    <inertial>\n      <origin xyz="0 0 0" rpy="0 0 0" />\n'
            f'      <mass value="0.001" />\n'
            f'      <inertia ixx="1e-8" ixy="0" ixz="0" iyy="1e-8" iyz="0" izz="1e-8" />\n'
            f"    </inertial>\n  </link>\n"
        )
    urdf = urdf.replace("</robot>", "".join(extra) + "</robot>")
    (OUT / "lite_pro_hoi.urdf").write_text(urdf)
    print("palm pads:", pads)


if __name__ == "__main__":
    main()
