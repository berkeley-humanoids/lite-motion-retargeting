import itertools
from pathlib import Path

import mujoco
import numpy as np
from lite_description import get_mjcf_path

SIDES = ("left", "right")
FEET = ("left_foot", "right_foot")

# Human body to the Lite body at the same joint.
KEYPOINT_BODIES: dict[str, str] = {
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
ROTATION_BODIES = ("left_hand", "right_hand", "head", "chest")
CORNER_BODIES = tuple(f"{foot}_sphere_{k}_link" for foot in FEET for k in range(1, 5))
STICK_BODIES = tuple(f"{side}_foot_sphere_{k}_link" for k in range(1, 5) for side in SIDES)
CORNER_RADIUS = 0.005

TRUNK = ("pelvis", "chest", "head")
LEG = ("hip_roll", "hip_yaw", "knee_pitch", "foot")
ARM = ("shoulder_yaw", "elbow_pitch", "hand")


def self_collision_pairs() -> list[tuple[str, str]]:
    legs = {side: [f"{side}_{link}" for link in LEG] for side in SIDES}
    arms = {side: [f"{side}_{link}" for link in ARM] for side in SIDES}
    pairs = list(itertools.product(arms["left"], arms["right"]))
    # The joint limits alone keep the two hip rolls apart.
    pairs += [(a, b) for a, b in itertools.product(legs["left"], legs["right"])
              if not (a.endswith("hip_roll") and b.endswith("hip_roll"))]
    for arm_side, leg_side in itertools.product(SIDES, SIDES):
        pairs += itertools.product(arms[arm_side], legs[leg_side])
    for side in SIDES:
        pairs += [(link, trunk) for link in arms[side] for trunk in TRUNK
                  if (link, trunk) != (f"{side}_shoulder_yaw", "chest")]
        pairs += [(link, trunk) for link in legs[side] for trunk in TRUNK
                  if not (trunk == "pelvis" and link in legs[side][:2])]
        pairs += [(f"{side}_hand", f"{side}_shoulder_yaw"), (f"{side}_foot", f"{side}_hip_yaw")]
    return pairs


def sole_points(model: mujoco.MjModel, data: mujoco.MjData, side: str) -> dict[str, np.ndarray]:
    foot = model.body(f"{side}_foot").id
    capsules = [g for g in range(model.ngeom)
                if model.geom_bodyid[g] == foot and model.geom_type[g] == mujoco.mjtGeom.mjGEOM_CAPSULE]
    capsules.sort(key=lambda g: data.geom_xpos[g][0])

    def ends(g: int) -> list[np.ndarray]:
        axis = data.geom_xmat[g].reshape(3, 3)[:, 2] * model.geom_size[g][1]
        return sorted([data.geom_xpos[g] + axis, data.geom_xpos[g] - axis], key=lambda end: -end[1])

    heel, tip = capsules[0], capsules[-1]
    # The two capsules before the tip rise, so the front corners sit on the last flat one.
    front = max((g for g in capsules if abs(data.geom_xpos[g][2] - data.geom_xpos[heel][2]) < 1e-3),
                key=lambda g: data.geom_xpos[g][0])
    down = np.array([0.0, 0.0, model.geom_size[heel][0] - CORNER_RADIUS])
    world = {
        f"{side}_foot_sphere_1_link": ends(heel)[0] - down,
        f"{side}_foot_sphere_2_link": ends(heel)[1] - down,
        f"{side}_foot_sphere_3_link": ends(front)[0] - down,
        f"{side}_foot_sphere_4_link": ends(front)[1] - down,
        f"{side}_toe_link": data.geom_xpos[tip].copy(),
    }
    rotation, position = data.xmat[foot].reshape(3, 3), data.xpos[foot]
    return {name: rotation.T @ (point - position) for name, point in world.items()}


def lite_spec() -> mujoco.MjSpec:
    """Lite Pro without its visual geoms and meshes: the collidable geoms and the body inertials stay bit-identical."""
    spec = mujoco.MjSpec.from_file(str(get_mjcf_path("lite_pro")))
    for geom in [geom for geom in spec.geoms if geom.contype == 0 and geom.conaffinity == 0]:
        spec.delete(geom)
    used = {geom.meshname for geom in spec.geoms}
    for mesh in [mesh for mesh in spec.meshes if mesh.name not in used]:
        spec.delete(mesh)
    return spec


def build_model(objects: tuple[tuple[Path, float], ...]) -> mujoco.MjModel:
    lite = lite_spec().compile()
    data = mujoco.MjData(lite)
    mujoco.mj_forward(lite, data)
    points = {side: sole_points(lite, data, side) for side in SIDES}

    spec = lite_spec()
    for joint in [joint for joint in spec.joints if "finger" in joint.name]:
        spec.delete(joint)
    for actuator in list(spec.actuators):
        spec.delete(actuator)
    spec.worldbody.add_geom(name="ground", type=mujoco.mjtGeom.mjGEOM_PLANE, size=[10.0, 10.0, 0.1])
    spec.body("pelvis").add_freejoint()
    for side in SIDES:
        foot = spec.body(f"{side}_foot")
        for name, point in points[side].items():
            body = foot.add_body(name=name, pos=np.round(point, 6))
            if "sphere" in name:
                body.add_geom(name=name, type=mujoco.mjtGeom.mjGEOM_SPHERE, size=[CORNER_RADIUS, 0.0, 0.0], group=3,
                              density=0.0)
    for k, (mesh, scale) in enumerate(objects):
        spec.add_mesh(name=f"obj{k}_mesh", file=str(mesh), scale=[scale] * 3)
        body = spec.worldbody.add_body(name=f"obj{k}_link", mass=0.1, inertia=[0.002] * 3, explicitinertial=True)
        body.add_freejoint()
        body.add_geom(name=f"obj{k}", type=mujoco.mjtGeom.mjGEOM_MESH, meshname=f"obj{k}_mesh", contype=2,
                      conaffinity=1)
    return spec.compile()
