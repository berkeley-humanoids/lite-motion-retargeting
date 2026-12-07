"""Retarget one comparison input onto Lite Pro with holosoma's interaction-mesh retargeter.

Usage: run_mesh.py <input.npz> <output.npz>

The driver replaces holosoma's data loaders; the solver is holosoma's InteractionMeshRetargeter with
its default weights, step size, iteration counts and tolerances. See ../README in outputs/mesh.
"""

import json
import os
import pickle
import shutil
import sys
import time
import xml.etree.ElementTree as ET
from pathlib import Path
from types import SimpleNamespace

import cvxpy as cp
import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from holosoma_retargeting.config_types.retargeter import RetargeterConfig, SelfCollisionConfig
from holosoma_retargeting.config_types.task import TaskConfig
from holosoma_retargeting.examples.robot_retarget import create_ground_points
from holosoma_retargeting.src.interaction_mesh_retargeter import InteractionMeshRetargeter
from holosoma_retargeting.src.utils import (
    calculate_laplacian_coordinates,
    create_interaction_mesh,
    extract_foot_sticking_sequence_velocity,
    get_adjacency_list,
    load_object_data,
    preprocess_motion_data,
)

HERE = Path(__file__).resolve().parent
ROBOT = HERE / "robot"
CFG = json.loads((ROBOT / "config.json").read_text())
ROOT = Path(os.environ.get("RETARGET_CMP", "."))
MESHES = json.loads((ROOT / "meshes.json").read_text())
HOLOSOMA = HERE.parent / "src/holosoma_retargeting/holosoma_retargeting"
TOES = ["left_toe", "right_toe"]
RELAX = (set(), {"self"}, {"self", "contact"})  # rows left out on each retry of an infeasible QP
SOLVE_FPS = 30  # holosoma's rate: its 120 Hz mocap path keeps every 4th frame
MAT_HEIGHT = 0.1  # holosoma preprocess_motion_data default
# Human height = rest head height * HEAD_TO_HEIGHT where holosoma has no height (all but OMOMO).
# The ratio is height_dict / rest head height on the OMOMO test inputs (calibrate_height.py).
HEAD_TO_HEIGHT = json.loads((HERE / "head_to_height.json").read_text())["ratio"]


class LiteProRetargeter(InteractionMeshRetargeter):
    """holosoma's retargeter with the interaction mesh in the world frame, for any number of objects.

    With one object and the same object pose on the human and the robot side, the world frame gives
    the same Laplacian cost as holosoma's object frame (both sides turn by the same rotation).
    """

    failures: list
    n_solves: int
    drop: set = set()

    def _calc_manipulator_jacobians(self, q, links, obj_frame=False, point_offsets=None):
        return super()._calc_manipulator_jacobians(q, links, obj_frame=False, point_offsets=point_offsets)

    def _compute_self_collision_constraints(self, frame_idx):
        if self.drop:
            return {}, {}
        # holosoma's method with `dist < threshold` in place of `<=`. mj_geomDistance caps the distance
        # at the threshold and leaves fromto at zero for a pair beyond it, so holosoma adds an all-zero
        # row (0 >= tol - threshold) for every such pair. Leaving these rows out keeps the QP the same.
        if not self._self_collision_enabled:
            return {}, {}
        m, d = self.robot_model, self.robot_data
        threshold = float(self.collision_detection_threshold)
        Js, phis = {}, {}
        fromto = np.zeros(6)
        for a, b in self._self_collision_geom_pairs:
            fromto[:] = 0.0
            dist = mujoco.mj_geomDistance(m, d, a, b, threshold, fromto)
            if dist < threshold:
                Js[("self", a, b)] = self._compute_jacobian_for_contact_relative(
                    m.geom(a), m.geom(b), self._geom_names[a], self._geom_names[b], fromto, dist
                )
                phis[("self", a, b)] = float(dist)
        return Js, phis

    def _update_jacobians_and_phis_from_q(self, q):
        Js, phis = super()._update_jacobians_and_phis_from_q(q)
        return ({}, {}) if "contact" in self.drop else (Js, phis)

    def iterate(self, q_locked, q_n, q_t_last, target_laplacian, adj_list, obj_pts_local, foot_sticking,
                w_nominal_tracking=0.0, q_a_nominal=None, init_t=False, n_iter=10, frame_idx=0):
        # holosoma's iterate. Where holosoma raises on an infeasible QP, we solve the QP again without
        # the self-collision rows, then without any collision rows, and record it; if that fails
        # too, the frame keeps its last iterate.
        last_cost, cost = np.inf, np.nan
        for _ in range(n_iter):
            for level, drop in enumerate(RELAX):
                self.drop = drop
                self.n_solves += 1
                try:
                    q_new, cost = self.solve_single_iteration(
                        q_locked=q_locked, q_a_n_last=q_n[self.q_a_indices], q_t_last=q_t_last,
                        target_laplacian=target_laplacian, adj_list=adj_list, obj_pts_local=obj_pts_local,
                        foot_sticking=foot_sticking, q_a_nominal=q_a_nominal, w_nominal_tracking=w_nominal_tracking,
                        init_t=init_t, frame_idx=frame_idx,
                    )
                    break
                except (RuntimeError, cp.error.SolverError) as error:
                    self.failures.append((frame_idx, level, str(error)))
            else:
                self.drop = set()
                break
            self.drop = set()
            q_n = q_new
            if np.isclose(cost, last_cost):
                break
            last_cost = cost
        return q_n, cost


def constants(object_name: str, urdf: Path) -> SimpleNamespace:
    """holosoma task constants for Lite Pro; holosoma loads urdf.replace('.urdf', '.xml' or '_w_<obj>.xml')."""
    return SimpleNamespace(
        ROBOT_DOF=CFG["robot_dof"],
        ROBOT_HEIGHT=CFG["robot_height"],
        ROBOT_URDF_FILE=str(urdf),
        FOOT_STICKING_LINKS=CFG["foot_sticking_links"],
        MANUAL_LB={"3": -1.0, "4": -1.0, "5": -1.0, "6": -1.0},  # holosoma's quaternion bounds
        MANUAL_UB={"3": 1.0, "4": 1.0, "5": 1.0, "6": 1.0},
        MANUAL_COST={},
        NOMINAL_TRACKING_INDICES=np.array([], dtype=int),
        DEMO_JOINTS=None,
        JOINTS_MAPPING=CFG["joints_mapping"],
        TOE_NAMES=TOES,
        OBJECT_NAME=object_name,
    )


def write_scene(objects: list[dict], path: Path) -> None:
    """Write the robot model with one free mesh body per object (geoms named obj<k>)."""
    tree = ET.parse(CFG["xml"])
    root = tree.getroot()
    asset, world = root.find("asset"), root.find("worldbody")
    for k, obj in enumerate(objects):
        asset.append(ET.Element("mesh", name=f"obj{k}_mesh", file=obj["mesh"], scale=" ".join([str(obj["scale"])] * 3)))
        body = ET.SubElement(world, "body", name=f"obj{k}_link")
        ET.SubElement(body, "freejoint")
        ET.SubElement(body, "inertial", pos="0 0 0", mass="0.1", diaginertia="0.002 0.002 0.002")
        # contype 2 / conaffinity 1: the object touches the robot and the ground, not other objects.
        ET.SubElement(body, "geom", name=f"obj{k}", type="mesh", mesh=f"obj{k}_mesh", contype="2", conaffinity="1")
    tree.write(path)


def human_height(d, source: str) -> tuple[float, str]:
    if source == "omomo":
        heights = pickle.loads((HOLOSOMA / "demo_data/height_dict.pkl").read_bytes())
        subject = str(d["segment"]).split("_")[0]
        return float(heights[subject]), f"holosoma height_dict[{subject}]"
    head = float(d["rest"][list(d["bodies"]).index("head"), 2])
    return head * HEAD_TO_HEIGHT, f"rest head height {head:.3f} * {HEAD_TO_HEIGHT:.4f}"


def run(src: Path, dst: Path, retargeter=LiteProRetargeter, setup=None) -> dict:
    """Retarget ``src`` into ``dst``. ``setup(rt, d, human, bodies, step, foot_sticking)`` may configure the
    retargeter before the frame loop and return notes for the output."""
    d = np.load(src)
    source = str(d["source"])
    bodies = [str(b) for b in d["bodies"]]
    fps = float(d["fps"])
    step = max(1, round(fps / SOLVE_FPS))
    pos = d["pos"][::step].astype(np.float64)
    pelvis_quat = d["quat"][0, bodies.index("pelvis")].astype(np.float64)
    T = len(pos)
    height, height_rule = human_height(d, source)
    scale = CFG["robot_height"] / height

    # Objects with a mesh and a pose in every frame take part; the others are only placed.
    n_obj = len(d["obj_names"]) if "obj_names" in d else 0
    obj_pos_src = d["obj_pos"][:, ::step].astype(np.float64) if n_obj else np.zeros((0, T, 3))
    obj_quat_src = d["obj_quat"][:, ::step].astype(np.float64) if n_obj else np.zeros((0, T, 4))
    src_scale = np.ones(n_obj)
    if "obj_scale" in d:
        sc = d["obj_scale"].astype(np.float64)
        src_scale = np.array([np.median(sc[k][d["obj_valid"][k]]) if d["obj_valid"][k].any() else np.median(sc[k]) for k in range(n_obj)])
    objects, skipped = [], {}
    for k in range(n_obj):
        kind = str(d["obj_types"][k])
        mesh = MESHES.get(source, {}).get(kind)
        if mesh is None:
            skipped[str(d["obj_names"][k])] = "no mesh"
        elif not (np.isfinite(obj_pos_src[k]).all() and np.isfinite(obj_quat_src[k]).all()):
            skipped[str(d["obj_names"][k])] = "pose missing in some frames"
        else:
            objects.append({"index": k, "name": str(d["obj_names"][k]), "mesh": mesh, "scale": float(scale * src_scale[k])})
    mode = "objects" if objects else "ground"

    work = dst.parent.parent / "_work" / source / dst.stem
    work.mkdir(parents=True, exist_ok=True)
    if mode == "objects":
        urdf = work / "lite_pro_holosoma.urdf"
        write_scene(objects, work / "lite_pro_holosoma_w_obj.xml")
        object_name = "obj"
    else:
        urdf = ROBOT / "lite_pro_holosoma.urdf"
        object_name = "ground"
    c = constants(object_name, urdf)
    c.DEMO_JOINTS = bodies
    rc = RetargeterConfig(self_collision=SelfCollisionConfig(enable=True, pairs=[tuple(p) for p in CFG["self_collision_pairs"]]))
    t_load = time.perf_counter()
    rt = retargeter(
        task_constants=c, object_urdf_path=None, q_a_init_idx=rc.q_a_init_idx,
        activate_foot_sticking=rc.activate_foot_sticking, activate_obj_non_penetration=rc.activate_obj_non_penetration,
        activate_joint_limits=rc.activate_joint_limits, step_size=rc.step_size,
        penetration_tolerance=rc.penetration_tolerance, foot_sticking_tolerance=rc.foot_sticking_tolerance,
        foot_lock=rc.foot_lock, self_collision=rc.self_collision, w_nominal_tracking_init=rc.w_nominal_tracking_init,
    )
    t_load = time.perf_counter() - t_load
    rt.failures, rt.n_solves = [], 0
    assert rt.nq == 7 + CFG["robot_dof"] + 7 * len(objects)
    t0 = time.perf_counter()

    # holosoma's human preprocessing: lowest toe height to z = 0 (minus a 10 cm mat), then the scale.
    z_min = pos[:, [bodies.index(t) for t in TOES], 2].min()
    if z_min >= MAT_HEIGHT:
        z_min -= MAT_HEIGHT
    human = preprocess_motion_data(pos.copy(), rt, TOES, scale)
    offset = np.array([0.0, 0.0, -scale * z_min])
    assert np.allclose(human, scale * pos + offset)

    # Interaction-mesh points other than the human keypoints.
    q_locked = np.zeros((T, rt.nq))
    if mode == "objects":
        pts_world = np.zeros((T, 0, 3))
        for j, obj in enumerate(objects):
            k = obj["index"]
            _, local = load_object_data(obj["mesh"], smpl_scale=obj["scale"], sample_count=100)
            p = scale * obj_pos_src[k] + offset
            R = Rotation.from_quat(obj_quat_src[k], scalar_first=True).as_matrix()
            pts_world = np.concatenate([pts_world, np.einsum("tij,nj->tni", R, local) + p[:, None]], axis=1)
            a = 7 + CFG["robot_dof"] + 7 * j
            q_locked[:, a:a + 3] = p
            q_locked[:, a + 3:a + 7] = obj_quat_src[k] / np.linalg.norm(obj_quat_src[k], axis=1, keepdims=True)
        obj_pts = list(pts_world)
    else:
        tc = TaskConfig()
        obj_pts = create_ground_points(tc.ground_range, tc.ground_range, tc.ground_size)

    foot_sticking = extract_foot_sticking_sequence_velocity(human, bodies, TOES)
    q_locked[0, :7] = np.r_[human[0, bodies.index("pelvis")], pelvis_quat / np.linalg.norm(pelvis_quat)]
    extra_notes = setup(rt, d, human, bodies, step, foot_sticking) if setup else {}

    # holosoma's retarget_motion loop (world frame).
    mapped = human[:, rt.smplh_mapped_joint_indices]
    q = q_locked[0].copy()
    out, costs = [q], []
    for i in range(T):
        pts = obj_pts[i] if isinstance(obj_pts, list) else obj_pts
        vertices, tets = create_interaction_mesh(np.vstack([mapped[i], pts]))
        adj = get_adjacency_list(tets, len(vertices))
        target = calculate_laplacian_coordinates(vertices, adj)
        q, cost = rt.iterate(
            q_locked=q_locked[i], q_n=q, q_t_last=out[-1], target_laplacian=target, adj_list=adj,
            obj_pts_local=pts, foot_sticking=foot_sticking[i], w_nominal_tracking=rt.w_nominal_tracking_init,
            q_a_nominal=None, init_t=i == 0, n_iter=50 if i == 0 else 10, frame_idx=i,
        )
        out.append(q)
        costs.append(cost)
    qs = np.array(out[1:])
    seconds = time.perf_counter() - t0

    joint_pos = np.zeros((T, len(CFG["mjcf_joints"])))
    for j, name in enumerate(CFG["joints"]):
        joint_pos[:, CFG["mjcf_joints"].index(name)] = qs[:, 7 + j]
    base_quat = qs[:, 3:7] / np.linalg.norm(qs[:, 3:7], axis=1, keepdims=True)
    notes = {
        "mode": mode,
        "human_height": round(height, 4),
        "human_height_rule": height_rule,
        "robot_height": CFG["robot_height"],
        "toe_shift": round(float(z_min), 4),
        "source_fps": fps,
        "frame_step": step,
        "objects_in_solve": [o["name"] for o in objects],
        "objects_skipped": skipped,
        "relaxed_frames_no_self_collision": sorted({f for f, lv, _ in rt.failures if lv == 0}),
        "relaxed_frames_no_collision": sorted({f for f, lv, _ in rt.failures if lv == 1}),
        "failed_frames": sorted({f for f, lv, _ in rt.failures if lv == 2}),
        "failures": rt.failures[:20],
        "qp_solves": rt.n_solves,
        "model_load_s": round(t_load, 3),
    } | extra_notes
    arrays = {
        "fps": fps / step,
        "base_pos": qs[:, :3],
        "base_quat": base_quat,
        "joint_names": np.array(CFG["mjcf_joints"]),
        "joint_pos": joint_pos,
        "world_scale": scale,
        "world_offset": offset,
        "seconds": seconds,
        "device": "cpu",
        "cost": np.array(costs),
        "notes": json.dumps(notes),
    }
    if n_obj:
        arrays |= {
            "obj_pos": scale * obj_pos_src + offset,
            "obj_quat": obj_quat_src,
            "obj_scale": np.repeat((scale * src_scale)[:, None], T, axis=1),
        }
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(".tmp.npz")
    np.savez(tmp, **arrays)
    tmp.rename(dst)
    shutil.rmtree(work, ignore_errors=True)
    return {"segment": dst.stem, "source": source, "frames": T, "seconds": round(seconds, 2),
            "s_per_frame": round(seconds / T, 4), "failed_frames": len(notes["failed_frames"]),
            "relaxed_frames": len(set(notes["relaxed_frames_no_self_collision"]) | set(notes["relaxed_frames_no_collision"])),
            "mode": mode}


if __name__ == "__main__":
    print(json.dumps(run(Path(sys.argv[1]), Path(sys.argv[2]))))
