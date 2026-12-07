import collections
import ctypes
import functools
import hashlib
import os
import subprocess
from pathlib import Path
from typing import NamedTuple

import mujoco
import numpy as np
import trimesh
from scipy.spatial import Delaunay
from scipy.spatial.transform import Rotation

from ... import CACHE_ROOT
from ...robots import lite_joint_speed_limits
from ...sources.human import HUMAN_BODIES
from .robot import (
    CORNER_BODIES,
    CORNER_RADIUS,
    FEET,
    KEYPOINT_BODIES,
    ROTATION_BODIES,
    STICK_BODIES,
    build_model,
    self_collision_pairs,
)

HERE = Path(__file__).resolve().parent
NQA = 41  # base position 3, base quaternion 4, joints 34: NA of meshfast.cpp
GRID_SIZE = 15
# The exact grid has co-spherical points. The jittered grid has one Delaunay tetrahedralization.
GROUND_JOGGLE = np.random.default_rng(0).uniform(-1e-6, 1e-6, (GRID_SIZE * GRID_SIZE, 3))
OBJECT_SAMPLES = 100
OBJECT_SAMPLE_SEED = 42
MAX_SOLVERS = 8


class MeshObject(NamedTuple):
    mesh: Path
    scale: float
    pos: np.ndarray  # (T, 3)
    quat: np.ndarray  # (T, 4) wxyz


class Config(ctypes.Structure):
    _fields_ = [
        ("kp_body", ctypes.POINTER(ctypes.c_int)),
        ("corner_body", ctypes.POINTER(ctypes.c_int)),
        ("stick_body", ctypes.POINTER(ctypes.c_int)),
        ("stick_side", ctypes.POINTER(ctypes.c_int)),
        ("npair", ctypes.c_int),
        ("pairs", ctypes.POINTER(ctypes.c_int)),
        ("qa_lb", ctypes.POINTER(ctypes.c_double)),
        ("qa_ub", ctypes.POINTER(ctypes.c_double)),
        ("qa_vmax", ctypes.POINTER(ctypes.c_double)),
        ("rot_body", ctypes.POINTER(ctypes.c_int)),
        ("geom_coll", ctypes.POINTER(ctypes.c_ubyte)),
        ("geom_ground", ctypes.POINTER(ctypes.c_ubyte)),
        ("geom_obj", ctypes.POINTER(ctypes.c_ubyte)),
        ("w_lap", ctypes.c_double),
        ("w_smooth", ctypes.c_double),
        ("w_height", ctypes.c_double),
        ("step_size", ctypes.c_double),
        ("pen_tol", ctypes.c_double),
        ("stick_tol", ctypes.c_double),
        ("sc_tol", ctypes.c_double),
        ("threshold", ctypes.c_double),
        ("corner_radius", ctypes.c_double),
        ("n_iter_first", ctypes.c_int),
        ("n_iter", ctypes.c_int),
    ]


@functools.cache
def library() -> ctypes.CDLL:
    # The core copies the MjModel of the Python bindings, so it must link the same libmujoco.
    package = Path(mujoco.__file__).parent
    libmujoco = next(package.glob("libmujoco.so.*"))
    command = ["g++", "-O3", "-march=native", "-std=c++17", "-ffp-contract=off", "-shared", "-fPIC",
               str(HERE / "meshfast.cpp"), f"-I{package / 'include'}", f"-L{package}", f"-l:{libmujoco.name}",
               f"-Wl,-rpath,{package}"]
    digest = hashlib.sha256(" ".join(command).encode())
    for source in ("meshfast.cpp", "delaunay.h"):
        digest.update((HERE / source).read_bytes())
    path = CACHE_ROOT / "meshfast" / f"{digest.hexdigest()[:16]}.so"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        partial = path.with_suffix(f".{os.getpid()}.so")
        subprocess.run([*command, "-o", str(partial)], check=True)
        partial.replace(path)
    lib = ctypes.CDLL(str(path))
    lib.mf_new_model.restype = ctypes.c_void_p
    lib.mf_new_model.argtypes = [ctypes.POINTER(Config), ctypes.c_void_p]
    lib.mf_free.argtypes = [ctypes.c_void_p]
    lib.mf_begin.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int] + [ctypes.c_void_p] * 7 + [ctypes.c_double] * 2
    lib.mf_triangulation.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
    lib.mf_fixed_edges.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p]
    lib.mf_run.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int] + [ctypes.c_void_p] * 4
    lib.mf_run.restype = ctypes.c_int
    return lib


def ptr(array: np.ndarray) -> ctypes.c_void_p:
    return array.ctypes.data_as(ctypes.c_void_p)


def ground_points() -> np.ndarray:
    x = np.linspace(-1.0, 1.0, GRID_SIZE)
    y = np.linspace(-1.0, 1.0, GRID_SIZE)
    X, Y = np.meshgrid(x, y)
    return np.stack([X.flatten(), Y.flatten(), np.zeros_like(X.flatten())], axis=1)


def grid_edges() -> np.ndarray:
    idx = np.arange(GRID_SIZE * GRID_SIZE).reshape(GRID_SIZE, GRID_SIZE)
    pairs = [(idx[:, :-1], idx[:, 1:]), (idx[:-1, :], idx[1:, :]), (idx[:-1, :-1], idx[1:, 1:]),
             (idx[:-1, 1:], idx[1:, :-1])]
    edges = np.concatenate([np.stack([a.ravel(), b.ravel()], 1) for a, b in pairs])
    return np.ascontiguousarray(edges.astype(np.int32))


@functools.cache
def object_points(mesh: Path) -> np.ndarray:
    surface = trimesh.load(mesh, force="mesh")
    points, _ = trimesh.sample.sample_surface_even(surface, OBJECT_SAMPLES, seed=OBJECT_SAMPLE_SEED)
    return np.array(points)


def model_arrays(m: mujoco.MjModel) -> dict[str, np.ndarray]:
    names = [m.geom(g).name for g in range(m.ngeom)]
    collides = [(m.geom_contype[g] != 0) or (m.geom_conaffinity[g] != 0) for g in range(m.ngeom)]
    body_geoms = {}
    for g in range(m.ngeom):
        if collides[g]:
            body_geoms.setdefault(m.body(m.geom_bodyid[g]).name, []).append(g)
    pairs = [(a, b) for body_a, body_b in self_collision_pairs()
             for a in body_geoms.get(body_a, []) for b in body_geoms.get(body_b, [])]
    hinges = [j for j in range(m.njnt) if m.jnt_type[j] == mujoco.mjtJoint.mjJNT_HINGE]
    lower = np.concatenate([-1e6 * np.ones(7), m.jnt_range[hinges, 0]])
    upper = np.concatenate([1e6 * np.ones(7), m.jnt_range[hinges, 1]])
    lower[3:7], upper[3:7] = -1.0, 1.0
    speed = lite_joint_speed_limits()
    vmax = np.concatenate([np.full(7, np.inf), [speed[m.joint(j).name] for j in hinges]])
    return {
        "kp_body": np.array([m.body(name).id for name in KEYPOINT_BODIES.values()], np.int32),
        "corner_body": np.array([m.body(name).id for name in CORNER_BODIES], np.int32),
        "stick_body": np.array([m.body(name).id for name in STICK_BODIES], np.int32),
        "stick_side": np.array([0 if name.startswith("left") else 1 for name in STICK_BODIES], np.int32),
        "pairs": np.array(pairs, np.int32).reshape(-1, 2),
        "qa_lb": lower,
        "qa_ub": upper,
        "qa_vmax": vmax,
        "rot_body": np.array([m.body(name).id for name in ROTATION_BODIES + FEET], np.int32),
        "geom_coll": np.array(collides, np.uint8),
        "geom_ground": np.array(["ground" in name for name in names], np.uint8),
        "geom_obj": np.array(["obj" in name for name in names], np.uint8),
    }


SOLVERS: collections.OrderedDict = collections.OrderedDict()  # least recently used first


def solver(objects: tuple[tuple[Path, float], ...]) -> tuple[mujoco.MjModel, int]:
    if objects in SOLVERS:
        SOLVERS.move_to_end(objects)
        return SOLVERS[objects]
    lib = library()
    m = build_model(objects)
    if m.nq != NQA + 7 * len(objects):
        raise RuntimeError(f"the core expects {NQA - 7} robot joints, and the model has {m.nq - 7 - 7 * len(objects)}")
    arrays = model_arrays(m)  # must live until mf_new_model has copied them
    pointers = {k: a.ctypes.data_as(ctypes.POINTER(np.ctypeslib.as_ctypes_type(a.dtype))) for k, a in arrays.items()}
    config = Config(npair=len(arrays["pairs"]), w_lap=10.0, w_smooth=0.2, w_height=100.0, step_size=0.2, pen_tol=1e-3,
                    stick_tol=1e-3, sc_tol=0.02, threshold=0.1, corner_radius=CORNER_RADIUS, n_iter_first=50,
                    n_iter=10, **pointers)
    handle = lib.mf_new_model(ctypes.byref(config), ctypes.c_void_p(m._address))
    if not handle:
        raise RuntimeError("mf_new_model failed")
    SOLVERS[objects] = (m, handle)
    if len(SOLVERS) > MAX_SOLVERS:
        lib.mf_free(SOLVERS.popitem(last=False)[1][1])
    return m, handle


def solve(
    joint_names: tuple[str, ...],
    pos: np.ndarray,
    quat: np.ndarray,
    objects: list[MeshObject],
    feet_planted: np.ndarray,
    scale: float,
    fps: float,
    w_rot: float = 1.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Retarget human poses by the interaction mesh, with rotation goals.

    The robot world is ``scale * source + lift`` along z, where ``lift`` puts the lowest toe of the clip on the floor.
    Returns base_pos (T, 3), base_quat (T, 4) wxyz and joint_pos (T, len(joint_names)) in that world, and lift.
    After the first frame, no joint turns faster than its URDF velocity limit at ``fps`` frames per second.
    """
    T = len(pos)
    if T == 0:
        raise ValueError("no frames")
    if not fps > 0:
        raise ValueError(f"fps must be positive, got {fps}")
    toes = [HUMAN_BODIES.index(f"{side}_toe") for side in ("left", "right")]
    z_min = pos[:, toes, 2].astype(np.float64).min()
    human = pos.astype(np.float64)
    human[:, :, 2] -= z_min
    human = human * scale
    offset = np.array([0.0, 0.0, -scale * z_min])
    if not np.isfinite(human).all():
        raise ValueError("non-finite human positions or scale")
    if not all(np.isfinite(o.pos).all() and np.isfinite(o.quat).all() for o in objects):
        raise ValueError("non-finite object poses")

    lib = library()
    m, handle = solver(tuple((o.mesh, scale * o.scale) for o in objects))
    q_locked = np.zeros((T, m.nq))
    ground = not objects
    if ground:
        fixed = np.ascontiguousarray(ground_points())
    else:
        fixed = np.zeros((T, 0, 3))
        for k, o in enumerate(objects):
            p = scale * o.pos.astype(np.float64) + offset
            quat_object = o.quat.astype(np.float64)
            rotation = Rotation.from_quat(quat_object, scalar_first=True).as_matrix()
            local = object_points(o.mesh) * (scale * o.scale)
            fixed = np.concatenate([fixed, np.einsum("tij,nj->tni", rotation, local) + p[:, None]], axis=1)
            a = NQA + 7 * k
            q_locked[:, a:a + 3] = p
            q_locked[:, a + 3:a + 7] = quat_object / np.linalg.norm(quat_object, axis=1, keepdims=True)
        fixed = np.ascontiguousarray(fixed)
    pelvis = HUMAN_BODIES.index("pelvis")
    pelvis_quat = quat[0, pelvis].astype(np.float64)
    q_locked[0, :7] = np.r_[human[0, pelvis], pelvis_quat / np.linalg.norm(pelvis_quat)]

    zero = mujoco.MjData(m)
    for j in range(m.njnt):
        if m.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE:
            zero.qpos[m.jnt_qposadr[j] + 3] = 1.0
    mujoco.mj_kinematics(m, zero)
    rot_target = np.zeros((T, 6, 3, 3))
    for k, name in enumerate(ROTATION_BODIES + FEET):
        human_rotation = Rotation.from_quat(quat[:, HUMAN_BODIES.index(name)].astype(np.float64), scalar_first=True)
        rot_target[:, k] = human_rotation.as_matrix() @ zero.xmat[m.body(name).id].reshape(3, 3)
    stick = feet_planted.astype(bool)
    swing_height = np.zeros((T, 2))
    for k, toe in enumerate(toes):
        z = human[:, toe, 2]
        floor = np.median(z[stick[:, k]]) if stick[:, k].any() else np.percentile(z, 5)
        swing_height[:, k] = np.maximum(z - floor, 0.0)

    keypoints = np.ascontiguousarray(human[:, [HUMAN_BODIES.index(name) for name in KEYPOINT_BODIES]])
    out_q = np.zeros((T, m.nq))
    lib.mf_begin(handle, T, fixed.shape[-2], ptr(q_locked), ptr(keypoints), ptr(np.ascontiguousarray(stick, np.uint8)),
                 ptr(np.ascontiguousarray(~stick, np.uint8)), ptr(swing_height), ptr(rot_target),
                 ptr(fixed) if ground else None, w_rot, 1.0 / fps)
    if ground:
        lib.mf_triangulation(handle, ptr(np.ascontiguousarray(fixed + GROUND_JOGGLE)))
        edges = grid_edges()
        lib.mf_fixed_edges(handle, len(edges), ptr(edges))
    f = 0
    while f < T:
        failed = lib.mf_run(handle, f, T, None, None, None if ground else ptr(fixed[f:]), ptr(out_q))
        if failed < 0:
            break
        # An exact degeneracy in delaunay.h: qhull on the jittered points instead.
        points = fixed + GROUND_JOGGLE if ground else fixed[failed]
        tets = np.ascontiguousarray(Delaunay(np.vstack([keypoints[failed], points])).simplices.astype(np.int32))
        lib.mf_run(handle, failed, failed + 1, ptr(np.array([0, len(tets)], np.int32)), ptr(tets),
                   None if ground else ptr(fixed[failed:]), ptr(out_q))
        f = failed + 1

    joint_pos = np.zeros((T, len(joint_names)))
    hinges = [j for j in range(m.njnt) if m.jnt_type[j] == mujoco.mjtJoint.mjJNT_HINGE]
    for k, j in enumerate(hinges):
        joint_pos[:, joint_names.index(m.joint(j).name)] = out_q[:, 7 + k]
    base_quat = out_q[:, 3:7] / np.linalg.norm(out_q[:, 3:7], axis=1, keepdims=True)
    return out_q[:, :3], base_quat, joint_pos, float(offset[2])
