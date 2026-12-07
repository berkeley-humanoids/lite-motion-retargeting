import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from ...kinematics import quat_mul, resample_motion
from ...store import FPS

# Rad about z, from the UMR world to the IK world. For LAFAN1, lafan_to_smplx maps the BVH axes
# to (x, -z, y), and sources/bvh.py maps them to (z, x, y).
UMR_TURNS: dict[str, float] = {"lafan1bvh": np.pi / 2, "amassx": 0.0}


def umr_path(folder: Path, key: str) -> Path:
    return folder / f"{key}_{folder.name}.npz"


def read_umr(
    path: Path, joint_names: tuple[str, ...], ref_pos: np.ndarray, ref_quat: np.ndarray, turn: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    data = np.load(path, allow_pickle=True)
    qpos = data["qpos"].astype(np.float64)
    names = [str(name) for name in data["robot_joint_names"]]
    columns = [7 + names.index(name) for name in joint_names]
    base_pos, base_quat, joint_pos = resample_motion(
        qpos[:, :3], qpos[:, 3:7], qpos[:, columns], round(float(data["fps"][0])), FPS
    )
    # A fitted turn would hide a heading error, and a shift per frame would hide a drift.
    pos = Rotation.from_euler("z", turn).apply(base_pos)
    quat = quat_mul(np.array([np.cos(turn / 2), 0.0, 0.0, np.sin(turn / 2)]), base_quat)
    n = min(len(pos), len(ref_pos))
    pos[:, :2] += (ref_pos[:n, :2] - pos[:n, :2]).mean(axis=0)
    heading = np.degrees(np.angle(np.median(np.exp(1j * (_yaw(quat[:n]) - _yaw(ref_quat[:n]))))))
    return pos, quat, joint_pos, float(heading)


def umr_model(folder: Path) -> str | None:
    manifest = folder / "manifest.json"
    return json.loads(manifest.read_text())["robot_model"] if manifest.exists() else None


def _yaw(quat: np.ndarray) -> np.ndarray:
    return Rotation.from_quat(quat[:, [1, 2, 3, 0]]).as_euler("ZYX")[:, 0]
