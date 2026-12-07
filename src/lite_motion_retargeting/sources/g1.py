import re
from pathlib import Path
from typing import NamedTuple

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from ..robots import G1_JOINT_NAMES


class G1Clip(NamedTuple):
    fps: int
    base_pos: np.ndarray  # (T, 3) m, world frame
    base_quat: np.ndarray  # (T, 4) wxyz, w >= 0, world frame
    joint_pos: np.ndarray  # (T, 29) rad, in the order of G1_JOINT_NAMES


def load_lafan1(path: Path) -> G1Clip:
    return _clip(path, np.loadtxt(path, delimiter=",", dtype=np.float32), "xyzw", 30)


def load_amass(path: Path) -> G1Clip:
    fps = int(re.fullmatch(r".*_(\d+)_jpos", path.stem).group(1))
    return _clip(path, np.load(path).astype(np.float32), "xyzw", fps)


def load_motiondecode(path: Path) -> G1Clip:
    with path.open() as file:
        header = file.readline().strip().split(",")
    if header[7:] != [f"dof_{name}(rad)" for name in G1_JOINT_NAMES]:
        raise ValueError(f"{path}: the joint columns are not in the G1 order")
    raw = np.loadtxt(path, delimiter=",", skiprows=1, dtype=np.float32, ndmin=2)
    return _clip(path, raw, "wxyz", 120)


def load_kimodo(path: Path) -> G1Clip:
    return _clip(path, np.load(path), "wxyz", 50)


def unpack_kimodo(root: Path) -> None:
    tasks = pq.read_table(root / "meta" / "tasks.parquet").to_pydict()
    groups = {}
    for index, text in zip(tasks["task_index"], tasks["task"], strict=True):
        if text.startswith("perform:"):
            group = re.sub(r"^perform: (a person )?", "", text)
        else:
            group = text.split(":")[0]
        groups[index] = group.replace(" ", "_")
    columns = ["episode_index", "task_index", "frame_index", "observation.state"]
    for shard in sorted((root / "data").glob("**/*.parquet")):
        try:
            table = pq.read_table(shard, columns=columns)
        except pa.ArrowInvalid as error:
            # The last shard of each Kimodo set on the Hub has no footer.
            print(f"Skipped {shard.relative_to(root)}, because pyarrow cannot read it: {error}")
            continue
        episodes = table.column("episode_index").to_numpy()
        task = table.column("task_index").to_numpy()
        frame = table.column("frame_index").to_numpy()
        state = np.asarray(
            table.column("observation.state").combine_chunks().flatten(), dtype=np.float32
        ).reshape(len(table), -1)
        for episode in np.unique(episodes):
            rows = np.flatnonzero(episodes == episode)
            rows = rows[np.argsort(frame[rows])]
            path = root / "episodes" / groups[int(task[rows[0]])] / f"episode_{episode:05d}.npy"
            path.parent.mkdir(parents=True, exist_ok=True)
            # Drop the 29 joint velocities at the end of observation.state.
            np.save(path, state[rows, :36])


def _clip(path: Path, raw: np.ndarray, quat_order: str, fps: int) -> G1Clip:
    columns = 7 + len(G1_JOINT_NAMES)
    if raw.ndim != 2 or raw.shape[1] != columns:
        raise ValueError(f"{path}: expected {columns} columns, got shape {raw.shape}")
    quat = raw[:, 3:7] if quat_order == "wxyz" else raw[:, [6, 3, 4, 5]]
    quat = quat / np.linalg.norm(quat, axis=1, keepdims=True)
    quat[quat[:, 0] < 0] *= -1.0
    return G1Clip(fps, raw[:, 0:3], quat, raw[:, 7:])
