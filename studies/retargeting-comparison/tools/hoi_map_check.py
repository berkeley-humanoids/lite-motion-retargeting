"""Match each comparison body to an SMPL-X joint by position, and compare the rotations (HOI-Retarget env).

Usage: hoi_map_check.py <inputs/omomo/<segment>.npz>
"""
import sys
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation as R
sys.path.insert(0, str(Path(__file__).parents[1] / "ext" / "hoi_retarget" / "cmp"))
from omomo_npz import source_dict
from hoi_retarget.gmr.utils.smpl import get_smplx_data_offline_fast, load_smplx_data
from hoi_retarget.paths import BODY_MODEL_ROOT

inp = np.load(sys.argv[1])
smplx_data = source_dict(np.load(str(inp["source_path"])))
body_model, out, _, obj = load_smplx_data(smplx_data, BODY_MODEL_ROOT)
frames, fps, _ = get_smplx_data_offline_fast(smplx_data, body_model, out, tgt_fps=30, object_data=None)
names = list(frames[0])
for k, b in enumerate(inp["bodies"]):
    pos = np.array([frames[t][n][0] for t in (0, 50) for n in names]).reshape(2, len(names), 3)
    err = np.linalg.norm(pos - inp["pos"][[0, 50], k][:, None], axis=-1).max(axis=0)
    j = names[int(np.argmin(err))]
    q = np.array([frames[t][j][1] for t in range(len(frames))])
    n = min(len(q), len(inp["quat"]))
    ang = np.degrees((R.from_quat(q[:n], scalar_first=True).inv() * R.from_quat(inp["quat"][:n, k], scalar_first=True)).magnitude())
    print(f"{str(b):15s} -> {j:15s} pos err {err.min()*100:.3f} cm, rot diff max {ang.max():.3f} deg")

R_C = R.from_matrix([[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
k = list(inp["bodies"]).index("left_elbow")
q = np.array([f["left_elbow"][1] for f in frames])[: len(inp["quat"])]
off = R.from_quat(inp["quat"][: len(q), k], scalar_first=True).inv() * R.from_quat(q, scalar_first=True)
print("q_ours^-1 q_smplx vs R_C: max", np.degrees((off * R_C.inv()).magnitude()).max(), "vs R_C^-1: max", np.degrees((off * R_C).magnitude()).max())
