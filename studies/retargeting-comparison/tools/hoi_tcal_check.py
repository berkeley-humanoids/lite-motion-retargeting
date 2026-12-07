"""Check the HOI-Retarget T-pose hook: corrected SMPL-X rotations times R_C^-1 equal the tcal_inputs rotations.

Usage: hoi_tcal_check.py <segment> ...   (OMOMO segments with a file in tcal_inputs/omomo/)
"""
import os
import sys
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation as R
sys.path.insert(0, str(Path(__file__).parents[1] / "ext" / "hoi_retarget" / "cmp"))
import run_omomo as H
from omomo_npz import source_dict
from hoi_retarget.gmr.utils.smpl import get_smplx_data_offline_fast, load_smplx_data
from hoi_retarget.paths import BODY_MODEL_ROOT

for seg in sys.argv[1:]:
    inp = np.load(Path(os.environ.get("RETARGET_CMP", ".")) / "tcal_inputs" / "omomo" / f"{seg}.npz")
    smplx_data = source_dict(np.load(str(inp["source_path"])))
    body_model, out, _, _ = load_smplx_data(smplx_data, BODY_MODEL_ROOT)
    frames, _, _ = get_smplx_data_offline_fast(smplx_data, body_model, out, tgt_fps=30, object_data=None)
    frames = H.calibrate_tpose(frames, inp)
    worst = 0.0
    for k, b in enumerate(map(str, inp["bodies"])):
        q = R.from_quat(np.array([f[H.BODY_TO_SMPLX[b]][1] for f in frames]), scalar_first=True) * H.R_C.inv()
        n = min(len(q), len(inp["quat"]))
        worst = max(worst, np.degrees((q[:n].inv() * R.from_quat(inp["quat"][:n, k], scalar_first=True)).magnitude()).max())
    palm = np.degrees((R.from_quat(frames[0]["left_palm"][1], scalar_first=True).inv() * R.from_quat(frames[0]["left_wrist"][1], scalar_first=True)).magnitude())
    print(seg, f"largest difference to tcal_inputs {worst:.4f} deg, palm vs wrist {palm:.4f} deg")
