import sys

import numpy as np
from scipy.spatial.transform import Rotation

for seg in sys.argv[1:]:
    out = np.load(f"val_out/{seg}.npz")
    inp = np.load(f"val_in/{seg}.npz")
    s, off = float(out["world_scale"]), out["world_offset"]
    hp = inp["pos"][:, 0].astype(np.float64)
    rp = out["base_pos"].astype(np.float64)
    q = out["base_quat"].astype(np.float64)
    yaw = Rotation.from_quat(q[:, [1, 2, 3, 0]]).as_euler("ZYX")[:, 0]
    for label, scale in (("world_scale", s), ("scale 1", 1.0)):
        d = rp[:, :2] - (scale * hp[:, :2] + off[:2])
        c, sn = np.cos(-yaw), np.sin(-yaw)
        local = np.stack([c * d[:, 0] - sn * d[:, 1], sn * d[:, 0] + c * d[:, 1]], 1)
        print(f"{seg} {label}: offset in robot heading frame mean {np.round(local.mean(0) * 1000, 1)} mm, std {np.round(local.std(0) * 1000, 1)} mm; human pelvis xy travel {np.ptp(hp[:, :2], axis=0).round(2)} m")
    print("   world_offset", off.round(4), "scale", round(s, 4))
