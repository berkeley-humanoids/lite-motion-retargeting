"""Rewrite obj_scale of finished HOI-Retarget outputs as run_omomo.convert now writes it (median source scale x g)."""
import json
import os
import pathlib
import sys

import numpy as np

out_root, in_root = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2])
n = 0
for f in sorted((out_root / "omomo").glob("*.npz")):
    o = dict(np.load(f))
    inp = np.load(in_root / "omomo" / f.name)
    g = json.loads(str(o["notes"]))["object_geom_scale"]
    new = np.repeat(g * np.median(inp["obj_scale"].astype(np.float64), axis=1, keepdims=True), len(o["joint_pos"]), axis=1)
    if o["obj_scale"].shape == new.shape and np.allclose(o["obj_scale"], new):
        continue
    o["obj_scale"] = new
    tmp = f.with_suffix(".tmp.npz")
    np.savez(tmp, **o)
    os.replace(tmp, f)
    n += 1
print("rewrote", n)
