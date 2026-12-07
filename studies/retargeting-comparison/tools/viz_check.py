"""Render one frame of a showcase segment per method from viz/data, as a check of the drawn geometry."""
import os
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.spatial.transform import Rotation

ROOT = Path(os.environ.get("RETARGET_CMP", ".")) / "viz"
name, frame, target = sys.argv[1], int(sys.argv[2]), sys.argv[3]
d = np.load(ROOT / "data" / f"{name}.npz")
methods = [str(m) for m in d["methods"]]
flag_colors = {0: "0.6", 1: "orange", 2: "gold", 3: "red", 4: "green"}
fig, axes = plt.subplots(1, len(methods) + 1, figsize=(4 * (len(methods) + 1), 4.5), subplot_kw={"projection": "3d"})
bodies = [str(b) for b in d["human_bodies"]]


def objects(ax, prefix):
    if "obj_types" not in d:
        return
    for k, kind in enumerate(map(str, d["obj_types"])):
        f = ROOT / "data" / "meshes" / f"{d['source']}__{kind}.npz"
        if not f.exists():
            continue
        v = np.load(f)["vertices"][::40]
        p, q, s = d[f"{prefix}obj_pos"][k, frame], d[f"{prefix}obj_quat"][k, frame], d[f"{prefix}obj_scale"][k, frame]
        if not np.isfinite(p).all() or s < 1e-3:
            continue
        w = Rotation.from_quat(q[[1, 2, 3, 0]]).apply(v * s) + p
        ax.scatter(*w.T, s=0.3, c="steelblue", alpha=0.3)


ax = axes[0]
h = d["human/pos"][frame]
for a, b in (("pelvis", "left_hip"), ("left_hip", "left_knee"), ("left_knee", "left_foot"), ("left_foot", "left_toe"), ("pelvis", "right_hip"),
             ("right_hip", "right_knee"), ("right_knee", "right_foot"), ("right_foot", "right_toe"), ("pelvis", "waist"), ("waist", "chest"),
             ("chest", "neck"), ("neck", "head"), ("chest", "left_shoulder"), ("left_shoulder", "left_elbow"), ("left_elbow", "left_hand"),
             ("chest", "right_shoulder"), ("right_shoulder", "right_elbow"), ("right_elbow", "right_hand")):
    ax.plot(*np.stack([h[bodies.index(a)], h[bodies.index(b)]]).T, c="k")
objects(ax, "human/")
ax.set_title("human")
center = h[bodies.index("pelvis")]
for ax, m in zip(axes[1:], methods):
    a, b, flags = d[f"{m}/ends_a"][frame], d[f"{m}/ends_b"][frame], d[f"{m}/flags"][frame]
    for g in range(len(a)):
        ax.plot(*np.stack([a[g], b[g]]).T, c=flag_colors[int(flags[g])], lw=4)
    objects(ax, f"{m}/")
    ax.set_title(f"{m}: floor {d[f'{m}/floor'][frame]:.1f} self {d[f'{m}/self'][frame]:.1f}")
for ax in axes:
    c = ax.lines[0].get_data_3d()
    mid = np.array([np.mean(c[0]), np.mean(c[1]), 0.6])
    ax.set_xlim(mid[0] - 0.8, mid[0] + 0.8); ax.set_ylim(mid[1] - 0.8, mid[1] + 0.8); ax.set_zlim(-0.3, 1.5)
    xx, yy = np.meshgrid(np.linspace(mid[0] - 0.8, mid[0] + 0.8, 2), np.linspace(mid[1] - 0.8, mid[1] + 0.8, 2))
    ax.plot_surface(xx, yy, np.zeros_like(xx), alpha=0.15, color="tan")
    ax.view_init(elev=12, azim=-60)
plt.tight_layout()
plt.savefig(target, dpi=70)
