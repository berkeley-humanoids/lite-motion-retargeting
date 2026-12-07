"""Render the T-pose check of one source (front and side, as run now and calibrated) to a PNG, as a check."""
import os
import sys
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from tpose_viz_write import B, BONES, HINGES  # noqa: E402

source, target = sys.argv[1], sys.argv[2]
d = np.load(Path(os.environ.get("RETARGET_CMP", ".")) / "viz" / "tpose" / f"{source}.npz")
fig, axes = plt.subplots(2, 2, figsize=(11, 10))
for col, (label, ends_key, axis_key) in enumerate((("as run now", "before_ends", "before"), ("calibrated", "after_ends", "after"))):
    for row, (u, v, name) in enumerate(((1, 2, "front (y, z)"), (0, 2, "side (x, z)"))):
        ax = axes[row, col]
        for e in d[ends_key]:
            ax.plot(e[:, u], e[:, v], c="tab:blue" if col else "0.6", lw=6, alpha=0.5, solid_capstyle="round")
        h = d["human"]
        for a, b in BONES:
            ax.plot([h[B.index(a), u], h[B.index(b), u]], [h[B.index(a), v], h[B.index(b), v]], c="tab:orange", lw=1.5)
        for j in HINGES:
            c = h[B.index(j.removesuffix("_pitch"))]
            x = d[f"axis_human/{j}"] * 0.1
            ax.plot([c[u] - x[u], c[u] + x[u]], [c[v] - x[v], c[v] + x[v]], c="tab:orange", lw=3)
            c, x = d[f"{axis_key}_anchor/{j}"], d[f"{axis_key}_axis/{j}"] * 0.1
            ax.plot([c[u] - x[u], c[u] + x[u]], [c[v] - x[v], c[v] + x[v]], c="k", lw=2)
        ax.set_aspect("equal"); ax.set_title(f"{source} {label}: {name}"); ax.grid(alpha=0.3)
plt.tight_layout(); plt.savefig(target, dpi=70)
