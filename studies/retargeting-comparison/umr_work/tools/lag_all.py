"""Sub-frame lag of the robot pelvis height against the human pelvis height, over all segments.

Usage: lag_all.py <inputs/omomo> <outputs/umr/omomo>
"""

import sys
from pathlib import Path

import numpy as np


def xcorr(a, b, lags):
    return np.array([np.corrcoef(a[max(l, 0):len(a) + min(l, 0)], b[max(-l, 0):len(b) - max(l, 0)])[0, 1] for l in lags])


def peak(a, b):
    lags = np.arange(-3, 4)
    c = xcorr(a, b, lags)
    i = int(np.argmax(c))
    if i in (0, len(c) - 1):
        return float(lags[i])
    y0, y1, y2 = c[i - 1], c[i], c[i + 1]
    return float(lags[i] + 0.5 * (y0 - y2) / (y0 - 2 * y1 + y2))


inp_dir, out_dir = Path(sys.argv[1]), Path(sys.argv[2])
rows = []
for path in sorted(out_dir.glob("*.npz")):
    h = np.load(inp_dir / path.name)["pos"][:, 0, 2].astype(np.float64)
    r = np.load(path)["base_pos"][:, 2].astype(np.float64)
    rows.append((np.ptp(h), peak(r, h), peak(np.diff(r), np.diff(h))))
rows = np.array(rows)
for label, mask in (("all", rows[:, 0] >= 0), ("human pelvis z range > 0.1 m", rows[:, 0] > 0.1)):
    sel = rows[mask]
    print(f"{label}: {len(sel)} segments; position lag median {np.median(sel[:, 1]):+.2f} frames, mean {sel[:, 1].mean():+.2f}; "
          f"velocity lag median {np.median(sel[:, 2]):+.2f}, mean {sel[:, 2].mean():+.2f}, |lag| < 0.5 in {np.mean(abs(sel[:, 2]) < 0.5) * 100:.0f}%")
