import sys

import numpy as np

for seg in sys.argv[1:]:
    out = np.load(f"val_out/{seg}.npz")
    inp = np.load(f"val_in/{seg}.npz")
    r = out["base_pos"][:, 2].astype(np.float64)
    h = inp["pos"][:, 0, 2].astype(np.float64)
    print(seg, "robot z range %.3f m, human z range %.3f m" % (np.ptp(r), np.ptp(h)))
    rs = []
    for lag in range(-4, 5):
        a = r[max(lag, 0):len(r) + min(lag, 0)]
        b = h[max(-lag, 0):len(h) - max(lag, 0)]
        rs.append(np.corrcoef(a, b)[0, 1])
    print("  corr at lag -4..4 (robot later = +):", np.round(rs, 4))
    # velocity correlation, more sensitive to timing
    rv, hv = np.diff(r), np.diff(h)
    vs = []
    for lag in range(-4, 5):
        a = rv[max(lag, 0):len(rv) + min(lag, 0)]
        b = hv[max(-lag, 0):len(hv) - max(lag, 0)]
        vs.append(np.corrcoef(a, b)[0, 1])
    print("  velocity corr at lag -4..4:", np.round(vs, 4))
