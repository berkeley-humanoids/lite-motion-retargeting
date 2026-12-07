"""Which geom is lowest when a method goes under the floor, for a few segments."""
import sys
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import score as S

robot = S.Robot()
m = robot.model
names = [m.geom(g).name or m.body(m.geom_bodyid[g]).name for g in robot.geoms]
method, source = sys.argv[1], sys.argv[2]
for seg in sys.argv[3:]:
    out = np.load(f"{S.ROOT}/outputs/{method}/{source}/{seg}.npz")
    fps = float(out["fps"])
    x = S.resample(fps, len(out["base_pos"]))
    bp, bq = S.lerp(out["base_pos"].astype(float), x), S.slerp(out["base_quat"].astype(float), x)
    col = {str(n): i for i, n in enumerate(out["joint_names"])}
    J = S.lerp(out["joint_pos"].astype(float), x)
    low, which = [], []
    for t in range(len(x)):
        q = np.zeros(m.nq); q[:3], q[3:7] = bp[t], bq[t]
        for n, a in zip(robot.joint_names, robot.addr):
            if n in col:
                q[a] = J[t, col[n]]
        a, b = robot.segments(q)
        z = np.minimum(a[:, 2], b[:, 2]) - robot.radius
        k = int(np.argmin(z)); low.append(z[k]); which.append(names[k])
    low = np.array(low) * 100
    bad = low < -1
    print(seg, f"frames {len(low)} under1cm {bad.mean():.3f} min {low.min():.1f} cm p50 {np.median(low):.2f}",
          Counter(np.array(which)[bad]).most_common(3), "base z p50 %.3f" % np.median(bp[:, 2]))
