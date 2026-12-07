"""Pool the scored foot-slide samples (contact within 1 cm of the sole level) and split the fast ones
by what the human toe does at that moment: planted (toe speed < 20 cm/s) or moving (swing)."""
import sys
from pathlib import Path

import numpy as np
sys.path.insert(0, str(Path(__file__).parent))
import score as S

robot = S.Robot()
m = robot.model
method, source, n = sys.argv[1], sys.argv[2], int(sys.argv[3])
names = sorted(p.stem for p in Path(f"{S.ROOT}/outputs/{method}/{source}").glob("*.npz"))
rng = np.random.default_rng(0)
names = sorted(rng.choice(names, min(n, len(names)), replace=False))
all_s, all_h = [], []
for seg in names:
    out = np.load(f"{S.ROOT}/outputs/{method}/{source}/{seg}.npz")
    inp = np.load(f"{S.ROOT}/inputs/{source}/{seg}.npz")
    fps = float(out["fps"])
    x = S.resample(fps, len(out["base_pos"]))
    bp, bq = S.lerp(out["base_pos"].astype(float), x), S.slerp(out["base_quat"].astype(float), x)
    col = {str(k): i for i, k in enumerate(out["joint_names"])}
    J = S.lerp(out["joint_pos"].astype(float), x)
    human = S.lerp(inp["pos"].astype(float), np.minimum(x * float(inp["fps"]) / fps, len(inp["pos"]) - 1))
    lows, fps_, frs = {}, {}, {}
    for side in ("left", "right"):
        lows[side], fps_[side], frs[side] = [], [], []
    for t in range(len(x)):
        q = np.zeros(m.nq); q[:3], q[3:7] = bp[t], bq[t]
        for k, a in zip(robot.joint_names, robot.addr):
            if k in col:
                q[a] = J[t, col[k]]
        a, b = robot.segments(q)
        for side in ("left", "right"):
            geoms = robot.feet[f"{side}_foot"]
            body = m.body(f"{side}_foot").id
            pts = np.concatenate([a[geoms], b[geoms]]); rad = np.concatenate([robot.radius[geoms]] * 2)
            k = np.argmin(pts[:, 2] - rad)
            lows[side].append(pts[k] - [0, 0, rad[k]]); fps_[side].append(robot.data.xpos[body].copy()); frs[side].append(robot.data.xmat[body].reshape(3, 3).copy())
    level = np.percentile(np.minimum(np.array(lows["left"])[:, 2], np.array(lows["right"])[:, 2]), 5)
    for side in ("left", "right"):
        low, fp, fr = map(np.array, (lows[side], fps_[side], frs[side]))
        local = np.einsum("tji,tj->ti", fr[:-1], low[:-1] - fp[:-1])
        moved = fp[1:] + np.einsum("tij,tj->ti", fr[1:], local)
        speed = np.linalg.norm(moved[:, :2] - low[:-1, :2], axis=1) * S.RATE * 100
        contact = (low[1:, 2] < level + S.CONTACT) & (low[:-1, 2] < level + S.CONTACT)
        toe = human[:, S.HUMAN_BODIES.index(f"{side}_toe"), :2] * float(inp["room_scale"])
        hspeed = np.linalg.norm(np.diff(toe, axis=0), axis=1) * S.RATE * 100
        all_s.append(speed[contact]); all_h.append(hspeed[contact])
s, h = np.concatenate(all_s), np.concatenate(all_h)
fast = s > 20
print(f"{method:10s} {source:10s} {len(names)} segs: contact samples {len(s)}, slide p95 {np.percentile(s, 95):.0f} cm/s, "
      f"fast (>20 cm/s) {fast.mean():.1%}; of the fast ones, human toe moving (>20 cm/s) {np.mean(h[fast] > 20):.0%}, "
      f"human toe planted {np.mean(h[fast] < 20):.0%}; fast while human planted = {np.mean(fast & (h < 20)):.1%} of contact samples")
