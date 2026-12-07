"""Where the fast near-floor foot samples fall: robot sole height vs scaled human toe height, and contact span position."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import score as S

robot = S.Robot()
m = robot.model
method, source = sys.argv[1], sys.argv[2]
rows = []
for seg in sys.argv[3:]:
    out = np.load(f"{S.ROOT}/outputs/{method}/{source}/{seg}.npz")
    inp = np.load(f"{S.ROOT}/inputs/{source}/{seg}.npz")
    fps = float(out["fps"])
    x = S.resample(fps, len(out["base_pos"]))
    bp, bq = S.lerp(out["base_pos"].astype(float), x), S.slerp(out["base_quat"].astype(float), x)
    col = {str(n): i for i, n in enumerate(out["joint_names"])}
    J = S.lerp(out["joint_pos"].astype(float), x)
    hx = x * float(inp["fps"]) / fps
    human = S.lerp(inp["pos"].astype(float), hx)
    for side in ("left", "right"):
        geoms = robot.feet[f"{side}_foot"]
        body = m.body(f"{side}_foot").id
        low, fp, fr = [], [], []
        for t in range(len(x)):
            q = np.zeros(m.nq); q[:3], q[3:7] = bp[t], bq[t]
            for n, a in zip(robot.joint_names, robot.addr):
                if n in col:
                    q[a] = J[t, col[n]]
            a, b = robot.segments(q)
            pts = np.concatenate([a[geoms], b[geoms]]); rad = np.concatenate([robot.radius[geoms]] * 2)
            k = np.argmin(pts[:, 2] - rad)
            low.append(pts[k] - [0, 0, rad[k]]); fp.append(robot.data.xpos[body].copy()); fr.append(robot.data.xmat[body].reshape(3, 3).copy())
        low, fp, fr = map(np.array, (low, fp, fr))
        local = np.einsum("tji,tj->ti", fr[:-1], low[:-1] - fp[:-1])
        moved = fp[1:] + np.einsum("tij,tj->ti", fr[1:], local)
        speed = np.linalg.norm(moved[:, :2] - low[:-1, :2], axis=1) * S.RATE * 100
        level = np.percentile(low[:, 2], 5)
        near = (low[1:, 2] < level + 0.01) & (low[:-1, 2] < level + 0.01)
        toe = human[1:, S.HUMAN_BODIES.index(f"{side}_toe"), 2] * float(inp["room_scale"])
        foot_speed = np.linalg.norm(np.diff(fp[:, :2], axis=0), axis=1) * S.RATE * 100
        human_speed = np.linalg.norm(np.diff(human[:, S.HUMAN_BODIES.index(f"{side}_toe"), :2], axis=0), axis=1) * S.RATE * 100 * float(inp["room_scale"])
        fast = near & (speed > 100)
        rows.append((seg, side, int(near.sum()), int(fast.sum()), np.median(toe[fast]) * 100 if fast.any() else np.nan,
                     np.median(toe[near & ~fast]) * 100, np.median(foot_speed[fast]) if fast.any() else np.nan,
                     np.median(human_speed[fast]) if fast.any() else np.nan))
print("segment side near fast | human toe height cm (fast, slow) | robot foot speed, human toe speed cm/s at fast samples")
for r in rows:
    print(r[0], r[1], r[2], r[3], "| %.1f %.1f | %.0f %.0f" % r[4:])
