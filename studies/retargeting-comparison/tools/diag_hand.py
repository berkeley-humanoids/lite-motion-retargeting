"""During holds: signed distance along the robot hand capsule axis (wrist end to tip), and the wrist position error."""
import sys
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).parent))
import score as S

robot = S.Robot()
m = robot.model
method, source, step = sys.argv[1], sys.argv[2], int(sys.argv[3])
rows, angle = [], []
for f in sorted(Path(f"{S.ROOT}/outputs/{method}/{source}").glob("*.npz"))[::step]:
    out, inp = np.load(f), dict(np.load(f"{S.ROOT}/inputs/{source}/{f.name}"))
    fps = float(out["fps"])
    x = S.resample(fps, len(out["base_pos"]))
    hold = S.holds(inp, x * float(inp["fps"]) / fps)
    bp, bq = S.lerp(out["base_pos"].astype(float), x), S.slerp(out["base_quat"].astype(float), x)
    col = {str(n): i for i, n in enumerate(out["joint_names"])}
    J = S.lerp(out["joint_pos"].astype(float), x)
    ox = np.clip(np.round(x).astype(int), 0, out["obj_pos"].shape[1] - 1)
    for h, name in enumerate(S.HAND_OFFSETS):
        g = robot.hand[name][0]
        body = m.body(name).id
        for k in range(len(inp["obj_names"])):
            kind = str(inp["obj_types"][k])
            t_idx = np.flatnonzero(hold[k, : len(x), h])
            if kind not in S.MESHES[source] or len(t_idx) == 0:
                continue
            t_idx = t_idx[:: 3]
            pts, rots = [], []
            for t in t_idx:
                q = np.zeros(m.nq); q[:3], q[3:7] = bp[t], bq[t]
                for n, a in zip(robot.joint_names, robot.addr):
                    if n in col:
                        q[a] = J[t, col[n]]
                a, b = robot.segments(q)
                base = robot.data.xpos[body]
                # order the axis ends: wrist end first
                e0, e1 = (a[g], b[g]) if np.linalg.norm(a[g] - base) < np.linalg.norm(b[g] - base) else (b[g], a[g])
                pts.append(e0[None] + (e1 - e0)[None] * np.linspace(0, 1, 5)[:, None])
                rots.append(robot.data.xmat[body].reshape(3, 3).copy())
            pts = np.array(pts)
            p, qo, s = out["obj_pos"][k, ox[t_idx]], out["obj_quat"][k, ox[t_idx]], out["obj_scale"][k, ox[t_idx]]
            ok = np.isfinite(p).all(1) & (s > 1e-3)
            if not ok.any():
                continue
            qn = np.nan_to_num(qo) + [1e-9, 0, 0, 0]
            d = S.object_distance(source, kind, np.nan_to_num(p), qn / np.linalg.norm(qn, axis=1, keepdims=True), np.maximum(s, 1e-3), pts) - robot.radius[g]
            rows.append(d[ok] * 100)
            # hand rotation error against the human hand (rest-normalized quat vs robot hand rotation from zero pose)
            hb = S.HUMAN_BODIES.index(name)
            hq = inp["quat"][np.clip(np.round(x[t_idx] * float(inp["fps"]) / fps).astype(int), 0, len(inp["quat"]) - 1), hb]
            hr = Rotation.from_quat(hq[:, [1, 2, 3, 0]])
            rr = Rotation.from_matrix(np.array(rots))
            angle.append(np.degrees((hr.inv() * rr).magnitude())[ok])
d = np.concatenate(rows)
a = np.concatenate(angle)
print(method, source, "samples", len(d))
print("signed cm along the capsule axis, wrist end to tip: median", np.round(np.median(d, 0), 1), " share > 1 cm inside", np.round((d < -1).mean(0), 2))
print("hand rotation vs human (deg): p50 %.0f p90 %.0f" % tuple(np.percentile(a, [50, 90])))
inside = d.min(1) < -1
print("rotation error when inside > 1 cm: p50 %.0f, when not: p50 %.0f" % (np.median(a[inside]), np.median(a[~inside])))
