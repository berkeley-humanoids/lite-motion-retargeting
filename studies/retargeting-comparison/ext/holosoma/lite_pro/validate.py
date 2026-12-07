"""Check outputs against the spec: NaN, joint limits, sole height while the human stands, pelvis lag, seconds.

Usage: validate.py <output.npz>...
"""

import json
import os
import sys
from pathlib import Path

import mujoco
import numpy as np

HERE = Path(__file__).resolve().parent
CFG = json.loads((HERE / "robot/config.json").read_text())
ROOT = Path(os.environ.get("RETARGET_CMP", "."))
LIMITS = mujoco.MjModel.from_xml_path(str(Path(os.environ["LITE_PRO_DIR"]) / "mjcf" / "lite_pro.xml"))


def check(path: Path) -> dict:
    out = np.load(path)
    inp = np.load(ROOT / "inputs" / path.parent.name / path.name)
    notes = json.loads(str(out["notes"]))
    m = mujoco.MjModel.from_xml_path(CFG["xml"])
    d = mujoco.MjData(m)
    names = [str(n) for n in out["joint_names"]]
    T = len(out["base_pos"])
    arrays = [out[k] for k in ("base_pos", "base_quat", "joint_pos")]
    nan = any(not np.isfinite(a).all() for a in arrays)

    lo = np.array([LIMITS.joint(n).range[0] for n in names])
    hi = np.array([LIMITS.joint(n).range[1] for n in names])
    q = out["joint_pos"]
    over = np.maximum(lo - q, q - hi).max()

    # Lowest point of the foot capsules per frame.
    feet = [m.body(f"{s}_foot").id for s in ("left", "right")]
    sole = [g for g in range(m.ngeom) if m.geom_bodyid[g] in feet and m.geom_type[g] == mujoco.mjtGeom.mjGEOM_CAPSULE]
    adr = [m.jnt_qposadr[m.joint(n).id] for n in CFG["joints"]]
    sole_z = np.zeros(T)
    for t in range(T):
        d.qpos[:3], d.qpos[3:7] = out["base_pos"][t], out["base_quat"][t]
        d.qpos[adr] = q[t, [names.index(n) for n in CFG["joints"]]]
        mujoco.mj_kinematics(m, d)
        ends = []
        for g in sole:
            axis = d.geom_xmat[g].reshape(3, 3)[:, 2] * m.geom_size[g][1]
            ends += [d.geom_xpos[g][2] - abs(axis[2]) - m.geom_size[g][0]]
        sole_z[t] = min(ends)

    # Human stands: pelvis above 75 % of its rest height and one toe within 5 cm of its rest height.
    bodies = [str(b) for b in inp["bodies"]]
    step = notes["frame_step"]
    hp = inp["pos"][::step][:T]
    rest = inp["rest"]
    pel = bodies.index("pelvis")
    toes = [bodies.index("left_toe"), bodies.index("right_toe")]
    stand = (hp[:, pel, 2] > 0.75 * rest[pel, 2]) & ((hp[:, toes, 2] - rest[toes, 2]).min(axis=1) < 0.05)
    sz = sole_z[stand]

    # Lag of the robot pelvis height against the scaled human pelvis height.
    a = out["base_pos"][:, 2] - out["base_pos"][:, 2].mean()
    b = hp[:, pel, 2] - hp[:, pel, 2].mean()
    lags = range(-15, 16)
    corr = [np.dot(a[max(0, k):T + min(0, k)], b[max(0, -k):T - max(0, k)]) for k in lags]
    lag = list(lags)[int(np.argmax(corr))]
    r = np.corrcoef(a, b)[0, 1] if a.std() > 0 and b.std() > 0 else float("nan")

    # Same for the pelvis path in x, y, z (robot base against the scaled human pelvis).
    A = out["base_pos"] - out["base_pos"].mean(0)
    Bp = hp[:, pel] - hp[:, pel].mean(0)
    corr3 = [np.sum(A[max(0, k):T + min(0, k)] * Bp[max(0, -k):T - max(0, k)]) for k in lags]
    lag3 = list(lags)[int(np.argmax(corr3))]

    return {
        "segment": path.stem[:40],
        "T": T,
        "fps": float(out["fps"]),
        "nan": nan,
        "limit_excess_rad": round(float(over), 5),
        "stand_frames": int(stand.sum()),
        "sole_z_stand_p5_p50_p95_cm": [round(float(np.percentile(sz, p)) * 100, 2) for p in (5, 50, 95)] if len(sz) else None,
        "sole_z_min_cm": round(float(sole_z.min()) * 100, 2),
        "pelvis_lag": lag,
        "pelvis_r": round(float(r), 3),
        "pelvis_xyz_lag": lag3,
        "seconds": round(float(out["seconds"]), 1),
        "s_per_frame": round(float(out["seconds"]) / T, 3),
        "failed_frames": len(notes["failed_frames"]),
        "scale": round(float(out["world_scale"]), 4),
        "mode": notes["mode"],
    }


if __name__ == "__main__":
    for p in sys.argv[1:]:
        print(json.dumps(check(Path(p))))
