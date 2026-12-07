"""End-effector rotation error and swing-foot drag of retargeted motions (the scorer has neither).

Run: envs/score/bin/python tools/eval_ee.py <list.txt> <method> [<method> ...] [--workers N] > eval_ee.json

Per method, pooled over the listed segments, at the output rate:
* rotation error (deg) of the hands, the head, the chest and the feet against the calibrated human
  rotation times the Lite link rotation in the zero pose (tcal_inputs; the goal of our IK);
  feet only on frames where the human toe moves (> 1 cm per frame at 30 Hz, holosoma's rule);
* swing drag: of the frames where the scaled human toe is > 3 cm above its planted height, the share
  where the robot's lowest sole point of that foot is < 1 cm above the floor.
"""
import json
import sys
from multiprocessing import Pool
from pathlib import Path

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).parent))
import score as S  # noqa: E402

ROOT = S.ROOT
LINKS = ("left_hand", "right_hand", "head", "chest", "left_foot", "right_foot")


ROBOT = None


def segment(job):
    """Return the rotation errors per link and the (drag, swing) frame counts of one method on one segment."""
    global ROBOT
    method, line = job
    if ROBOT is None:
        ROBOT = S.Robot()
    robot = ROBOT
    m = robot.model
    zero = mujoco.MjData(m)
    zero.qpos[3] = 1.0
    mujoco.mj_kinematics(m, zero)
    ids = {b: m.body(b).id for b in LINKS}
    rest = {b: zero.xmat[ids[b]].reshape(3, 3) for b in LINKS}
    err = {b: [] for b in LINKS}
    drag, swing = 0, 0
    source, seg = line.split("/")
    f = ROOT / "outputs" / method / source / f"{seg}.npz"
    if not f.exists():
        return method, err, drag, swing
    out = np.load(f)
    inp = np.load(ROOT / "tcal_inputs" / source / f"{seg}.npz")
    bodies = [str(b) for b in inp["bodies"]]
    fps = float(out["fps"])
    n = len(out["base_pos"])
    k = np.minimum(np.round(np.arange(n) * float(inp["fps"]) / fps).astype(int), len(inp["pos"]) - 1)
    col = {str(c): i for i, c in enumerate(out["joint_names"])}
    scale = float(out["world_scale"]) if "world_scale" in out.files else float(inp["room_scale"])
    goal = {b: Rotation.from_quat(inp["quat"][k, bodies.index(b)], scalar_first=True).as_matrix() @ rest[b] for b in LINKS}
    lifted, moving = {}, {}
    for side in ("left", "right"):
        toe = inp["pos"][k, bodies.index(f"{side}_toe")] * scale
        step = np.r_[1.0, np.linalg.norm(np.diff(toe[:, :2], axis=0), axis=1) * 30.0 / fps]
        planted = np.median(toe[step <= 0.01, 2]) if (step <= 0.01).any() else np.percentile(toe[:, 2], 5)
        lifted[side], moving[side] = toe[:, 2] - planted > 0.03, step > 0.01
    actual = {b: np.empty((n, 3, 3)) for b in LINKS}
    for t in range(n):
        q = np.zeros(m.nq)
        q[:3], q[3:7] = out["base_pos"][t], out["base_quat"][t]
        for name, a in zip(robot.joint_names, robot.addr):
            if name in col:
                q[a] = out["joint_pos"][t, col[name]]
        a_end, b_end = robot.segments(q)
        for b in LINKS:
            actual[b][t] = robot.data.xmat[ids[b]].reshape(3, 3)
        for side in ("left", "right"):
            if lifted[side][t]:
                geoms = robot.feet[f"{side}_foot"]
                low = min(min(a_end[g][2], b_end[g][2]) - robot.radius[g] for g in geoms)
                swing += 1
                drag += low < 0.01
    for b in LINKS:
        keep = moving[b.split("_")[0]] if b.endswith("foot") else np.ones(n, bool)
        angle = Rotation.from_matrix(goal[b][keep] @ actual[b][keep].transpose(0, 2, 1)).magnitude()
        err[b] = np.degrees(angle).tolist()
    return method, err, drag, swing


def main():
    args = sys.argv[1:]
    workers = 1
    if "--workers" in args:
        i = args.index("--workers")
        workers = int(args[i + 1])
        del args[i:i + 2]
    listing, methods = Path(args[0]), args[1:]
    jobs = [(method, line) for method in methods for line in listing.read_text().split()]
    err = {method: {b: [] for b in LINKS} for method in methods}
    count = {method: [0, 0] for method in methods}
    with Pool(workers) as pool:
        for method, e, drag, swing in pool.imap_unordered(segment, jobs, chunksize=1):
            for b in LINKS:
                err[method][b] += e[b]
            count[method][0] += drag
            count[method][1] += swing
    report = {}
    for method in methods:
        drag, swing = count[method]
        report[method] = {f"{b}_deg_median": float(np.median(v)) if v else None for b, v in err[method].items()}
        report[method] |= {f"{b}_deg_p90": float(np.percentile(v, 90)) if v else None for b, v in err[method].items()}
        report[method] |= {"swing_frames": swing, "swing_drag_share": drag / swing if swing else None}
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
