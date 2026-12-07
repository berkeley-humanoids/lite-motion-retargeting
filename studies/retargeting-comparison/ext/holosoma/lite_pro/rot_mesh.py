"""Interaction mesh with end-effector rotation costs and a swing-foot height term (retarget_cmp pilot).

Usage: rot_mesh.py <workers> <list.txt> <w_rot> [<w_rot> ...]
  <list.txt> holds <source>/<segment> lines. The inputs come from tcal_inputs (T-pose calibrated
  rotations; the positions are the same as in inputs). Writes outputs/mesh_rot<w_rot>/<source>/<segment>.npz.
  w_rot = 0 runs the swing-foot height term alone.

Each SQP step of holosoma's solver gets two more terms on its step dqa:
* rotation, weight w_rot: |J_rot dqa - log(R* R(q)^T)|^2 for the hands, the head and the chest in every
  frame, and for each foot while it swings (holosoma's foot-sticking flag is off). R* is the calibrated
  human rotation times the Lite link rotation in the zero pose, the goal rotation of our IK.
* swing-foot height, weight W_HEIGHT: while a foot swings, max(0, z* - z_sole - J_z dqa)^2. z* is the
  lift of the scaled human toe above its planted height, z_sole the lowest sole corner. The swing
  foot thus leaves the floor when the human foot does.
The hard constraints (floor, objects, foot sticking, self-collision, joint limits) do not change.
holosoma's code is not changed: the terms enter through a stand-in for the ``cp`` module that its
solve_single_iteration uses.
"""

import os

for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "RAYON_NUM_THREADS"):
    os.environ[var] = "1"

import contextlib
import json
import sys
import time
import traceback
from multiprocessing import Pool
from pathlib import Path

import cvxpy as cp
import holosoma_retargeting.src.interaction_mesh_retargeter as imr
import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

import run_mesh

ROOT = Path(os.environ.get("RETARGET_CMP", "."))
W_HEIGHT = 100.0
EVERY_FRAME = ("left_hand", "right_hand", "head", "chest")
FOOT = {"L_Toe": "left_foot", "R_Toe": "right_foot"}
TOE = {"left_foot": "left_toe", "right_foot": "right_toe"}
CORNERS = {foot: [f"{foot}_sphere_{k}_link" for k in range(1, 5)] for foot in FOOT.values()}
CORNER_RADIUS = 0.005  # the sole-corner spheres sit on the sole plane


class ExtraTerms:
    """The ``cp`` module, with extra cost terms and constraints on ``dqa`` in every Problem it builds."""

    def __init__(self, extra):
        self.extra = extra

    def __getattr__(self, name):
        return getattr(cp, name)

    def Problem(self, objective, constraints):  # noqa: N802 (cvxpy's name)
        dqa = next(v for v in objective.variables() if v.name() == "dqa")
        cost, more = self.extra(dqa)
        return cp.Problem(cp.Minimize(objective.args[0] + cost), constraints + more)


class RotationMeshRetargeter(run_mesh.LiteProRetargeter):
    w_rot: float
    targets: dict  # Lite body -> (T, 3, 3) world rotation goal
    lift: dict  # foot body -> (T,) sole height goal while the foot swings
    swing: list  # per frame: the swinging foot bodies

    def solve_single_iteration(self, **kw):
        q = np.copy(kw["q_locked"])
        q[self.q_a_indices] = kw["q_a_n_last"]
        imr.cp = ExtraTerms(self.terms(q, kw["frame_idx"]))
        try:
            return super().solve_single_iteration(**kw)
        finally:
            imr.cp = cp

    def terms(self, q, i):
        """Return the function that adds the rotation and swing-foot terms, linearized at ``q``."""
        m, d = self.robot_model, self.robot_data
        d.qpos[:] = q
        mujoco.mj_forward(m, d)
        to_qvel = self._build_transform_qdot_to_qvel_fast()[:, self.q_a_indices]
        jacp, jacr = np.zeros((3, m.nv)), np.zeros((3, m.nv))
        rot_rows, rot_err = [], []
        if self.w_rot > 0:
            for body in EVERY_FRAME + tuple(self.swing[i]):
                b = m.body(body).id
                mujoco.mj_jacBody(m, d, jacp, jacr, b)
                rot_rows.append(jacr @ to_qvel)
                rot_err.append(Rotation.from_matrix(self.targets[body][i] @ d.xmat[b].reshape(3, 3).T).as_rotvec())
        z_rows, z_now, z_goal = [], [], []
        for foot in self.swing[i]:
            ids = [m.body(c).id for c in CORNERS[foot]]
            k = ids[int(np.argmin(d.xpos[ids, 2]))]
            mujoco.mj_jac(m, d, jacp, jacr, d.xpos[k].reshape(3, 1).copy(), k)
            z_rows.append(jacp[2] @ to_qvel)
            z_now.append(d.xpos[k, 2] - CORNER_RADIUS)
            z_goal.append(self.lift[foot][i])

        def extra(dqa):
            cost, constraints = 0.0, []
            if rot_rows:
                cost = self.w_rot * cp.sum_squares(np.vstack(rot_rows) @ dqa - np.concatenate(rot_err))
            if z_rows:
                short = cp.Variable(len(z_rows), nonneg=True)
                constraints = [short >= np.array(z_goal) - np.array(z_now) - np.vstack(z_rows) @ dqa]
                cost = cost + W_HEIGHT * cp.sum_squares(short)
            return cost, constraints

        return extra


def configure(w_rot):
    def setup(rt, d, human, bodies, step, foot_sticking):
        m = rt.robot_model
        zero = mujoco.MjData(m)
        for j in range(m.njnt):
            if int(m.jnt_type[j]) == int(mujoco.mjtJoint.mjJNT_FREE):
                zero.qpos[m.jnt_qposadr[j] + 3] = 1.0
        mujoco.mj_kinematics(m, zero)
        quat = d["quat"][::step].astype(np.float64)
        rt.w_rot = w_rot
        rt.targets = {}
        for body in EVERY_FRAME + tuple(FOOT.values()):
            human_rot = Rotation.from_quat(quat[:, bodies.index(body)], scalar_first=True).as_matrix()
            rt.targets[body] = human_rot @ zero.xmat[m.body(body).id].reshape(3, 3)
        rt.swing = [[FOOT[k] for k, stuck in f.items() if not stuck] for f in foot_sticking]
        rt.lift = {}
        for key, foot in FOOT.items():
            toe = human[:, bodies.index(TOE[foot]), 2]
            stuck = np.array([f[key] for f in foot_sticking])
            planted = np.median(toe[stuck]) if stuck.any() else np.percentile(toe, 5)
            rt.lift[foot] = np.maximum(toe - planted, 0.0)
        return {"w_rot": w_rot, "w_height": W_HEIGHT, "rotation_links": list(EVERY_FRAME) + ["feet while swinging"],
                "inputs": "tcal_inputs"}

    return setup


def job(args):
    src, w_rot = Path(args[0]), args[1]
    out = ROOT / "outputs" / f"mesh_rot{w_rot:g}"
    dst = out / src.parent.name / src.name
    if dst.exists():
        return {"segment": src.stem, "source": src.parent.name, "w_rot": w_rot, "skipped": True}
    log = out / "_logs" / src.parent.name / f"{src.stem}.log"
    log.parent.mkdir(parents=True, exist_ok=True)
    with open(log, "w") as f, contextlib.redirect_stdout(f), contextlib.redirect_stderr(f):
        try:
            return run_mesh.run(src, dst, RotationMeshRetargeter, configure(w_rot)) | {"w_rot": w_rot}
        except Exception:  # noqa: BLE001
            traceback.print_exc()
            return {"segment": src.stem, "source": src.parent.name, "w_rot": w_rot,
                    "error": traceback.format_exc().strip().splitlines()[-1]}


def main() -> None:
    workers, listing, weights = int(sys.argv[1]), Path(sys.argv[2]), [float(w) for w in sys.argv[3:]]
    inputs = [str(ROOT / "tcal_inputs" / f"{line}.npz") for line in listing.read_text().split()]
    jobs = sorted(((s, w) for s in inputs for w in weights), key=lambda j: -os.path.getsize(j[0]))  # long first
    results = ROOT / "outputs" / "mesh_rot_results.jsonl"
    t0 = time.time()
    with Pool(workers, maxtasksperchild=20) as pool, open(results, "a") as f:
        for n, r in enumerate(pool.imap_unordered(job, jobs, chunksize=1), 1):
            r["done"], r["wall"] = n, round(time.time() - t0, 1)
            f.write(json.dumps(r) + "\n")
            f.flush()


if __name__ == "__main__":
    main()
