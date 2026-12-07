"""Find which constraints make a stuck frame infeasible (debug only).

Usage: diagnose.py <input.npz> <output.npz> <frame>
Re-runs run_mesh.run on frames [frame-1, frame] starting from the output pose at frame-1.
"""
import json, sys
from pathlib import Path
import cvxpy as cp
import mujoco
import numpy as np
import run_mesh

src, out, f = Path(sys.argv[1]), np.load(sys.argv[2]), int(sys.argv[3])
cfg = run_mesh.CFG
names = [str(n) for n in out["joint_names"]]
q_prev = np.r_[out["base_pos"][f - 1], out["base_quat"][f - 1], [out["joint_pos"][f - 1, names.index(n)] for n in cfg["joints"]]]

captured = {}
orig_problem = cp.Problem
def problem(obj, cons):
    captured["obj"], captured["cons"] = obj, cons
    return orig_problem(obj, cons)
run_mesh_solve = run_mesh.LiteProRetargeter.solve_single_iteration
def solve(self, **kw):
    cp.Problem = problem
    try:
        return run_mesh_solve(self, **kw)
    finally:
        cp.Problem = orig_problem
        if kw["frame_idx"] == f and "done" not in captured:
            captured["done"] = True
            report(self, kw)
run_mesh.LiteProRetargeter.solve_single_iteration = solve

def report(self, kw):
    q = kw["q_locked"].copy(); q[self.q_a_indices] = kw["q_a_n_last"]
    Js, phis = self._update_jacobians_and_phis_from_q(q)
    Jsc, phisc = self._compute_self_collision_constraints(f)
    m = self.robot_model
    def gname(g):
        return self._geom_names[g] or m.body(m.geom_bodyid[g]).name
    print("ground/object rows", sorted(((round(v, 4), gname(a), gname(b)) for (a, b), v in phis.items()))[:6])
    d = self.robot_data
    for (a, b), v in phis.items():
        if v < 0:
            ft = np.zeros(6); dist = mujoco.mj_geomDistance(m, d, a, b, 0.1, ft)
            n = ft[3:] - ft[:3]
            print("pen", gname(a), gname(b), round(dist, 4), "from", ft[:3].round(3), "dir", (n / (np.linalg.norm(n) + 1e-12)).round(2))
    print("self rows below 0.03", sorted(((round(v, 4), gname(a), gname(b)) for (_, a, b), v in phisc.items() if v < 0.03)))
    print("foot sticking", kw["foot_sticking"])
    cons = captured["cons"]
    kinds = []
    for c in cons:
        kinds.append(type(c).__name__ + str(c.shape))
    print("n constraints", len(cons))
    # Feasibility with groups removed.
    soc = [c for c in cons if isinstance(c, cp.constraints.second_order.SOC)]
    rest = [c for c in cons if not isinstance(c, cp.constraints.second_order.SOC)]
    for label, keep in [("all", cons), ("no trust region", rest)]:
        p = orig_problem(captured["obj"], keep); p.solve(solver=cp.CLARABEL)
        print(label, p.status)
    dqa = soc[0].args[1]
    p = orig_problem(cp.Minimize(cp.norm(dqa)), rest); p.solve(solver=cp.CLARABEL)
    print("min step norm without trust region", p.status, p.value)
    names = ["x", "y", "z", "qw", "qx", "qy", "qz"] + run_mesh.CFG["joints"]
    print(sorted(((round(float(v), 3), n) for v, n in zip(dqa.value, names) if abs(v) > 0.02), key=lambda t: -abs(t[0])))
    print("q now", [(n, round(float(v), 2)) for n, v in zip(names, kw["q_a_n_last"]) if "left" in n and ("knee" in n or "hip" in n or "ankle" in n)])
    # Drop constraints one at a time (the inequality rows after the equality and sticking ones).
    for i, c in enumerate(cons):
        p = orig_problem(captured["obj"], [d for j, d in enumerate(cons) if j != i]); p.solve(solver=cp.CLARABEL)
        if p.status in ("optimal", "optimal_inaccurate"):
            print("feasible without constraint", i, type(c).__name__, c.shape, str(c)[:300])

class Done(Exception):
    pass

orig_iter = run_mesh.LiteProRetargeter.iterate
def iterate(self, **kw):
    if kw["frame_idx"] < f:
        return np.r_[q_prev, kw["q_locked"][41:]], 0.0
    if kw["frame_idx"] > f:
        raise Done
    return orig_iter(self, **kw)
run_mesh.LiteProRetargeter.iterate = iterate
try:
    run_mesh.run(src, run_mesh.ROOT / "outputs" / "mesh" / "_logs" / "diag_out.npz")
except Done:
    pass
