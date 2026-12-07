"""Write the UMR motions of the comparison in the common output format, and check each one.

For each input segment, the script reads the UMR result ``<segment>_<robot>.npz`` and writes
``<out dir>/<segment>.npz`` (see SPEC.md). UMR scales the human about the origin by
``smpl_scale`` and moves it down by ``smpl_scale * ground_z``; the converter moved it up by
``ground_shift`` before. Thus a world point ``p`` of the input goes to
``world_scale * p + world_offset``, with ``world_scale = smpl_scale`` and
``world_offset = (0, 0, smpl_scale * (ground_shift - ground_z))``. The objects take this transform.

Checks per segment (checks.json): NaN, joint limits of the MJCF, the lowest sole point while
the human stands, the lag of the pelvis height against the human pelvis, and the solve time.

Usage: export_umr.py <MJCF> <inputs/omomo dir> <converted dir> <UMR result dir> <out dir> <device name> <checks json>
"""

import json
import sys
from pathlib import Path

import mujoco
import numpy as np

FINGER = "finger"
#: m/s. A human foot stands while its ankle and its toe move slower than this.
STANCE_SPEED = 0.2
#: A human stands while a foot stands and the pelvis is above this fraction of its rest height.
STAND_PELVIS = 0.75
MAX_LAG = 15


def floating_model(xml: Path) -> mujoco.MjModel:
    spec = mujoco.MjSpec.from_file(str(xml))
    spec.body("pelvis").add_freejoint()
    return spec.compile()


def sole_heights(model, data, foot_geoms, qpos) -> np.ndarray:
    """Return the lowest point of the foot capsules in each frame."""
    out = np.empty(len(qpos))
    for i, q in enumerate(qpos):
        data.qpos[:] = q
        mujoco.mj_kinematics(model, data)
        low = np.inf
        for g in foot_geoms:
            axis = data.geom_xmat[g].reshape(3, 3)[:, 2] * model.geom_size[g, 1]
            ends = data.geom_xpos[g][2] + np.array([axis[2], -axis[2]])
            low = min(low, ends.min() - model.geom_size[g, 0])
        out[i] = low
    return out


def human_stands(inp) -> np.ndarray:
    names = [str(n) for n in inp["bodies"]]
    pos, fps = inp["pos"], float(inp["fps"])
    speed = np.zeros(pos.shape[:2])
    speed[1:] = np.linalg.norm(np.diff(pos, axis=0), axis=2) * fps
    speed[0] = speed[1]
    planted = np.zeros(len(pos), bool)
    for side in ("left", "right"):
        ankle, toe = names.index(f"{side}_foot"), names.index(f"{side}_toe")
        planted |= (speed[:, ankle] < STANCE_SPEED) & (speed[:, toe] < STANCE_SPEED)
    pelvis = names.index("pelvis")
    return planted & (pos[:, pelvis, 2] > STAND_PELVIS * inp["rest"][pelvis, 2]) & ~inp["filled"]


def best_lag(a: np.ndarray, b: np.ndarray) -> int:
    """Return the lag in frames (robot later: positive) that maximizes the correlation of ``a`` and ``b``."""
    scores = {lag: np.corrcoef(a[max(lag, 0):len(a) + min(lag, 0)], b[max(-lag, 0):len(b) - max(lag, 0)])[0, 1]
              for lag in range(-MAX_LAG, MAX_LAG + 1)}
    return max(scores, key=scores.get)


def main() -> None:
    xml, in_dir, conv_dir, res_dir, out_dir = (Path(arg) for arg in sys.argv[1:6])
    device, checks_path = sys.argv[6], Path(sys.argv[7])
    out_dir.mkdir(parents=True, exist_ok=True)
    fixed = mujoco.MjModel.from_xml_path(str(xml))
    names = [mujoco.mj_id2name(fixed, mujoco.mjtObj.mjOBJ_JOINT, j) for j in range(fixed.njnt)]
    limits = fixed.jnt_range.copy()
    finger = np.array([FINGER in n for n in names])
    model = floating_model(xml)
    data = mujoco.MjData(model)
    foot_geoms = [g for g in range(model.ngeom) if model.geom_contype[g] and model.geom_type[g] == mujoco.mjtGeom.mjGEOM_CAPSULE
                  and mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, model.geom_bodyid[g]).endswith("_foot")]
    checks, missing = {}, []
    for path in sorted(in_dir.glob("*.npz")):
        inp = np.load(path)
        segment = str(inp["segment"])
        results = list(res_dir.glob(f"{segment}_*.npz"))
        if len(results) != 1:
            missing.append(segment)
            continue
        res = np.load(results[0], allow_pickle=True)
        conv = np.load(conv_dir / f"{segment}.npz")
        qpos = res["qpos"].astype(np.float64)
        umr_names = [str(n) for n in res["robot_joint_names"]]
        frames = len(inp["pos"])
        if not np.array_equal(res["frame_ids"], np.arange(frames)) or float(res["fps"][0]) != float(inp["fps"]):
            raise ValueError(f"{segment}: frames {res['frame_ids'][[0, -1]]} of {frames}, fps {res['fps']}")
        joint_pos = qpos[:, [7 + umr_names.index(n) for n in names]]
        finger_max = float(np.abs(joint_pos[:, finger]).max())
        joint_pos[:, finger] = 0.0
        # UMR clamps to the limits in float64 and saves float32, which can step over a limit by 1e-7 rad.
        limit_step = float(np.maximum(limits[:, 0] - joint_pos, joint_pos - limits[:, 1]).max())
        joint_pos = np.clip(joint_pos, limits[:, 0], limits[:, 1])
        base_pos = qpos[:, :3]
        base_quat = qpos[:, 3:7] / np.linalg.norm(qpos[:, 3:7], axis=1, keepdims=True)
        scale = float(res["smpl_scale"][0])
        shift = float(conv["ground_shift"])
        ground_z = float(res["ground_z"][0])
        offset = np.array([0.0, 0.0, scale * (shift - ground_z)])
        seconds = float(res["solve_seconds"][0])
        arrays = {
            "fps": np.asarray(float(inp["fps"])), "time_offset_s": np.asarray(0.0),
            "base_pos": base_pos.astype(np.float32), "base_quat": base_quat.astype(np.float32),
            "joint_names": np.array(names), "joint_pos": joint_pos.astype(np.float32),
            "world_scale": np.asarray(scale), "world_offset": offset,
            "seconds": np.asarray(seconds), "device": np.asarray(device),
            "notes": np.asarray(
                f"UMR d1cdaed + solve-time commit, robot lite_pro_cmp, sequential warm start, SMPL-X 1.1 {conv['gender']} "
                f"with the first 10 of 16 betas, ground shift {shift * 1000:+.1f} mm before UMR, objects ignored by "
                f"UMR and moved by world_scale and world_offset, fingers solved within +-0.01 rad and written as 0"),
        }
        if "obj_pos" in inp.files:
            arrays |= {"obj_pos": (scale * inp["obj_pos"] + offset).astype(np.float32), "obj_quat": inp["obj_quat"],
                       "obj_scale": (scale * inp["obj_scale"]).astype(np.float32)}
        np.savez(out_dir / f"{segment}.npz", **arrays)

        full = np.concatenate([base_pos, base_quat, joint_pos], axis=1)
        sole = sole_heights(model, data, foot_geoms, full)
        stands = human_stands(inp)
        violation = np.maximum(limits[:, 0] - joint_pos, joint_pos - limits[:, 1]).max()
        checks[segment] = {
            "frames": frames, "seconds": seconds, "world_scale": scale, "ground_shift_m": shift,
            "finite": bool(np.isfinite(full).all()), "limit_violation_rad": float(max(violation, 0.0)),
            "finger_abs_max_rad": finger_max, "stand_frames": int(stands.sum()),
            "sole_stand_mm": {q: float(np.percentile(sole[stands], p) * 1000) for q, p in (("p5", 5), ("median", 50), ("p95", 95))}
            if stands.any() else None,
            "sole_min_mm": float(sole.min() * 1000),
            "limit_step_before_clip_rad": max(limit_step, 0.0),
            "pelvis_lag_frames": best_lag(base_pos[:, 2], inp["pos"][:, 0, 2]),
            "pelvis_velocity_lag_frames": best_lag(np.diff(base_pos[:, 2]), np.diff(inp["pos"][:, 0, 2])),
            "pelvis_xy_vs_scaled_human_mm": float(np.median(np.linalg.norm(
                base_pos[:, :2] - (scale * inp["pos"][:, 0, :2] + offset[:2]), axis=1)) * 1000),
            "pelvis_corr": float(np.corrcoef(base_pos[:, 2], inp["pos"][:, 0, 2])[0, 1]),
        }
        print(segment, json.dumps(checks[segment]), flush=True)
    checks_path.write_text(json.dumps({"checks": checks, "missing": missing}, indent=1))
    print(f"{len(checks)} written, {len(missing)} missing: {missing[:20]}")


if __name__ == "__main__":
    main()
