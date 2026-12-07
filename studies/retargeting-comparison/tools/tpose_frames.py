"""Find T-pose frames in the inputs and print the rest-normalized rotation of each body there.

Run with the LMR venv: python tools/tpose_frames.py

A frame is a T-pose frame if both upper arms and forearms point sideways within 25 deg of the
horizontal, both shins hang within 15 deg of vertical, and the pelvis stands at 90 % of its rest
height or more. If a source's rest pose is the pose its actors take in a T-pose, the rest-normalized
rotations of these frames are near identity. Prints, per body, the median rotation as a rotation
vector in degrees, in T-pose world axes (x forward, y left, z up), and its angle.
"""
import os
import sys
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

ROOT = Path(os.environ.get("RETARGET_CMP", "."))
B = ["pelvis", "left_hip", "left_knee", "left_foot", "left_toe", "right_hip", "right_knee", "right_foot", "right_toe",
     "waist", "chest", "neck", "head", "left_shoulder", "left_elbow", "left_hand", "right_shoulder", "right_elbow", "right_hand"]
I = {b: k for k, b in enumerate(B)}


def unit(v):
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


def tpose_frames(pos, rest):
    # Heading of the pelvis from the hips: left = left_hip - right_hip, horizontal.
    left = pos[:, I["left_hip"]] - pos[:, I["right_hip"]]
    left[:, 2] = 0
    left = unit(left)
    ok = pos[:, 0, 2] > 0.9 * rest[0, 2]
    for side, sign in (("left", 1), ("right", -1)):
        for a, b in ((f"{side}_shoulder", f"{side}_elbow"), (f"{side}_elbow", f"{side}_hand")):
            v = unit(pos[:, I[b]] - pos[:, I[a]])
            ok &= (np.abs(v[:, 2]) < np.sin(np.radians(25))) & (sign * np.einsum("ti,ti->t", v, left) > np.cos(np.radians(35)))
        v = unit(pos[:, I[f"{side}_foot"]] - pos[:, I[f"{side}_knee"]])
        ok &= v[:, 2] < -np.cos(np.radians(15))
    return ok


def main():
    sources = sys.argv[1:] or ["lafan1bvh", "seed", "robomocap", "omomo"]
    for source in sources:
        qs, segs, first = [], 0, []
        for f in sorted((ROOT / "inputs" / source).glob("*.npz")):
            d = np.load(f)
            ok = tpose_frames(d["pos"], d["rest"])
            if ok.any():
                segs += 1
                qs.append(d["quat"][ok])
            if source == "lafan1bvh":
                first.append(d["quat"][0])
        print(f"===== {source}: {sum(len(q) for q in qs)} T-pose frames in {segs} segments")
        groups = [("T-pose frames", np.concatenate(qs) if qs else None)]
        if first:
            groups.append(("frame 0 of every take", np.stack(first)))
        for label, q in groups:
            if q is None or len(q) == 0:
                continue
            print(f"  -- {label} ({len(q)})")
            # Remove the heading of the pelvis, so that frames facing other ways pool.
            pelvis = Rotation.from_quat(q[:, 0][:, [1, 2, 3, 0]])
            yaw = Rotation.from_euler("z", pelvis.as_euler("ZYX")[:, 0][:, None])
            for k, b in enumerate(B):
                r = yaw.inv() * Rotation.from_quat(q[:, k][:, [1, 2, 3, 0]])
                mean = r.mean()
                spread = np.degrees(np.median((mean.inv() * r).magnitude()))
                rv = np.degrees(mean.as_rotvec())
                print(f"    {b:16s} rotvec {np.round(rv, 1)} angle {np.linalg.norm(rv):5.1f}  spread {spread:5.1f}")


if __name__ == "__main__":
    main()
