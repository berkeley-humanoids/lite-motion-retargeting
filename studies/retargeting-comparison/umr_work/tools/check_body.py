"""Compare the OMOMO body (SMPL-X 1.1, gendered, 16 betas) with the body that UMR builds (10 betas).

For every OMOMO test sequence, report per frame the joint offset between the two bodies and the
height of the lowest foot vertex of each body: in the first and last frame, and the median over
the frames where a foot stands (its lowest vertex moves slower than 0.2 m/s).

Usage: check_body.py <SMPL-X model dir> <sequence dir> <out json>
"""

import json
import sys
from pathlib import Path

import numpy as np
import smplx
import torch

FPS = 30.0
STANCE_SPEED = 0.2
FEET = ((7, 10), (8, 11))
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def build(model_dir: Path, gender: str, num_betas: int, n: int) -> smplx.SMPLX:
    return smplx.SMPLX(str(model_dir / f"SMPLX_{gender.upper()}.npz"), gender=gender, use_pca=False,
                       flat_hand_mean=True, num_betas=num_betas, ext="npz", batch_size=n).to(DEVICE)


def forward(model, betas, root_orient, pose_body, trans):
    n = len(trans)
    t = lambda a: torch.as_tensor(np.asarray(a, np.float32), device=DEVICE)  # noqa: E731
    z = lambda k: torch.zeros(n, k, device=DEVICE)  # noqa: E731
    with torch.no_grad():
        out = model(betas=t(betas).expand(n, -1), global_orient=t(root_orient), body_pose=t(pose_body), transl=t(trans),
                    left_hand_pose=z(45), right_hand_pose=z(45), jaw_pose=z(3), leye_pose=z(3), reye_pose=z(3),
                    expression=z(10))
    return out.vertices.cpu().numpy(), out.joints[:, :22].cpu().numpy()


def foot_stats(model, vertices):
    owner = model.lbs_weights.argmax(dim=1).cpu()
    lowest_all = []
    stance = []
    for joints in FEET:
        foot = torch.isin(owner, torch.tensor(joints)).numpy()
        points = vertices[:, foot]
        index = points[:, :, 2].argmin(axis=1)
        now = points[np.arange(len(points)), index]
        lowest_all.append(now[:, 2])
        later = points[np.arange(1, len(points)), index[:-1]]
        speed = np.linalg.norm(later[:, :2] - now[:-1, :2], axis=1) * FPS
        stance.append(now[:-1][speed < STANCE_SPEED, 2])
    lowest = np.minimum(*lowest_all)
    stance = np.concatenate(stance)
    return {"first": float(lowest[0]), "last": float(lowest[-1]), "min": float(lowest.min()),
            "stance_median": float(np.median(stance)) if len(stance) else float("nan"),
            "stance_p5": float(np.percentile(stance, 5)) if len(stance) else float("nan"),
            "stance_frames": int(len(stance))}


def template_height(model, betas):
    with torch.no_grad():
        out = model(betas=torch.as_tensor(np.asarray(betas, np.float32)[None], device=DEVICE))
    v = out.vertices[0].cpu().numpy()
    return float(v[:, 1].max() - v[:, 1].min())


def main():
    model_dir, seq_dir, out = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
    rows = {}
    heights = {}
    for path in sorted(seq_dir.glob("*.npz")):
        d = np.load(path)
        gender = str(d["gender"])
        betas = d["betas"].reshape(-1).astype(np.float32)
        n = len(d["trans"])
        args = (d["root_orient"], d["pose_body"], d["trans"])
        m16, m10 = build(model_dir, gender, 16, n), build(model_dir, gender, 10, n)
        v16, j16 = forward(m16, betas[:16], *args)
        v10, j10 = forward(m10, betas[:10], *args)
        dj = np.linalg.norm(j16 - j10, axis=2)
        subject = path.stem.split("_")[0]
        if subject not in heights:
            one16, one10 = build(model_dir, gender, 16, 1), build(model_dir, gender, 10, 1)
            heights[subject] = {"gender": gender, "height_16": template_height(one16, betas[:16]),
                                "height_10": template_height(one10, betas[:10])}
        rows[path.stem] = {"frames": n, "joint_mean_mm": float(dj.mean() * 1e3), "joint_max_mm": float(dj.max() * 1e3),
                           "pelvis_mean_mm": float(dj[:, 0].mean() * 1e3),
                           "per_joint_mean_mm": (dj.mean(axis=0) * 1e3).round(2).tolist(),
                           "feet16": foot_stats(m16, v16), "feet10": foot_stats(m10, v10)}
        print(path.stem, f"{rows[path.stem]['joint_mean_mm']:.1f} mm", rows[path.stem]["feet10"], flush=True)
    out.write_text(json.dumps({"subjects": heights, "sequences": rows}, indent=1))


if __name__ == "__main__":
    main()
