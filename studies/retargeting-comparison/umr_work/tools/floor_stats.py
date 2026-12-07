"""Height of the lowest foot vertex of the 10-beta body in every frame of each converted segment.

Usage: floor_stats.py <SMPL-X model dir> <converted dir> <out json>
"""

import json
import sys
from functools import cache
from pathlib import Path

import numpy as np
import smplx
import torch

FOOT_JOINTS = (7, 8, 10, 11)
CHUNK = 512


@cache
def body_model(model_dir: Path, gender: str):
    model = smplx.SMPLX(str(model_dir / f"SMPLX_{gender.upper()}.npz"), gender=gender, use_pca=False,
                        flat_hand_mean=True, num_betas=10, ext="npz", batch_size=CHUNK).cuda()
    feet = torch.isin(model.lbs_weights.argmax(dim=1).cpu(), torch.tensor(FOOT_JOINTS)).cuda()
    return model, feet


def lowest(model, feet, betas, poses, trans):
    out = []
    for s in range(0, len(poses), CHUNK):
        p = torch.as_tensor(poses[s:s + CHUNK]).cuda()
        t = torch.as_tensor(trans[s:s + CHUNK]).cuda()
        n = len(p)
        if n < CHUNK:
            p = torch.cat([p, p[-1:].expand(CHUNK - n, -1)])
            t = torch.cat([t, t[-1:].expand(CHUNK - n, -1)])
        with torch.no_grad():
            v = model(betas=torch.as_tensor(betas).cuda()[None].expand(CHUNK, -1), global_orient=p[:, :3],
                      body_pose=p[:, 3:66], transl=t).vertices
        out.append(v[:n][:, feet, 2].min(dim=1).values.cpu().numpy())
    return np.concatenate(out)


def main():
    model_dir, conv, out = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
    rows = {}
    for path in sorted(conv.glob("*.npz")):
        d = np.load(path)
        model, feet = body_model(model_dir, str(d["gender"]))
        z = lowest(model, feet, d["betas"], d["poses"], d["trans"])
        rows[path.stem] = {"shift_m": float(d["ground_shift"]), "median": float(np.median(z)), "p5": float(np.percentile(z, 5)),
                           "p95": float(np.percentile(z, 95)), "min": float(z.min()), "first": float(z[0]), "last": float(z[-1])}
    out.write_text(json.dumps(rows, indent=1))
    for subj in ("sub16", "sub17"):
        r = [v for k, v in rows.items() if k.startswith(subj)]
        for key in ("median", "p5", "p95", "min"):
            a = np.array([x[key] for x in r]) * 1000
            print(subj, key, "after first/last shift: median %.1f mm, p5 %.1f, p95 %.1f" % (np.median(a), *np.percentile(a, [5, 95])))
        a = np.array([x["median"] - x["shift_m"] for x in r]) * 1000
        print(subj, "per-frame lowest, median per segment, before any shift: median %.1f mm, p5 %.1f, p95 %.1f, min %.1f, max %.1f"
              % (np.median(a), *np.percentile(a, [5, 95]), a.min(), a.max()))


if __name__ == "__main__":
    main()
