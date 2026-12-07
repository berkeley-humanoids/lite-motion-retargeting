"""Write each OMOMO input segment as an SMPL-X npz that UMR reads, on the floor of the body that UMR builds.

UMR builds the SMPL-X body with the first 10 betas (smplx_model_loader.py: num_betas=10).
OMOMO fits 16 betas, so the body of UMR differs from the OMOMO body. The file keeps the first
10 betas, the gender, root_orient and pose_body as ``poses`` (T, 66), ``trans`` and the rate.

Ground rule: the rule of the earlier UMR converter for takes without a T-pose at the ends
(``prepare_amass.py`` of LMR, imported here): one height per segment puts the median height
of a standing foot of the 10-beta body at z = 0. A foot stands while its lowest vertex moves
slower than 0.2 m/s. The height is in ``ground_shift`` (m, added to ``trans`` z) and in
``<out dir>/shifts.json``, with the shift of the authors' rule (lowest foot vertex of the
first and the last frame on the floor) for comparison.

Usage: convert_omomo.py <SMPL-X model dir> <inputs/omomo dir> <out dir>
"""

import json
import os
import sys
from functools import cache
from pathlib import Path

import numpy as np
import smplx
import torch

sys.path.insert(0, os.path.join(os.environ.get("LMR_SRC", "src"), "lite_motion_retargeting", "retargeting", "umr"))
from ground_smplx import BETAS, FOOT_JOINTS, body_vertices  # noqa: E402
from prepare_amass import FPS, stance_heights  # noqa: E402


@cache
def body_model(model_dir: Path, gender: str) -> smplx.SMPLX:
    return smplx.SMPLX(str(model_dir / f"SMPLX_{gender.upper()}.npz"), gender=gender, use_pca=False,
                       flat_hand_mean=True, num_betas=BETAS, ext="npz")


def end_frames_shift(model: smplx.SMPLX, poses, trans, betas) -> float:
    """Return the shift of the authors' rule: the lowest foot vertex of the first and the last frame on the floor."""
    vertices = body_vertices(model, poses[[0, -1]], trans[[0, -1]], betas)
    feet = torch.isin(model.lbs_weights.argmax(dim=1), torch.tensor(FOOT_JOINTS)).numpy()
    return -float(vertices[:, feet, 2].min())


def main() -> None:
    model_dir, in_dir, out_dir = (Path(arg) for arg in sys.argv[1:4])
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    shifts = {}
    for path in sorted(in_dir.glob("*.npz")):
        with np.load(path) as inp:
            segment, source, fps, frames = str(inp["segment"]), Path(str(inp["source_path"])), float(inp["fps"]), len(inp["pos"])
        with np.load(source) as src:
            gender = str(src["gender"])
            betas = src["betas"].reshape(-1)[:BETAS].astype(np.float32)
            poses = np.concatenate([src["root_orient"], src["pose_body"]], axis=1).astype(np.float32)
            trans = src["trans"].astype(np.float32)
        if len(poses) != frames or fps != FPS:
            raise ValueError(f"{segment}: {len(poses)} source frames, {frames} input frames, {fps} Hz")
        model = body_model(model_dir, gender)
        heights = stance_heights(model, poses, trans, betas)
        shift = -float(np.median(heights))
        shifts[segment] = {"shift_m": shift, "end_frames_shift_m": end_frames_shift(model, poses, trans, betas),
                           "stance_spread_m": float(np.percentile(heights, 95) - np.percentile(heights, 5))}
        trans = trans + np.array([0.0, 0.0, shift], np.float32)
        np.savez(out_dir / f"{segment}.npz", poses=poses, trans=trans, betas=betas, gender=np.asarray(gender),
                 model_type=np.asarray("smplx"), mocap_frame_rate=np.asarray(fps), ground_shift=np.asarray(shift),
                 source_path=np.asarray(str(source)))
        print(segment, {k: round(v * 1000, 1) for k, v in shifts[segment].items()}, flush=True)
    (out_dir / "shifts.json").write_text(json.dumps(shifts, indent=1))


if __name__ == "__main__":
    main()
