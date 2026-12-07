"""Usage, in the UMR environment: python prepare_amass.py <SMPL-X model file> <AMASS dir> <out dir> <clip list>"""

import re
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import smplx
import torch
from ground_smplx import BETAS, body_vertices
from scipy.spatial.transform import Rotation

FPS: float = 30.0  # UMR retargets LAFAN1 at this rate.
STANCE_SPEED: float = 0.2  # m/s, as kinematics.CONTACT_SPEED
MAX_LEVEL_SPREAD: float = 0.1  # m
FEET: tuple[tuple[int, int], ...] = ((7, 10), (8, 11))  # SMPL-X ankle and foot joints, left first
CHUNK: int = 2000
WORKERS: int = 32

_MODEL: smplx.SMPLX | None = None


def resample(poses: np.ndarray, trans: np.ndarray, fps: float) -> tuple[np.ndarray, np.ndarray]:
    times = np.arange(len(poses)) / fps
    out_times = np.arange(int(times[-1] * FPS + 1e-9) + 1) / FPS
    index = np.clip(np.searchsorted(times, out_times, side="right") - 1, 0, len(poses) - 2)
    alpha = np.clip((out_times - times[index]) * fps, 0.0, 1.0)
    joints = poses.shape[1] // 3
    start = Rotation.from_rotvec(poses[index].reshape(-1, 3))
    end = Rotation.from_rotvec(poses[index + 1].reshape(-1, 3))
    step = (start.inv() * end).as_rotvec() * np.repeat(alpha, joints)[:, None]
    out_poses = (start * Rotation.from_rotvec(step)).as_rotvec().reshape(len(out_times), -1)
    out_trans = np.stack([np.interp(out_times, times, trans[:, axis]) for axis in range(3)], axis=1)
    return out_poses, out_trans


def stance_heights(model: smplx.SMPLX, poses: np.ndarray, trans: np.ndarray, betas: np.ndarray) -> np.ndarray:
    owner = model.lbs_weights.argmax(dim=1)
    feet = [torch.isin(owner, torch.tensor(joints)).numpy() for joints in FEET]
    lowest = []
    for start in range(0, len(poses), CHUNK):
        # Overlap one frame, so that the last frame of a chunk has a next frame.
        frames = slice(start, min(start + CHUNK + 1, len(poses)))
        vertices = body_vertices(model, poses[frames], trans[frames], betas)
        n = len(vertices)
        for foot in feet:
            points = vertices[:, foot]
            index = points[:-1, :, 2].argmin(axis=1)
            now = points[np.arange(n - 1), index]
            later = points[np.arange(1, n), index]
            speed = np.linalg.norm(later[:, :2] - now[:, :2], axis=1) * FPS
            lowest.append(now[speed < STANCE_SPEED, 2])
    return np.concatenate(lowest)


def flat_name(clip: str) -> str:
    # UMR reads one flat folder. The full AMASS path keeps two takes of one name apart.
    return re.sub(r"[^A-Za-z0-9]+", "_", clip.removesuffix(".npz")).strip("_")


def _init(model_file: Path) -> None:
    global _MODEL
    torch.set_num_threads(1)
    _MODEL = smplx.SMPLX(str(model_file), gender="neutral", use_pca=False, flat_hand_mean=True,
                         num_betas=BETAS, ext=model_file.suffix.lstrip("."))


def prepare(job: tuple[Path, Path, str]) -> str:
    amass, out, clip = job
    with np.load(amass / clip) as data:
        poses, trans = resample(data["poses"], data["trans"], float(data["mocap_frame_rate"]))
        betas = data["betas"][:BETAS]
        gender = str(data["gender"])
    if gender != "neutral":
        raise ValueError(f"{clip} uses the {gender} body. This script builds the neutral one.")
    name = flat_name(clip)
    heights = stance_heights(_MODEL, poses, trans, betas)
    if len(heights) == 0:
        return f"{name} skipped: no foot stands"
    spread = float(np.percentile(heights, 95) - np.percentile(heights, 5))
    if spread > MAX_LEVEL_SPREAD:
        return f"{name} skipped: the standing feet spread {spread * 100:.1f} cm"
    # A running foot sinks up to 7 cm for a few frames, so a low percentile would lift the clip.
    shift = -float(np.median(heights))
    trans[:, 2] += shift
    np.savez(out / f"{name}.npz", poses=poses.astype(np.float32), trans=trans.astype(np.float32),
             betas=betas.astype(np.float32), num_betas=BETAS, gender="neutral", surface_model_type="smplx",
             mocap_frame_rate=FPS, mocap_time_length=len(poses) / FPS, source=clip, ground_shift=shift)
    return f"{name} {len(poses)} frames, {shift * 100:+.2f} cm, standing feet spread {spread * 100:.1f} cm"


def main() -> None:
    model_file, amass, out, clip_list = (Path(arg) for arg in sys.argv[1:5])
    out.mkdir(parents=True, exist_ok=True)
    clips = [clip for clip in clip_list.read_text().splitlines() if clip]
    if len({flat_name(clip) for clip in clips}) != len(clips):
        raise SystemExit("Two clips map to one flat name.")
    jobs = [(amass, out, clip) for clip in clips]
    with Pool(WORKERS, _init, (model_file,)) as pool:
        for line in pool.imap_unordered(prepare, jobs):
            print(line, flush=True)


if __name__ == "__main__":
    main()
