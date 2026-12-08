"""The motion filter of SuperMimic (arXiv 2610.28480, Appendix E), on the retargeted Lite Pro motion.

SuperMimic drops a motion that touches terrain or objects the robot cannot use, or that a
free-standing humanoid cannot do on flat ground. The name filter is ``keyword_ok`` of
``sources/labels.py``. The feasibility filter looks at the 50 Hz forward kinematics, with
``z_min(t)`` the height of the lowest body origin and the floor at z = 0:

* **Elevated support**: ``z_min`` stays above :data:`ELEVATED` for at least
  :data:`ELEVATED_TIME`, as on a box or on stairs.
* **Ground penetration**: ``z_min`` falls below :data:`PENETRATION`, or stays below
  :data:`SHALLOW_PENETRATION` in more than :data:`SHALLOW_FRACTION` of the motion.
* **Floating feet**: the lowest sole point of both feet stays more than :data:`FLOAT_GAP`
  above the floor for at least :data:`FLOAT_TIME`, while the pelvis is upright, at standing
  height and nearly still.

The paper sets the heights for the G1. In the zero pose, the lowest body origin of the G1, its
ankle roll link, is 0.035 m above the sole, and that of Lite Pro, its foot, is 0.065 m above
the sole. Each threshold on ``z_min`` here is the paper's value plus :data:`STANCE_SHIFT`, so
that both robots flag the same box height and the same depth below the floor. The paper gives no
values for the gates of the floating-feet check, so the values here are ours.
"""

import numpy as np

#: m. The lowest body origin of Lite Pro stands this much higher above its sole than that of the G1.
STANCE_SHIFT: float = 0.03
#: m and s. Elevated support: the paper's 0.20 m, for 0.6 s.
ELEVATED: float = 0.20 + STANCE_SHIFT
ELEVATED_TIME: float = 0.6
#: m. Ground penetration: the paper's -0.12 m at any step, or -0.08 m in more than 80% of the steps.
PENETRATION: float = -0.12 + STANCE_SHIFT
SHALLOW_PENETRATION: float = -0.08 + STANCE_SHIFT
SHALLOW_FRACTION: float = 0.8
#: m and s. Floating feet: both soles 0.02 m above the floor for 0.5 s, as in the paper.
FLOAT_GAP: float = 0.02
FLOAT_TIME: float = 0.5
#: The gates of the floating-feet check: the pelvis z axis against the world z axis (about 26°), the
#: pelvis height (0.83 of the 0.775 m of the Lite Pro zero pose), and the root speeds in m/s and rad/s.
UPRIGHT_COS: float = 0.9
STANDING_HEIGHT: float = 0.64
STILL_SPEED: float = 0.2
STILL_TURN: float = 0.5

#: The checks in the order of the paper. The first one that fails names the drop reason of a segment.
CHECKS: tuple[str, ...] = ("keyword", "elevated_support", "ground_penetration", "floating_feet")


def longest_run(mask: np.ndarray) -> int:
    """Return the length of the longest run of True in a 1-D bool array."""
    edges = np.flatnonzero(np.diff(np.concatenate([[0], mask.astype(np.int8), [0]])))
    return int((edges[1::2] - edges[::2]).max()) if len(edges) else 0


def feasibility(
    lowest: np.ndarray,
    soles: np.ndarray,
    base_pos: np.ndarray,
    base_quat: np.ndarray,
    root_velocity: np.ndarray,
    fps: int,
) -> dict[str, float]:
    """Return the measurements of the feasibility filter for one segment.

    ``lowest`` ``(T,)`` is the height of the lowest body origin, ``soles`` ``(T, 2, 3)`` the
    lowest sole point of each foot, ``base_quat`` wxyz, and ``root_velocity`` ``(T, 6)`` the
    world linear, then angular, velocity of the root.
    """
    _, x, y, _ = base_quat.astype(np.float64).T
    upright = 1.0 - 2.0 * (x * x + y * y)
    still = (
        (upright > UPRIGHT_COS)
        & (base_pos[:, 2] > STANDING_HEIGHT)
        & (np.linalg.norm(root_velocity[:, :3], axis=1) < STILL_SPEED)
        & (np.linalg.norm(root_velocity[:, 3:], axis=1) < STILL_TURN)
    )
    floating = still & (soles[..., 2] > FLOAT_GAP).all(axis=1)
    return {
        "lowest_origin_min_m": float(lowest.min()),
        "shallow_penetration_fraction": float((lowest < SHALLOW_PENETRATION).mean()),
        "elevated_run_s": longest_run(lowest > ELEVATED) / fps,
        "floating_feet_run_s": longest_run(floating) / fps,
    }


def drop_reason(keyword_ok: bool, measured: dict[str, float]) -> str:
    """Return the first check of :data:`CHECKS` that the segment fails, or ``""`` if it passes all."""
    failed = {
        "keyword": not keyword_ok,
        "elevated_support": measured["elevated_run_s"] >= ELEVATED_TIME,
        "ground_penetration": measured["lowest_origin_min_m"] < PENETRATION
        or measured["shallow_penetration_fraction"] > SHALLOW_FRACTION,
        "floating_feet": measured["floating_feet_run_s"] >= FLOAT_TIME,
    }
    return next((check for check in CHECKS if failed[check]), "")
