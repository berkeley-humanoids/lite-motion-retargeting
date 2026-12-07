"""Usage: python amass_model.py <AMASS neutral/model.npz> <SMPL-X v1.1 SMPLX_NEUTRAL.npz> <out dir>"""

import sys
from pathlib import Path

import numpy as np


def main() -> None:
    amass, v11, out = (Path(arg) for arg in sys.argv[1:4])
    model = dict(np.load(amass, allow_pickle=True))
    # The smplx package needs the hand PCA and the face landmarks of v1.1. They do not move a
    # body built with use_pca=False and flat_hand_mean=True.
    with np.load(v11, allow_pickle=True) as extra:
        added = [key for key in extra.files if key not in model]
        model |= {key: extra[key] for key in added}
    out.mkdir(parents=True, exist_ok=True)
    np.savez(out / "SMPLX_NEUTRAL.npz", **model)
    print(f"{out / 'SMPLX_NEUTRAL.npz'}: added {', '.join(added)}")


if __name__ == "__main__":
    main()
