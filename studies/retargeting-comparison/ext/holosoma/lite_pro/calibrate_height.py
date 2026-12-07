"""Ratio of holosoma's OMOMO subject height (height_dict.pkl) to the rest head height of our inputs."""
import glob
import json
import os
import pickle
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
heights = pickle.loads((HERE.parent / "src/holosoma_retargeting/holosoma_retargeting/demo_data/height_dict.pkl").read_bytes())
ratios, subjects = [], set()
for f in sorted(glob.glob(os.path.join(os.environ.get("RETARGET_CMP", "."), "inputs", "omomo", "*.npz"))):
    d = np.load(f)
    subject = str(d["segment"]).split("_")[0]
    subjects.add(subject)
    ratios.append(heights[subject] / float(d["rest"][list(d["bodies"]).index("head"), 2]))
out = {"ratio": float(np.mean(ratios)), "std": float(np.std(ratios)), "segments": len(ratios), "subjects": sorted(subjects)}
(HERE / "head_to_height.json").write_text(json.dumps(out, indent=1))
print(out)
