"""Source baseline: signed distance of the human hand point (wrist + 8 cm) to the held object during holds."""
import sys
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).parent))
import score as S

source = sys.argv[1]
values = []
for f in sorted(Path(f"{S.ROOT}/inputs/{source}").glob("*.npz"))[:: int(sys.argv[2])]:
    inp = dict(np.load(f))
    if "obj_names" not in inp:
        continue
    x = np.arange(0, len(inp["pos"]), float(inp["fps"]) / S.RATE)
    hold = S.holds(inp, x)
    fr = np.clip(np.round(x).astype(int), 0, len(inp["pos"]) - 1)
    pos, quat = inp["pos"][fr], inp["quat"][fr]
    hands = np.stack([pos[:, S.HUMAN_BODIES.index(h)] + Rotation.from_quat(quat[:, S.HUMAN_BODIES.index(h)][:, [1, 2, 3, 0]]).apply(o)
                      for h, o in S.HAND_OFFSETS.items()], axis=1)
    for k in range(len(inp["obj_names"])):
        kind = str(inp["obj_types"][k])
        if kind not in S.MESHES[source] or not hold[k].any():
            continue
        scale = inp["obj_scale"][k, fr] if "obj_scale" in inp else np.ones(len(fr))
        p = np.nan_to_num(inp["obj_pos"][k, fr]); q = np.nan_to_num(inp["obj_quat"][k, fr]) + [1e-9, 0, 0, 0]
        d = S.object_distance(source, kind, p, q / np.linalg.norm(q, axis=1, keepdims=True), np.maximum(scale, 1e-3), hands) * 100
        values.append(d[hold[k]])
v = np.concatenate(values)
print(source, "hold samples", len(v), "hand point signed cm: p10 %.1f p50 %.1f p90 %.1f" % tuple(np.percentile(v, [10, 50, 90])),
      "inside >1cm %.2f, inside >2cm %.2f, within [-1,2] %.2f" % ((v < -1).mean(), (v < -2).mean(), ((v >= -1) & (v <= 2)).mean()))
