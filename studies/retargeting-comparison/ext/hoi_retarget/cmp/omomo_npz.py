"""OMOMO comparison inputs for HOI-Retarget.

HOI-Retarget reads InterMimic ``.pt`` clips, whose per-body contact labels were computed by
InterAct's ``simulation/interact2mimic.py``. The comparison inputs hold the OMOMO release
instead: SMPL-X parameters and object poses, no contact labels. This module builds the source
dict that ``_extract_source_data`` builds for an InterMimic clip, from the OMOMO ``.npz``, and
labels contact with InterAct's rule, re-implemented here (z up instead of y up):

- per frame, the distance of every SMPL-X vertex to the object points (mesh vertices plus 8192
  area-weighted surface samples of every object part);
- object contact: (min distance < 2 cm, or the object is off the ground and not falling) and
  min distance <= 10 cm. Off the ground: the lowest object vertex is 10 cm or more above the
  lowest point of body and object over the clip. Falling: |a - (0, 0, 9.8)| < 6 m/s^2, as written;
- per body: a vertex of its segment is closer than (min distance + 5 mm) in a contact frame,
  else closer than 1 cm.

Differences from InterAct: segments are the SMPL-X skinning-weight argmax (InterAct uses
Meshcapade's segmentation), surface samples are random with a fixed seed, and the "no contact"
(-1) labels are not written (HOI-Retarget only reads == 1).
"""

from __future__ import annotations

import numpy as np
import trimesh
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation as R
from smplx.joint_names import JOINT_NAMES

from hoi_retarget.datasets.intermimic import INTERMIMIC_OMOMO_BODY_NAMES, smplx_body_to_omomo_body_name

SURFACE_POINTS = 8192
THRES_CONTACT, THRES_FAR, GROUND, FALL = 0.02, 0.1, 0.1, 6.0
FINGERS = ("Index", "Middle", "Pinky", "Ring")


def source_dict(src) -> dict:
    """The SMPL-X dict of ``convert_intermimic_to_smplx``, from an OMOMO sequence (top part for mop/vacuum)."""
    rotvec = R.from_matrix(src["obj_rot"]).as_rotvec().astype(np.float32)
    return {
        "gender": np.array(str(src["gender"])),
        "betas": src["betas"].reshape(-1).astype(np.float32),
        "mocap_frame_rate": np.array(30.0, dtype=np.float32),
        "trans": src["trans"].astype(np.float32),
        "root_orient": src["root_orient"].astype(np.float32),
        "pose_body": src["pose_body"].astype(np.float32),
        "obj_state": np.concatenate([src["obj_trans"][..., 0], rotvec], axis=1).astype(np.float32),
        "obj_contact": np.zeros((len(src["trans"]), 1), dtype=np.int32),
    }


def part_points(mesh_path: str) -> tuple[np.ndarray, np.ndarray]:
    mesh = trimesh.load(mesh_path, force="mesh", process=False)
    surface, _ = trimesh.sample.sample_surface(mesh, SURFACE_POINTS, seed=0)
    return np.unique(np.concatenate([mesh.vertices, surface]), axis=0), np.asarray(mesh.vertices)


def segments(lbs_weights: np.ndarray) -> list[np.ndarray]:
    """Vertex mask of each InterMimic body, InterAct style: fingers share the finger vertices, thumbs the palm."""
    joint = lbs_weights.argmax(axis=1)
    names = [smplx_body_to_omomo_body_name(n) for n in JOINT_NAMES[:55]]
    names = [n if n in INTERMIMIC_OMOMO_BODY_NAMES else "Head" for n in names]  # jaw and eyes
    own = {b: np.isin(joint, [j for j, n in enumerate(names) if n == b]) for b in INTERMIMIC_OMOMO_BODY_NAMES}
    out = []
    for b in INTERMIMIC_OMOMO_BODY_NAMES:
        side = b[:2]
        if any(b.startswith(side + f) for f in FINGERS):
            mask = np.any([own[side + f + i] for f in FINGERS + ("Thumb",) for i in "123"], axis=0)
        elif b.startswith(side + "Thumb"):
            mask = own[side + "Wrist"]
        else:
            mask = own[b]
        out.append(mask)
    return out


def interact_contacts(vertices: np.ndarray, lbs_weights: np.ndarray, parts: list[dict], fps: float = 30.0):
    """``(contact_obj (T, 1), contact_human (T, 52))`` by InterAct's rule.

    ``parts``: per object part ``mesh`` (path), ``pos`` (T, 3), ``quat`` (T, 4) wxyz, ``scale`` (T,).
    """
    T, V, _ = vertices.shape
    dist = np.full((T, V), np.inf)
    low = np.full(T, np.inf)
    for part in parts:
        points, verts = part_points(part["mesh"])
        tree = cKDTree(points)
        rot = R.from_quat(part["quat"], scalar_first=True)
        scale = np.asarray(part["scale"], dtype=np.float64)
        bad = ~(np.isfinite(scale) & (scale > 0))  # OMOMO has a few frames with scale 0
        scale = np.where(bad, np.median(scale[~bad]), scale)
        for t in range(T):
            s = float(scale[t])
            local = rot[t].inv().apply(vertices[t] - part["pos"][t]) / s
            d, _ = tree.query(local, workers=1)
            dist[t] = np.minimum(dist[t], s * d)
            low[t] = min(low[t], (s * rot[t].apply(verts) + part["pos"][t])[:, 2].min())
    min_dis = dist.min(axis=1)
    ground = min(low.min(), vertices[..., 2].min())
    is_ground = low - ground < GROUND
    trans = parts[0]["pos"].astype(np.float64)
    acc = ((trans[2:] - trans[1:-1]) * fps - (trans[1:-1] - trans[:-2]) * fps) * fps
    falling = np.linalg.norm(acc - np.array([0.0, 0.0, 9.8]), axis=1) < FALL
    falling = np.concatenate([falling[:2], falling])
    contact = ((min_dis < THRES_CONTACT) | (~is_ground & ~falling)) & ~(min_dis > THRES_FAR)

    segs = segments(lbs_weights)
    human = np.zeros((T, len(segs)), dtype=np.int32)
    for t in range(T):
        thres = dist[t].min() + 5e-3 if contact[t] else 0.01
        near = dist[t] < thres
        human[t] = [bool(near[m].any()) for m in segs]
    return contact.astype(np.int32).reshape(-1, 1), human
