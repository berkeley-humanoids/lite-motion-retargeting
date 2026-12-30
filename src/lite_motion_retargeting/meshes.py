from functools import cache
from pathlib import Path

import numpy as np

DRAWN_CELLS = 100
DRAWN_VERTICES = 10_000


def read_obj(text: str) -> tuple[np.ndarray, np.ndarray]:
  """The vertices and the triangles of an OBJ file. A face with more corners becomes a fan."""
  vertices, faces = [], []
  for line in text.splitlines():
    kind, *values = line.split() or [""]
    if kind == "v":
      vertices.append(values[:3])
    elif kind == "f":
      corners = [int(value.split("/")[0]) - 1 for value in values]
      faces += [(corners[0], *pair) for pair in zip(corners[1:], corners[2:])]
  return np.asarray(vertices, dtype=np.float64), np.asarray(faces, dtype=np.int64).reshape(-1, 3)


def merge_vertices(vertices: np.ndarray, faces: np.ndarray, cells: int) -> tuple[np.ndarray, np.ndarray]:
  """Merge the vertices in each cell of a grid with `cells` cells along the diagonal of the mesh."""
  low = vertices.min(axis=0)
  cell = np.linalg.norm(vertices.max(axis=0) - low) / cells
  _, merged, count = np.unique(((vertices - low) / cell).astype(int), axis=0, return_inverse=True, return_counts=True)
  merged = merged.reshape(-1)
  centers = np.stack([np.bincount(merged, vertices[:, axis]) for axis in range(3)], axis=1) / count[:, None]
  faces = merged[faces]
  faces = faces[(faces != np.roll(faces, 1, axis=1)).all(axis=1)]
  # Start each face at its lowest vertex. The two sides of a thin sheet keep their opposite windings.
  turns = (faces.argmin(axis=1)[:, None] + np.arange(3)) % 3
  return centers, np.unique(np.take_along_axis(faces, turns, axis=1), axis=0)


def shade(vertices: np.ndarray, faces: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
  """The vertices, the triangles and the vertex normals. A vertex on a sharp edge becomes one vertex per side."""
  corners = vertices[faces]
  normals = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
  axis = np.abs(normals).argmax(axis=1)
  side = 2 * axis + (np.take_along_axis(normals, axis[:, None], axis=1)[:, 0] > 0)
  keys, split = np.unique(6 * faces + side[:, None], return_inverse=True)
  split = split.reshape(-1, 3)
  total = np.zeros((len(keys), 3))
  np.add.at(total, split, normals[:, None])
  return vertices[keys // 6], split, total / np.maximum(np.linalg.norm(total, axis=1, keepdims=True), 1e-12)


@cache
def drawn_mesh(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
  """The vertices, the triangles and the vertex normals to draw, and the size of the box around the full mesh."""
  vertices, faces = read_obj(path.read_text())
  size = np.ptp(vertices, axis=0)
  if len(vertices) > DRAWN_VERTICES:
    vertices, faces = merge_vertices(vertices, faces, DRAWN_CELLS)
  # The two sides of a thin sheet can share their vertices and would flicker. Keep the same side over the whole sheet.
  corners = vertices[faces]
  facing = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0]) @ [0.48, 0.60, 0.64]
  faces = faces[np.argsort(-facing, kind="stable")]
  _, first = np.unique(np.sort(faces, axis=1), axis=0, return_index=True)
  vertices, faces, normals = shade(vertices, faces[first])
  return vertices.astype(np.float32), faces.astype(np.uint32), normals.astype(np.float32), size
