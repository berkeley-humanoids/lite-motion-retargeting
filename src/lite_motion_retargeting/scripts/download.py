"""Fetch a source into its folder: `uv run download --dataset <source>`.

LAFAN1 downloads from Ubisoft. BONES-SEED and RoboMoCap download from the Hugging Face Hub (SEED is gated: accept its
terms and log in first). OMOMO has no direct download: put its tarball in the folder first, and this unpacks it.
"""

from dataclasses import dataclass
from pathlib import Path

import tyro

from ..sources import SOURCES


@dataclass
class Download:
  """Download options.

  Attributes:
    dataset: The source: lafan1, seed, robomocap or omomo.
    root: The source folder. Default: `.cache/<dataset>`.
  """

  dataset: str
  root: Path | None = None


def main() -> None:
  options = tyro.cli(Download)
  root = options.root or Path(".cache") / options.dataset
  root.mkdir(parents=True, exist_ok=True)
  SOURCES[options.dataset].download(root)
  print(f"{options.dataset}: {len(SOURCES[options.dataset].takes(root))} takes in {root}")
