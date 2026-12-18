from dataclasses import dataclass
from pathlib import Path
from typing import Annotated

import tyro

from ..sources import SOURCES


@dataclass
class Download:
  dataset: Annotated[str, tyro.conf.arg(help="The registered source name.")]
  root: Annotated[Path | None, tyro.conf.arg(help="The source folder. Default: `.cache/<dataset>`.")] = None


def main() -> None:
  options = tyro.cli(Download)
  root = options.root or Path(".cache") / options.dataset
  root.mkdir(parents=True, exist_ok=True)
  SOURCES[options.dataset].download(root)
  print(f"{options.dataset}: {len(SOURCES[options.dataset].takes(root))} takes in {root}")
