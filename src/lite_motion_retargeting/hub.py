from pathlib import Path
from typing import NamedTuple

from . import REPO_ROOT

VIEWER: str = "https://rerun.io/viewer?url="

CARD_ROOT: Path = REPO_ROOT / "cards"


class HubDataset(NamedTuple):
    repo_id: str
    sources: tuple[str, ...]
    card: Path
    private: bool = False
    # Each motion embeds the robot geometry. Otherwise the motions share assets/<robot>.rrd.
    geometry: bool = True


# The Space lists the Hub datasets in this order.
HUB_DATASETS: dict[str, HubDataset] = {
    "lafan1": HubDataset(
        repo_id="Berkeley-Humanoids/Lite-LAFAN1-Dataset",
        sources=("lafan1bvh",),
        card=CARD_ROOT / "lafan1.md",
        private=True,
    ),
    "kimodo": HubDataset(
        repo_id="Berkeley-Humanoids/Lite-Kimodo-Dataset",
        sources=("kimodo", "kimodolh2", "kimodolh3"),
        card=CARD_ROOT / "kimodo.md",
        geometry=False,
    ),
}

SPACE_REPO_ID: str = "Berkeley-Humanoids/Lite-Motions"
SPACE_CARD: Path = CARD_ROOT / "space.md"


def hub_dataset_of(source: str) -> HubDataset | None:
    holders = [dataset for dataset in HUB_DATASETS.values() if source in dataset.sources]
    if len(holders) > 1:
        raise ValueError(f"{len(holders)} Hub datasets hold {source!r}. A source goes to one at most.")
    return holders[0] if holders else None


def repo_dir(layer: str, source: str) -> str:
    return f"{layer}/{source}"


def layer_url(source: str, robot: str) -> str | None:
    # The web viewer cannot read a private repo or draw a motion without its geometry.
    dataset = hub_dataset_of(source)
    if dataset is None or dataset.private or not dataset.geometry:
        return None
    return f"https://huggingface.co/datasets/{dataset.repo_id}/resolve/main/{repo_dir(robot, source)}/"
