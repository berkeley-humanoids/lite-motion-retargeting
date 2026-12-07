import json
import os
import shutil
from collections import Counter
from pathlib import Path
from urllib.parse import quote

import tyro
from huggingface_hub import CommitOperationAdd, DatasetCard, HfApi, SpaceCard
from huggingface_hub.errors import RepositoryNotFoundError
from rerun.chunk import RrdReader

from .. import DATASET_ROOT, SITE_ROOT
from ..browser import build as build_site
from ..hub import HUB_DATASETS, SPACE_CARD, SPACE_REPO_ID, VIEWER, repo_dir
from ..sources import source_of
from ..store import BASE_LAYER

WEB_DIR: str = "web"

# Hard links need the same file system, so the stage is in the store.
STAGE_ROOT: Path = DATASET_ROOT / "hub"

FOLDER_FILES: int = 10_000

PAGE_FILES: tuple[str, ...] = ("index.html", "app.js", "style.css")

# Git does not track the character. A commit only adds files, so the Space keeps the
# character of an earlier publish.
CHARACTER: str = "character.vrm"

MOTIONS_MARKER: str = "<!-- motions -->"


def publish(
    datasets: tuple[str, ...] = tuple(HUB_DATASETS),
    clear: bool = False,
    dry_run: bool = False,
) -> None:
    """Upload ``datasets`` to their Hub repos, then the motion browser to its Space.

    Args:
        datasets: Names in ``hub.HUB_DATASETS``. With no name, only the page goes up.
        clear: Delete the repo files that this upload does not replace.
        dry_run: Write ``dataset/hub/<name>/`` and print a summary, but upload nothing.
    """
    unknown = sorted(set(datasets) - set(HUB_DATASETS))
    if unknown:
        raise SystemExit(f"Unknown Hub datasets {unknown}. Choose from {sorted(HUB_DATASETS)}.")
    api = HfApi()
    for name in datasets:
        publish_dataset(api, name, clear, dry_run)
    publish_page(api, dry_run)


def publish_dataset(api: HfApi, name: str, clear: bool, dry_run: bool) -> None:
    dataset = HUB_DATASETS[name]
    layers = sorted(path for path in DATASET_ROOT.glob("*/*.rrd") if source_of(path) in dataset.sources)
    motions = [path for path in layers if path.parent.name != BASE_LAYER]
    if not motions:
        raise SystemExit(f"No motions of {', '.join(dataset.sources)} in {DATASET_ROOT}. Run `uv run retarget` first.")
    if dataset.geometry and not _has_geometry(motions[0]):
        raise SystemExit(
            f"{motions[0]} has no robot geometry, so the Rerun web viewer cannot draw it. "
            f"Retarget the sources of {name!r} again: `uv run retarget` writes the geometry for a "
            "source of a Hub dataset with geometry."
        )

    files = {f"{repo_dir(path.parent.name, source_of(path))}/{path.name}": path for path in layers}
    files |= {f"blueprints/{path.name}": path for path in DATASET_ROOT.glob("blueprints/*.rbl")}
    if not dataset.geometry:
        files |= {f"assets/{path.name}": path for path in DATASET_ROOT.glob("assets/*.rrd")}
    folders = Counter(repo_path.rsplit("/", 1)[0] for repo_path in files if "/" in repo_path)
    full = [folder for folder, count in folders.items() if count > FOLDER_FILES]
    if full:
        raise SystemExit(f"The Hub takes at most {FOLDER_FILES} files in a directory, and {full} hold more.")

    stage = STAGE_ROOT / name
    shutil.rmtree(stage, ignore_errors=True)
    for repo_path, path in files.items():
        (stage / repo_path).parent.mkdir(parents=True, exist_ok=True)
        os.link(path, stage / repo_path)
    # DatasetCard parses the front matter, so a broken card fails here, not on the Hub.
    card = dataset.card.read_text().replace(MOTIONS_MARKER, _motion_index(motions, dataset.repo_id))
    DatasetCard(card).save(stage / "README.md")
    build_site(sources=list(dataset.sources), out=stage / WEB_DIR)

    staged = [path for path in stage.rglob("*") if path.is_file()]
    size_gb = sum(path.stat().st_size for path in staged) / 1e9
    print(f"{name}: {len(staged)} files, {size_gb:.2f} GB -> {dataset.repo_id}"
          f"{' (private)' if dataset.private else ''}")
    for folder, count in sorted(folders.items()):
        print(f"  {folder}/  {count}")
    print(f"  {WEB_DIR}/  {sum(1 for path in staged if path.relative_to(stage).parts[0] == WEB_DIR)}")
    if dry_run:
        return

    api.create_repo(dataset.repo_id, repo_type="dataset", private=dataset.private, exist_ok=True)
    # create_repo does not change the visibility of a repo that exists.
    api.update_repo_settings(dataset.repo_id, repo_type="dataset", private=dataset.private)
    api.upload_folder(
        repo_id=dataset.repo_id,
        repo_type="dataset",
        folder_path=stage,
        # The Hub keeps .gitattributes, though "*" matches it.
        delete_patterns="*" if clear else None,
        commit_message=f"Publish {len(layers)} layer files from Lite-Motion-Retargeting",
    )
    print(f"Pushed to https://huggingface.co/datasets/{dataset.repo_id}")


def publish_page(api: HfApi, dry_run: bool) -> None:
    collections = []
    for name, dataset in HUB_DATASETS.items():
        try:
            revision = api.dataset_info(dataset.repo_id).sha
        except RepositoryNotFoundError:
            print(f"  {name}: {dataset.repo_id} is not on the Hub, so the page leaves it out")
            continue
        # Pin the commit, so the index and the packs come from the same publish.
        url = f"https://huggingface.co/datasets/{dataset.repo_id}/resolve/{revision}/{WEB_DIR}/"
        collections.append({"url": url, "private": True} if dataset.private else {"url": url})

    # The Hub lists the Space on the page of each dataset that the card links.
    card = SpaceCard(SPACE_CARD.read_text())
    card.data.datasets = [dataset.repo_id for dataset in HUB_DATASETS.values() if not dataset.private]
    files = {
        "README.md": str(card).encode(),
        "collections.json": json.dumps(collections, indent=2).encode(),
        **{name: str(SITE_ROOT / name) for name in PAGE_FILES},
    }
    if (SITE_ROOT / CHARACTER).exists():
        files[CHARACTER] = str(SITE_ROOT / CHARACTER)
    print(f"page: {', '.join(files)} -> {SPACE_REPO_ID}")
    print(f"  {len(collections)} collections: " + ", ".join(c["url"] for c in collections))
    if dry_run:
        return

    api.create_repo(SPACE_REPO_ID, repo_type="space", space_sdk="static", exist_ok=True)
    api.create_commit(
        repo_id=SPACE_REPO_ID,
        repo_type="space",
        operations=[
            CommitOperationAdd(path_in_repo=path, path_or_fileobj=data) for path, data in files.items()
        ],
        commit_message="Publish the motion browser from Lite-Motion-Retargeting",
    )
    print(f"Pushed the page to https://huggingface.co/spaces/{SPACE_REPO_ID}")


def _motion_index(motions: list[Path], repo_id: str) -> str:
    rows = ["| Motion | View |", "|---|---|"]
    for path in motions:
        url = (f"https://huggingface.co/datasets/{repo_id}/resolve/main/"
               f"{repo_dir(path.parent.name, source_of(path))}/{path.name}")
        rows.append(f"| `{path.stem}` | [Open in Rerun]({VIEWER}{quote(url, safe='')}) |")
    return "\n".join(rows)


def _has_geometry(path: Path) -> bool:
    return any("/visual_geometries/" in chunk.entity_path for chunk in RrdReader(path).stream())


def main() -> None:
    tyro.cli(publish)
