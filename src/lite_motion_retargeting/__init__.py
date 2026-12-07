# Quaternions are wxyz, unit norm, with w >= 0. A source loader converts xyzw once.
# MuJoCo sets the Lite joint order from the MJCF. Do not hardcode it.

from pathlib import Path

# The package needs an editable install, because it keeps its data in the clone.
REPO_ROOT: Path = Path(__file__).resolve().parents[2]

CACHE_ROOT: Path = REPO_ROOT / ".cache"

DATASET_ROOT: Path = REPO_ROOT / "dataset"

SITE_ROOT: Path = REPO_ROOT / "site"
