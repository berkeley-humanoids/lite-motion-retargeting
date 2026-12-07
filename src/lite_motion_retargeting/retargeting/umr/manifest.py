"""Usage, in the UMR clone:
    uv run --project <this repo> python -m lite_motion_retargeting.retargeting.umr.manifest \\
        <robot config> <batch config> <motion dir>
"""

import json
import subprocess
import sys
from pathlib import Path

from ...robots import model_hash


def main() -> None:
    robot_config, batch_config, motion_dir = (Path(arg) for arg in sys.argv[1:4])
    robot = json.loads(robot_config.read_text())
    xml = (robot_config.parent / robot["robot"]["xml"]).resolve()
    manifest = {
        "robot_model": model_hash(xml),
        "umr_commit": subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip(),
        "robot_config": robot,
        "batch_config": json.loads(batch_config.read_text()),
        "motions": len(list(motion_dir.glob("*.npz"))),
    }
    (motion_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(f"{motion_dir / 'manifest.json'}: model {manifest['robot_model']}, {manifest['motions']} motions")


if __name__ == "__main__":
    main()
