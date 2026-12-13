"""A SEED take gives the targets from the human layer that omniroto gives from its BVH file. Needs the SEED data."""

from pathlib import Path

import numpy as np
import pytest
from roto.datasets import soma as soma_reader

from lite_motion_retargeting import retarget
from lite_motion_retargeting.human import matrices
from lite_motion_retargeting.layers import motion_properties, read_human, write_human
from lite_motion_retargeting.recording import open_recording, read_recording
from lite_motion_retargeting.sources import seed

ROOT = Path(".cache/seed")


@pytest.mark.skipif(not (ROOT / "soma_uniform").exists() or not retarget.SOMA_RIG.exists(), reason="no SEED data")
def test_soma_targets_match_omniroto(tmp_path: Path):
  robot = retarget.load_robot()
  for path in seed.takes(ROOT)[:2]:
    take = seed.read_take(path, ROOT)
    with open_recording(
      tmp_path, "human", path.stem, {"motion": motion_properties("seed", take.human, None, take.labels, 0.0)}
    ) as stream:
      write_human(stream, take.human, None)
    human, _ = read_human(read_recording(tmp_path / "human" / f"{path.stem}.rrd"))
    mine = retarget.soma_clip(human.names, matrices(human.quat), human.pos.astype(np.float64), robot)
    # At this output rate, omniroto plays the source frames themselves.
    scale = float(soma_reader.bound_rig(robot, retarget.SOMA_RIG)["smpl_scale"])
    reference = soma_reader.load_clip(path, robot, retarget.SOMA_RIG, human.fps / np.sqrt(scale))
    # omniroto reads the BVH in float32, and the recording stores float32.
    np.testing.assert_allclose(mine.source.targets, reference.source.targets, atol=2e-6)
    np.testing.assert_allclose(mine.source.toe, reference.source.toe, atol=2e-6)
    assert mine.info["source_floor"]["z0"] == pytest.approx(reference.info["source_floor"]["z0"], abs=1e-6)
