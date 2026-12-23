import numpy as np
import pytest
from roto.omni import body19
from test_mmd import write_character

from lite_motion_retargeting.human import Human, body19_joints
from lite_motion_retargeting.retarget import SOMA_RIG, body19_clip, load_robot, on_authored_floor, rest_floor
from lite_motion_retargeting.sources import mmd

pytestmark = pytest.mark.skipif(not SOMA_RIG.exists(), reason="needs the private SOMA rig")
DIP = 0.04


def test_a_dip_below_the_stage_does_not_lower_the_authored_floor(tmp_path):
  write_character(tmp_path / mmd.CHARACTER)
  tpose, _ = mmd.rest_pose(mmd.read_vrm(tmp_path / mmd.CHARACTER))
  shown = [index for index, name in enumerate(mmd.NAMES) if mmd._kind(name) not in mmd.HIDDEN]
  rest, frames = tpose[shown], 200
  pos = np.repeat(rest[None], frames, axis=0)
  pos[:20, :, 2] -= DIP
  quat = np.tile([1.0, 0.0, 0.0, 0.0], (frames, len(shown), 1))
  names = [mmd.NAMES[index] for index in shown]
  parents, filled = np.full(len(shown), -1), np.zeros(frames, dtype=bool)
  human = Human("mmd", names, parents, rest, quat[0], 50.0, pos, quat, filled)
  robot, joints = load_robot(), body19_joints(human, body19.BODIES)
  z0 = rest_floor(rest[joints], robot)
  scale = float(body19.soma_reader.bound_rig(robot, SOMA_RIG)["smpl_scale"])
  scale /= body19.rest_skin(body19.soma_reader.bound_rig(robot, SOMA_RIG), rest[joints])[2]
  clip = body19_clip(human, None, 0, frames, np.arange(frames, dtype=float), joints, scale, robot, {})
  assert clip.info["source_floor"]["z0"] == pytest.approx(z0 - DIP, abs=2e-3)
  fixed = on_authored_floor(clip, z0)
  feet = np.isin(robot.slots["body_names"], robot.slots["foot_body_names"])
  assert fixed.source.targets[50, feet, 2].min() == pytest.approx(0.0, abs=1e-6)
  assert fixed.source.toe[50, 0, 2] == pytest.approx(clip.source.toe[50, 0, 2] - scale * DIP, abs=2e-3)
  assert fixed.info["source_floor"]["z0"] == z0
