"""The solver and viewer agree on the moving robot geometry."""

import mujoco
import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from scipy.spatial.transform import Rotation

from lite_motion_retargeting.retarget import ROBOT
from lite_motion_retargeting.s0 import Kinematics


@pytest.fixture(scope="module")
def models():
  visual = mujoco.MjModel.from_xml_path(str(ROBOT / "lite_pro_visual.xml"))
  return Kinematics(str(ROBOT / "lite_pro_retarget.xml")), visual


@settings(max_examples=25, deadline=None)
@given(seed=st.integers(0, 2**32 - 1))
def test_viewer_hands_follow_solver_and_soles_are_lowest_vertices(models, seed):
  kin, visual = models
  rng = np.random.default_rng(seed)
  q = kin.model.qpos0.copy()
  q[3:7] = Rotation.random(rng=rng).as_quat(scalar_first=True)
  q[7:] = rng.uniform(*kin.model.jnt_range[1:].T)
  _, _, soles, _ = kin.run(q[None])
  viewer = mujoco.MjData(visual)
  viewer.qpos[:] = q
  mujoco.mj_kinematics(visual, viewer)
  for f, side in enumerate(("left", "right")):
    name = f"{side}_relaxed_hand"
    assert visual.body(name).geomnum[0] > 0
    np.testing.assert_allclose(viewer.body(name).xpos, kin.data.body(name).xpos, atol=1e-7)
    foot = kin.foot_ids[f]
    heights = kin.data.xpos[foot, 2] + kin.soles[f] @ kin.data.xmat[foot].reshape(3, 3)[2]
    np.testing.assert_allclose(soles[0, f, 2], heights.min(), atol=1e-12)
