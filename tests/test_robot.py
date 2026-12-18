import xml.etree.ElementTree as ET

import lite_description
import mujoco
import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from scipy.spatial.transform import Rotation

from lite_motion_retargeting.robot import lite_pro, robot_dir
from lite_motion_retargeting.s0 import Kinematics


@pytest.fixture(scope="module")
def models():
  visual = mujoco.MjModel.from_xml_path(str(robot_dir() / "lite_pro_visual.xml"))
  return Kinematics(str(robot_dir() / "lite_pro_retarget.xml")), visual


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


def test_composed_model_keeps_lite_description(models):
  ours = models[0].model
  theirs = mujoco.MjModel.from_xml_string(ET.tostring(lite_pro(), encoding="unicode"))
  assert [ours.body(i).name for i in range(ours.nbody)] == [theirs.body(i).name for i in range(theirs.nbody)]
  for field in ("body_parentid", "body_pos", "body_quat", "body_mass", "body_inertia", "body_ipos", "body_iquat"):
    np.testing.assert_array_equal(getattr(ours, field), getattr(theirs, field))
  assert ours.jnt_type[0] == mujoco.mjtJoint.mjJNT_FREE
  for field in ("jnt_bodyid", "jnt_axis", "jnt_pos", "jnt_range"):
    np.testing.assert_array_equal(getattr(ours, field)[1:], getattr(theirs, field))
  colliders = ours.geom_group == 3
  assert colliders.sum() == 33 and (ours.geom_type[colliders] == mujoco.mjtGeom.mjGEOM_MESH).all()
  urdf = ET.parse(lite_description.get_urdf_path("lite_pro")).getroot()
  for joint in urdf.iter("joint"):
    if (limit := joint.find("limit")) is not None:
      velocity = ours.numeric(f"velocity_limit/{joint.get('name')}").data[0]
      assert velocity == min(float(limit.get("velocity")), 20.0)
