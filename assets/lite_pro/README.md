# Lite Pro asset of omniroto

The data that omniroto needs in addition to the `lite_pro` model of lite_description. The model, its meshes and its URDF
come from the lite_description package. `robot.robot_dir()` composes the omniroto asset folder `.cache/lite_pro` from
the files below and the model with the `relaxed` hands. Then `roto.load_robot` loads that folder.

| File | What it holds |
| --- | --- |
| `retarget_geoms.xml` | The geoms that the omniroto tools added to the model: 33 convex-hull colliders and the visual hand meshes of the relaxed hand bodies |
| `retarget_slots.npz` | 426 surface slots on 28 bodies, at the bind pose (the zero pose), and 4,270 floor samples |
| `soma_targets.npz` | The SOMA mesh point and normal of each slot; robot height 1.448 m, which the bridge replaces with `ROBOT_STATURE` |

The composed folder holds two models:

| File | What it holds |
| --- | --- |
| `lite_pro_retarget.xml` | MJCF of the solver: free root joint, velocity limits min(URDF, 20 rad/s), the geoms of `retarget_geoms.xml` in place of the capsule colliders |
| `lite_pro_visual.xml` | MJCF of the viewer: free root joint, the visual meshes, no colliders |

The slots, the binding and the hulls hold points in the body frames. `retarget_geoms.xml` records the lite_description
commit that they were built on, and a hash of the body tree: body frames, joints and contact excludes. If an update of
lite_description changes the body tree, `robot_dir()` stops with an error. Then rebuild the files as below.

## How it was built

From lite_description `adfa06d` with the `relaxed` hands, with the tools of the omniroto source checkout at commit
`b15fb49`. The model of that commit is the 2026-12-14 CAD export of `lite_pro`. In the A pose, the reference pose of
lite_description, each link frame is parallel to the root frame: x forward, y left, z up. Joint zero is the T pose. The
relaxed hand is rigid: the body `<side>_relaxed_hand` hangs from the mount frame `<side>_hand_mount` of the `<side>_hand`
link. The links between the waist joints have no parts, so `waist_yaw` and `waist_roll` have no mesh, no collider and no
slots. In the zero pose, the arms point 10 degrees back from the lateral axis, because the shoulder pitch axis of the CAD
tilts.

1. `python tools/make_lite_pro.py <work>`: writes `lite_pro_retarget.xml`, its meshes and `lite_pro.urdf` from the
   installed lite_description into the folder `<work>`. Steps 2 to 6 change only `lite_pro_retarget.xml`.
2. `tools/write_urdf_limits.py lite_pro_retarget.xml lite_pro.urdf`: 34 joint ranges and velocity limits from the URDF.
   Then cap each velocity limit at 20 rad/s (min(URDF, 20)). The cap changes 16 joints: shoulders, elbows, wrists and
   ankle roll.
3. `tools/build_retarget_slots.py lite_pro --model lite_pro_retarget.xml --foot-bodies left_foot right_foot
   --center-body waist_yaw`: 4,392 floor samples.
4. `tools/build_hand_hull.py lite_pro left_relaxed_hand right_relaxed_hand`: one hull per hand, of the `<side>_hand`
   link and the relaxed hand, in place of the capsules of the relaxed hand. 4,270 floor samples remain.
5. `tools/build_colliders.py lite_pro_retarget.xml --jobs 32`: 33 convex hulls.
6. `tools/bind_robot.py lite_pro <soma_rig.npz> --seed 0` (Python 3.12, CPU, about 5 min): 426 slots on 28 bodies.
   Robot height 1.448 m.
7. `python tools/retarget_geoms.py <work>/lite_pro_retarget.xml`: writes `retarget_geoms.xml` and makes sure that the
   composed `lite_pro_retarget.xml` compiles to the same MuJoCo model as the built one. Then copy `retarget_slots.npz`
   and `soma_targets.npz` of step 6 to this folder.

Steps 2 to 6 use the tools in `tools/` of omniroto. Step 6 used one seed. omniroto ships the best of seeds 0 to 4 for
its own robots, so a rebind with five seeds can give a better binding.
