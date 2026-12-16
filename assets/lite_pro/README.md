# Lite Pro asset of omniroto

The robot that omniroto retargets to. It holds the robot model, the surface slots that omniroto matches to the human
body, and the SOMA binding of those slots. `roto.load_robot("assets/lite_pro")` loads it.

| File | What it holds |
| --- | --- |
| `lite_pro_retarget.xml` | MJCF: free root joint, joint ranges and velocity limits, 33 convex-hull colliders, hand hulls, floor samples |
| `lite_pro_visual.xml` | MJCF of the viewer: the bodies and joints of `lite_pro_retarget.xml`, the visual meshes of the hands, no colliders |
| `retarget_slots.npz` | 426 surface slots on 28 bodies, at the bind pose (the zero pose) |
| `soma_targets.npz` | The SOMA mesh point and normal of each slot; robot height 1.448 m, which the bridge replaces with `ROBOT_STATURE` |
| `meshes/` | Visual STL meshes |
| `lite_pro.urdf` | The URDF that the joint limits come from |

## How it was built

From lite_description `adfa06d` with the `relaxed` hands, with the tools of the omniroto source checkout at commit
`b15fb49`. The model of that commit is the 2026-12-14 CAD export of `lite_pro`. In the A pose, the reference pose of
lite_description, each link frame is parallel to the root frame: x forward, y left, z up. Joint zero is the T pose. The
relaxed hand is rigid: the body `<side>_relaxed_hand` hangs from the mount frame `<side>_hand_mount` of the `<side>_hand`
link. The links between the waist joints have no parts, so `waist_yaw` and `waist_roll` have no mesh, no collider and no
slots. In the zero pose, the arms point 10 degrees back from the lateral axis, because the shoulder pitch axis of the CAD
tilts.

1. `python tools/make_lite_pro.py <lite_pro_relaxed.xml> <lite_description>/lite_description/robots/lite_pro/urdf/lite_pro.urdf
   assets/lite_pro`, where `<lite_pro_relaxed.xml>` is the file of `lite_description.get_mjcf_path("lite_pro",
   hand="relaxed")`: writes `lite_pro_retarget.xml` and `lite_pro_visual.xml`. The next steps change only
   `lite_pro_retarget.xml`.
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

Step 6 used one seed. omniroto ships the best of seeds 0 to 4 for its own robots, so a rebind with five seeds can give a
better binding.
