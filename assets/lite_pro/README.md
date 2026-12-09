# Lite Pro asset of omniroto

The robot that omniroto retargets to. It holds the robot model, the surface slots that omniroto matches to the human
body, and the SOMA binding of those slots. `roto.load_robot("assets/lite_pro")` loads it.

| File | What it holds |
| --- | --- |
| `lite_pro_retarget.xml` | MJCF: free root joint, fingers fixed at zero, joint ranges and velocity limits, 35 convex-hull colliders, hand hulls, floor samples |
| `retarget_slots.npz` | 426 surface slots on 29 bodies, at the bind pose (the zero pose, a T-pose) |
| `soma_targets.npz` | The SOMA mesh point and normal of each slot; robot height 1.428 m |
| `meshes/` | Visual STL meshes |
| `lite_pro.urdf` | The URDF that the joint limits come from |

## How it was built

From lite_description `287c9aa`, with the tools of the omniroto source checkout at commit `1f715f3` (omniroto 0.1.0).
The asset loads unchanged in omniroto 0.2.0.

1. `python tools/make_lite_pro.py <lite_description>/lite_pro/mjcf/lite_pro.xml assets/lite_pro`
2. `tools/write_urdf_limits.py lite_pro_retarget.xml lite_pro.urdf`: 34 joint ranges and velocity limits from the URDF.
   Then cap each velocity limit at 20 rad/s (min(URDF, 20)). The cap changes 16 joints: shoulders, elbows, wrists and
   ankle roll.
3. `tools/build_retarget_slots.py lite_pro --model lite_pro_retarget.xml --foot-bodies left_foot right_foot
   --center-body waist_yaw`: 4,582 floor samples.
4. `tools/build_hand_hull.py lite_pro left_hand right_hand`: one hull per hand, of the palm and the open fingers.
5. `tools/build_colliders.py lite_pro_retarget.xml --jobs 32`: 35 convex hulls. `neck_roll` has none.
6. `tools/bind_robot.py lite_pro <soma_rig.npz> --seed 0` (Python 3.12, CPU, about 12 min): 426 slots on 29 bodies.

Step 6 used one seed. omniroto ships the best of seeds 0 to 4 for its own robots, so a rebind with five seeds can give a
better binding.
