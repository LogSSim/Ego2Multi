from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import sys

import h5py
import numpy as np
from scipy.spatial.transform import Rotation

from eval_embodiment import make_env
from eval_rollout import FPS, Trial, XY_BOUNDS
from embodiment_scene import LEMON_OFFSET_TCP_M

base = Path("/opt/ego2multi/workspace/others/humanego")
scene = base/"camera_marker_rgb_20261126/realsense_1057/scene"
data = Path("/opt/ego2multi/workspace/data/humanego")
cal = base/"two_head_marker_ICT_20261125/eval_fix_calibration_20261125.json"
demo = data/"two_head_marker_ICT_20261125/episode_20261112_163618_958226_93cbe6.h5"
source = Path(sys.argv[1])
output = Path(sys.argv[2])

def evaluate(mode):
    starts = np.random.default_rng(251125).uniform(*XY_BOUNDS,(100,2))
    with h5py.File(demo) as file:
        poses=file["T_marker_grasp"][:]
    env=make_env(scene,cal,data/"menagerie_79a68d4","xarm7",None,mode)
    env.controller.reference=poses[8::8]
    raw = []
    try:
        for i in range(100):
            t=Trial(env,i,starts[i],poses[0],251125)
            with np.load(source/"xarm7"/"rigid"/mode/f"trace_{i:02}.npz") as f:
                actions=f["commands"]
                states=f["qpos"]
            first_xy=None
            beginning=0.
            for action in actions:
                pressed=bool(action[-1])
                if pressed and not t.grasp:
                    beginning=t.data.time
                    if first_xy is None:
                        h=env.hand_pose(t.data)
                        first_xy=float(1000*np.linalg.norm(
                            (h[:3,3]+h[:3,:3]@LEMON_OFFSET_TCP_M-t.fruit.qpos[:3])[:2]))
                env.controller.closed_grip_target=(
                    121*min(1.,(t.data.time-beginning+1./FPS)/(121./115.)) if pressed else None)
                t.advance(env,action[:3],Rotation.from_quat(action[3:7]).as_matrix(),pressed)
            err=np.abs(np.asarray(t.pose_trace)-states).max()
            raw.append(dict(**t.report(env),first_center_xy_mm=first_xy,max_qpos_delta=float(err)))
    finally:
        env.close()
    return mode,raw

if __name__=="__main__":
    with ProcessPoolExecutor(max_workers=2) as pool:
        groups=dict(pool.map(evaluate,("single_axis","dual_axis")))
    output.write_text(json.dumps(groups,indent=2)+"\n")
    for key, group in groups.items():
        print(key,sum(x["success"] for x in group),sum(x["lifted"] for x in group),
              sum(x["gripper_table_contact"] for x in group),max(x["max_qpos_delta"] for x in group))
