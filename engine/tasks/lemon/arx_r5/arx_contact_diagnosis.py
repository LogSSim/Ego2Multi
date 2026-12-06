from pathlib import Path
import sys
import h5py
import mujoco
import numpy as np
from scipy.spatial.transform import Rotation
from arx_r5_experiment import register_arx_r5
from embodiment_scene import LEMON_OFFSET_TCP_M, TCP_SITE, GRASP_JAW_KEY, OPEN_JAW_KEY
from embodiment_waypoints import WaypointProfile, grasp_rotation, grasp_waypoints, replay_waypoints
from eval_camera_mix import LEMON_SEED
from eval_embodiment import make_env
from eval_rollout import Trial

model = Path(sys.argv[1])
height_offset = float(sys.argv[2]) if len(sys.argv)>2 else 0.
register_arx_r5(model, [-.52,.49,0.], -38, True)
env=make_env(Path('/opt/ego2multi/workspace/others/humanego/camera_marker_rgb_20261126/realsense_1057/scene'),Path('/opt/ego2multi/workspace/others/humanego/two_head_marker_ICT_20261125/eval_fix_calibration_20261125.json'),Path('/opt/ego2multi/workspace/data/humanego/menagerie_79a68d4'),"arx_r5",None,"single_axis")
arm=env.controller
profile = WaypointProfile(tilt_deg=40, grasp_height_offset_mm=height_offset)
print("jaw presets",arm.jaw_presets,"friction",env.model.geom_friction[list(env.jaws)],"fruit",env.model.geom_friction[env.fruit],flush=True)
with h5py.File('/opt/ego2multi/workspace/data/humanego/two_head_marker_ICT_20261125/episode_20261112_163618_958226_93cbe6.h5') as demo:
 poses=demo["T_marker_grasp"][:]
 close=np.flatnonzero(demo["grasp_state"][:])[0]
 lemon_axis=demo["T_marker_lemon_replay"][0,:2,0]
ori=grasp_rotation(poses[close,:3,:3],lemon_axis,profile.tilt_deg)
class Inspect(Trial):
    def advance(self, env, xyz, rotation, grasp, **kwargs):
        previously = self.grasp
        super().advance(env, xyz, rotation, grasp, **kwargs)
        data = self.data
        actual = env.hand_pose(data)
        hand_pinch = actual[:3,3] + actual[:3,:3] @ LEMON_OFFSET_TCP_M
        if grasp != previously or abs(xyz[2]-wp.pick[2])<.003 or (self.frames%6==0 and grasp):
            contacts=[]
            for i,c in enumerate(data.contact):
                if c.efc_address<0: continue
                a,b=map(int,c.geom)
                if set((a,b)) & (env.hand_geoms|{env.fruit}):
                    n=np.zeros(6)
                    mujoco.mj_contactForce(env.model,data,i,n)
                    name=lambda j:env.model.geom(j).name
                    contacts.append((name(a),name(b),round(n[0],2),np.round(c.frame[:3],2).tolist(),np.round(1e3*(c.pos-self.fruit.qpos[:3]),1).tolist()))
            mm=lambda x:np.round(x*1e3,2)
            e=Rotation.from_matrix(actual[:3,:3].T@rotation).as_rotvec()
            print(f"{self.frames:3d} {grasp} wp z {xyz[2]:.3f} err {mm(actual[:3,3]-xyz)} ang deg {np.round(np.rad2deg(e),1)} pinch fruit {mm(hand_pinch-self.fruit.qpos[:3])} fruit move {mm(self.fruit.qpos[:3]-self.settled)} jaw {mm(data.qpos[arm.jaw_qpos])} gap ctrl{data.ctrl[arm.gripper]:.3f} {contacts}",flush=True)
for i,xy in enumerate(([-.3667,.1944],[-.2052,.3456])):
 wp=grasp_waypoints(env,xy,ori,profile)
 arm.reference=wp.ik_reference(poses[0])
 arm.reset_q=None
 tr=Inspect(env,i,xy,poses[0],LEMON_SEED)
 info,_=replay_waypoints(env,tr,poses[0],wp,profile)
 print("result", tr.report(env), info,flush=True)
env.close()

