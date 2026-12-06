from concurrent.futures import ProcessPoolExecutor
import itertools, json
from pathlib import Path
from types import SimpleNamespace

import h5py
import numpy as np
from scipy.spatial.transform import Rotation

from arx_r5_experiment import register_arx_r5
from calibrate_arx_r5 import PILOT_GRID
from embodiment_scene import build_model, jaw_geoms, ROBOTS, PREFIX, TABLE_MOUNT, MOUNT_YAW_DEG, LEMON_OFFSET_TCP_M
from embodiment_waypoints import WaypointProfile, grasp_rotation, grasp_waypoints
from eval_embodiment import ArmController
from eval_rollout import XY_BOUNDS

MODEL = Path("/opt/ego2multi/workspace/data/humanego/arx_r5_20261201/arx_r5_convex_fingers.xml")
SCENE = Path("/opt/ego2multi/workspace/others/humanego/camera_marker_rgb_20261126/realsense_1057/scene")
MENAGERIE = Path("/opt/ego2multi/workspace/data/humanego/menagerie_79a68d4")
DEMO = Path("/opt/ego2multi/workspace/data/humanego/two_head_marker_ICT_20261125/episode_20261112_163618_958226_93cbe6.h5")
OUTPUT = Path("/opt/ego2multi/workspace/others/humanego/lemon_arx_r5_20261201/calibration/mount_screen_v2.json")
STATE = {}
TILTS=(-75,-55,-35,-15,0,20,40,55,75,85)

def init():
    register_arx_r5(MODEL)
    meta = json.loads((SCENE/"reconstruction.json").read_text())
    model = build_model(SCENE, meta, MENAGERIE, "arx_r5", None)
    arm = ArmController(model, ROBOTS["arx_r5"])
    arm.ik_data.qpos[:] = arm.home.qpos
    env = SimpleNamespace(model=model, controller=arm, support=model.geom("support").id,
                          scene=SimpleNamespace(meta=meta), ring=np.asarray(meta["ring"]["center_marker_xy_m"]),
                          jaw_map={g: side for side in ROBOTS["arx_r5"].jaws
                                   for g in jaw_geoms(model, model.body(PREFIX+side).id)})
    with h5py.File(DEMO) as f:
        poses = f["T_marker_grasp"][:]
        close = np.flatnonzero(f["grasp_state"][:])[0]
        axis = f["T_marker_lemon_replay"][0,:2,0]
    initial = poses[0]
    starts = XY_BOUNDS[0] + PILOT_GRID[:5] * (XY_BOUNDS[1]-XY_BOUNDS[0])
    plans={}
    for tilt in TILTS:
        orientation = grasp_rotation(poses[close,:3,:3], axis, tilt)
        plans[tilt]=[grasp_waypoints(env, xy, orientation, WaypointProfile(tilt)).ik_reference(initial)
                     for xy in starts]
    rng=np.random.default_rng(9152)
    seeds=[arm.home.qpos[arm.qpos], arm.limits.mean(axis=1)]
    for filename in ("tilt_20.json","tilt_40.json"):
        data=json.loads(OUTPUT.with_name(filename).read_text())
        seeds.extend([r["initial_arm_joints"] for r in data["trials"][:2]])
    seeds.extend(rng.uniform(*arm.limits.T) for _ in range(10))
    STATE.update(arm=arm,initial=initial,plans=plans,seeds=np.unique(np.round(seeds,5), axis=0))

def transform(poses, mount, yaw, reverse):
    rotation=Rotation.from_euler("z", MOUNT_YAW_DEG-yaw, degrees=True).as_matrix()
    out=np.array(poses).copy()
    if reverse:
        flip=np.diag([-1,1,-1])
        offset=np.asarray(LEMON_OFFSET_TCP_M)
        out[...,:3,3]+=out[...,:3,:3]@(offset-flip@offset)
        out[...,:3,:3]=out[...,:3,:3]@flip
    out[...,:3,:3]=rotation @ out[...,:3,:3]
    out[...,:3,3]=(out[...,:3,3]-mount)@rotation.T+TABLE_MOUNT
    return out

def screen(data):
    mount,yaw,tilt,reverse=data
    arm=STATE["arm"]
    initial=transform(STATE["initial"],mount,yaw,reverse)
    solutions=[]
    for seed in STATE["seeds"]:
        _, q, pos, ang=arm.solve(seed, initial[:3,3],initial[:3,:3],iterations=60)
        if pos<=.002 and ang<=np.deg2rad(2) and not any(np.linalg.norm(q-p)<.05 for p in solutions):
            solutions.append(q)
        if len(solutions)>=3:
            break
    if not solutions:
        return dict(mount=mount,yaw=yaw,tilt=tilt,reverse=reverse,cost=[100000,100000],reachable=False)
    poses_all=np.array(STATE["plans"][tilt])[:,[3,5,7,9,11,15,17,19,21,23]]
    poses_all=transform(poses_all,mount,yaw,reverse)
    best=None
    for start in solutions:
        misses=0
        err=0.
        max_pos=0.
        max_angle=0.
        worst_joint_step=0.
        for plan in poses_all:
            q=start
            for pose in plan:
                _, q_next, pos, ang=arm.solve(q, pose[:3,3], pose[:3,:3], iterations=38)
                worst_joint_step=max(worst_joint_step,float(np.max(np.abs(q_next-q))))
                q=q_next
                err+=pos+.16*ang
                max_pos=max(max_pos,pos)
                max_angle=max(max_angle,ang)
                misses+=int(pos>.005 or ang>np.deg2rad(5))
        # A geometric preference for the existing mount among reachable candidates.
        offset=np.linalg.norm(np.array(mount)-TABLE_MOUNT)
        cost=[misses, float(err+.1*max(0.,worst_joint_step-.35)+.04*offset)]
        result=dict(mount=mount,yaw=yaw,tilt=tilt,reverse=reverse,cost=cost,reachable=True,
                    max_position_mm=1000*max_pos,max_angle_deg=np.rad2deg(max_angle),
                    worst_segment_joint_deg=np.rad2deg(worst_joint_step))
        if best is None or cost<best["cost"]:
            best=result
    return best

if __name__=="__main__":
    mounts_xy=[(-.60,.39),(-.57,.29),(-.57,.50),(-.52,.39),(-.52,.49),
               (-.50,.22),(-.47,.33),(-.47,.48),(-.46,.55),(-.43,.52),(-.40,.53),
               (-.34,.56),(-.26,.55),(-.37,.63),(-.46,.62),(-.44,.22),(-.56,.21)]
    mounts=[(*m,z) for m in mounts_xy for z in (0.,.08,.16,.24)]
    combos=list(itertools.product(mounts,(-38,55,135),TILTS,(False,True)))
    with ProcessPoolExecutor(max_workers=24,initializer=init) as pool:
        results=list(pool.map(screen,combos,chunksize=3))
    results.sort(key=lambda row:row["cost"])
    OUTPUT.write_text(json.dumps(results,indent=2)+"\n")
    for r in results[:16]:
        print(json.dumps(r),flush=True)

