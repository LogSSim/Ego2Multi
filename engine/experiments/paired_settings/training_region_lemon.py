"""Freeze the measured static hoop center and physically replay the original per-arm controls."""
from concurrent.futures import ProcessPoolExecutor
import xml.etree.ElementTree as ET
import h5py
import numpy as np
from settings import ARMS,BANK_LEMON,CAL,OUT,SCENE,read,write,sha
from setting49 import MENAGERIE,LEMON_PARENT,LEMON_SOURCE
from eval_embodiment import make_env
from embodiment_waypoints import WaypointProfile,grasp_rotation,grasp_waypoints,replay_waypoints
from eval_camera_mix import LEMON_SEED
from eval_rollout import Trial

BOX=OUT/'lemon_stack_diagnosis_20261203/training_region'
ROOT=BOX/'lemon'
FOLDER=ROOT/'scene'
BANK=ROOT/'lemon100.json'
DEMO=LEMON_SOURCE/'episode_20261112_163618_958226_93cbe6.h5'
PROFILES=LEMON_PARENT/'waypoint_profiles.json'
def place_scene():
    FOLDER.mkdir(parents=True,exist_ok=True)
    for name in ('assets','trajectory.npz'):
        if not (FOLDER/name).exists():(FOLDER/name).symlink_to(SCENE/name)
    raw=read(BOX/'audit/ring_geometry.json')
    meta=read(SCENE/'reconstruction.json');xy=np.array(raw['median_m'])
    old=np.array(meta['ring']['center_marker_xy_m']);d=xy-old
    lo,hi=raw['bounds_m'];assert np.all((xy>=lo)&(xy<=hi)) and raw['available']==49 and np.linalg.norm(d)<.02
    points=np.array(meta['ring']['centerline_m']);points[:,:2]+=d
    meta['ring'].update(center_marker_xy_m=xy.tolist(),centerline_m=points.tolist())
    tree=ET.parse(SCENE/'scene.xml');world=tree.find('worldbody')
    blue=world.find("geom[@name='blue_ring']");pos=np.fromstring(blue.get('pos','0 0 0'),sep=' ');pos[:2]+=d
    blue.set('pos',' '.join(map(str,pos)))
    rims=[e for e in world.findall('geom') if e.get('name','').startswith('rim_')]
    assert len(rims)==len(points)
    for e in rims:
        coords=np.fromstring(e.get('fromto'),sep=' ').reshape(2,3);coords[:,:2]+=d
        e.set('fromto',' '.join(map(str,coords.ravel())))
    temp=FOLDER/'scene.xml.tmp';tree.write(temp,encoding='utf-8');temp.replace(FOLDER/'scene.xml')
    write(FOLDER/'reconstruction.json',meta)
    origin=read(BANK_LEMON)
    write(BANK,dict(positions_m=origin['positions_m'],ring_xy_m=xy.tolist(),parent_ring_xy_m=old.tolist(),
                    translation_m=d.tolist(),scene_xml_sha256=sha(FOLDER/'scene.xml'),scene_meta_sha256=sha(FOLDER/'reconstruction.json'),
                    original_spawn_bank_sha256=sha(BANK_LEMON),reference_sources=raw['available']))
def reference(job):
    robot,indices=job
    poses_file=h5py.File(DEMO)
    with poses_file as f:
        poses=f['T_marker_grasp'][:];grasp=f['grasp_state'][:].astype(bool);axis=f['T_marker_lemon_replay'][0,:2,0]
    prof=WaypointProfile(**read(PROFILES)[robot]);ori=grasp_rotation(poses[np.flatnonzero(grasp)[0],:3,:3],axis,prof.tilt_deg)
    env=make_env(FOLDER,CAL,MENAGERIE,robot,None,'single_axis')
    try:
        bank=read(BANK);np.testing.assert_allclose(env.ring,bank['ring_xy_m'],rtol=0,atol=1e-12)
        pts=np.array(bank['positions_m']);env.controller.reference=poses[8::8];out={}
        for i in indices:
            plan=grasp_waypoints(env,pts[i],ori,prof)
            if prof.route_ik:
                env.controller.reference=plan.ik_reference(poses[0]);env.controller.reset_q=None
            trial=Trial(env,i,pts[i],poses[0],LEMON_SEED);replay_waypoints(env,trial,poses[0],plan,prof)
            r=trial.report(env);assert not trial.data.warning.number.any()
            out[i]=dict(success=bool(r['success']),lift_mm=r['max_lift_mm'],stable_s=r['stable_release_s'])
            env.controller.commanded_joints.pop(id(trial.data),None)
        return robot,out
    finally:env.close()
def main():
    place_scene()
    jobs=[(r,list(range(i,i+10))) for r in ARMS for i in range(0,100,10)];scores={a:{} for a in ARMS}
    with ProcessPoolExecutor(12) as pool:
        for arm,rr in pool.map(reference,jobs):scores[arm].update(rr)
    assert all(len(rr)==100 for rr in scores.values());rates={a:sum(r['success'] for r in rr.values()) for a,rr in scores.items()}
    write(ROOT/'reference.json',dict(per_100=rates,passed=min(rates.values())>=85,placements_sha256=sha(BANK),
          demonstration_sha256=sha(DEMO),calibration_sha256=sha(PROFILES),records=scores))
    assert min(rates.values())>=85,rates
    print(rates,flush=True)
if __name__=='__main__':main()
