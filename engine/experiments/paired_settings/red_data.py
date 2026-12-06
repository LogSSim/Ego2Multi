"""Re-render the three dual-camera token layouts on the archived physical rollouts."""
from concurrent.futures import ProcessPoolExecutor,as_completed
from types import SimpleNamespace
import sys
from pathlib import Path
import cv2,h5py,numpy as np
from settings import ARMS,base,read,write,sha,SCENE,CAL,META,RULE
from setting49 import RED_DATA,RED_OUT,RED_OLD,RED_NEW,MENAGERIE
sys.path.insert(0,'/opt/ego2multi/workspace/code/HumanEgo/lemon_right_rgbd_benchmark_20261130/preours/two_head_marker_ict')
import embodiment_scene
from native_red import NativeRedRig
from red_observations import camera_setup,RedRig,paint_patch,new_poses
from probe_native_red import locate
from priority_sensors import red_view,pick,depth_image

def source(setting):
    return RED_DATA/('native_four_20261201/training_views' if setting=='four' else 'replays_scale_matched')
def scene_for(setting,folder,name):
    receipt=read(folder/'receipts'/(name+'.json'))
    if setting=='four':
        return Path(read(folder/'manifest.json')['prep']['scene']),receipt['robot'],receipt['source_capture']
    episode=receipt['episode']
    return locate(RED_OLD,RED_NEW,episode),'free_gripper',episode
def rig_for(setting,scene,robot):
    setup=camera_setup(CAL,SCENE/'reconstruction.json')
    if setting=='free':
        return RedRig(scene,setup)
    path=RED_OUT/'native_four_20261201/control'
    return NativeRedRig(scene,robot,MENAGERIE,read(path/'geometry.json')['offset_m'],setup,
                        reset_q=np.array(read(path/(robot+'.json'))['reset_joints']))
def group(job):
    setting,names=job
    cv2.setNumThreads(1)
    folder=source(setting); output=base('red',setting)/'marker'
    scene,robot,_=scene_for(setting,folder,names[0])
    env=rig_for(setting,scene,robot)
    stats=tuple(np.array(read(META)['dataset_stats']['pos'][key],'f4') for key in ('mean','std'))
    try:
        for name in names:
            dest=output/(name+'.h5')
            if dest.exists(): continue
            src=folder/(name+'.h5')
            with h5py.File(src) as original,h5py.File(dest.with_suffix('.partial'),'w') as f:
                for key in original:
                    if key not in ('ict','mask','uv','visibility','object_valid'):
                        original.copy(key,f)
                ict,mask,uv,vis,valid=[original[key][:] for key in ('ict','mask','uv','visibility','object_valid')]
                rows=original['frames'][:]; states=original['qpos'][:];cmd=original['commands'][:]
                board=original['board_true'][:]; inv=np.linalg.inv(original['board_est'][:])
                env.set_board(board); boxes=original['front_patch'][:]
                track=np.full((len(rows),4,2),-1,'i1')
                all_seen=np.zeros((len(rows),4,2,2),bool)
                for j,idx in enumerate(rows):
                    env.set_qpos(states[idx]);hand=env.hand_pose(env.data);grasp=int(cmd[idx-1,-1]) if idx else 0
                    env.front.update_scene(env.data,camera='head'); front=env.front.render().copy();z0=depth_image(env.front)
                    env.right.update_scene(env.data,camera='side');side=env.right.render().copy();z1=depth_image(env.right)
                    s=red_view(side,z1,env.cameras[1],env.native_k[1],env.edge,env.height)
                    for layout,(rgb,z) in enumerate(((front,z0),(paint_patch(front,boxes[j],(0,0,0)),paint_patch(z0,boxes[j],np.nan)),(None,None)),1):
                        a=red_view(rgb,z,env.cameras[0],env.k[0],env.edge,env.height)
                        chosen,v,ids,seen=pick(a,s);poses,_=new_poses(*chosen)
                        st,m,u=env.tokens(hand,grasp,poses,v,inv,stats,(0,1))
                        if layout==3:u[0]=np.nan
                        ict[j,layout],mask[j,layout],uv[j,layout]=st,m,u
                        vis[j,layout],valid[j,layout]=seen[:,1],v
                        track[j,layout],all_seen[j,layout]=ids,seen
                for key,val in dict(ict=ict,mask=mask,uv=uv,visibility=vis,object_valid=valid,pose_source=track,view_valid=all_seen).items():
                    f.create_dataset(key,data=val)
                f.attrs.update(dict(original.attrs));f.attrs.update(source_episode=scene_for(setting,folder,name)[2],pose_source_rule=RULE)
            dest.with_suffix('.partial').replace(dest)
    finally:
        env.close()
    return len(names)
def main(setting):
    src=source(setting); m=read(src/'manifest.json'); out=base('red',setting)/'marker';out.mkdir(parents=True,exist_ok=True)
    groups={}
    for names in m['splits'].values():
        for name in names:
            scene,robot,_=scene_for(setting,src,name)
            groups.setdefault((scene,robot),[]).append(name)
    jobs=[(setting,group[i:i+8]) for group in groups.values() for i in range(0,len(group),8)]
    ready=0
    with ProcessPoolExecutor(10) as pool:
        for task in as_completed([pool.submit(group,j) for j in jobs]):
            ready+=task.result()
            print('ready',ready,flush=True)
    m.update(dual_rgbd_pose=RULE,source_manifest_sha256=sha(src/'manifest.json'),training_setting=setting)
    write(out/'manifest.json',m)
if __name__=='__main__': main(sys.argv[1])
