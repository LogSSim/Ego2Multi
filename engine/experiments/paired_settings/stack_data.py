"""Retarget the frozen Stack training layouts to four native arms in the enlarged fixture."""
from concurrent.futures import ProcessPoolExecutor,as_completed
from pathlib import Path
from collections import defaultdict
import sys,os
import cv2,h5py,mujoco,numpy as np
from settings import *
from setting49 import MENAGERIE
from native_stack import NativeStackRig,native_model,known_pose_trial,initial_pose,training_reference
from adapt_replay import retarget,row_from_trial,source_actions,source_course
from stack_policy_env import scene_cameras
from red_observations import hand_state,paint_patch
from dual_rgbd import centers,choose,PROTOCOL
from pose_source import SOURCE_IDS
from prepare_red_replays import replay_windows
from expand_physical_red_replays import marker_for
from prepare_red_replays import randomized_patch

ROOT=base('stack','four')
RUN=PRIOR/'stack_blocks/run'
BANK=PRIOR/'stack_blocks/native_evaluation/placements.json'
INPUT=RUN/'ours_input'
OFFSET=np.asarray(read(OLD.parent/'stack_blocks_20261201/native_sr100_20261201/training_tcp_offset.json')['offset_tcp_m'])
def make_rig(episode,robot,sensors=False):
    original=RUN/'replay'/episode;path=ROOT/'models'/robot/(episode+'.mjb')
    if not path.is_file():
        mount=next(iter(read(BANK)['native_models'][robot].values()))['mount_xyz_m']
        model=native_model(original,robot,MENAGERIE,OFFSET,np.asarray(mount))
        path.parent.mkdir(parents=True,exist_ok=True)
        temp=path.with_name(path.name+'.'+str(os.getpid()))
        mujoco.mj_saveModel(model,str(temp),None);temp.replace(path)
    else:model=mujoco.MjModel.from_binary_path(str(path))
    rig=NativeStackRig(original,robot,model,scene_cameras(original,CAL,SCENE/'reconstruction.json') if sensors else None)
    return rig
def group_physics(job):
    robot,episode,rows=job;rig=make_rig(episode,robot)
    initial=initial_pose(RUN/'replay'/episode)
    actions=source_actions(RUN/'actions'/episode/'actions_marker_ours.npz')
    course=source_course(actions);rig.controller.reference=actions['T_marker_grasp'][actions['action_valid']][8::8]
    out=[]
    try:
        for idx,name,role,rec in rows:
            stamp=ROOT/'physics'/(name+'.json');trace=stamp.with_suffix('.npz')
            if stamp.exists():out.append(read(stamp));continue
            case=dict(index=idx,red_spawn_xy_m=rec['initial_red_xyz_m'][:2],green_spawn_xy_m=rec['initial_green_xyz_m'][:2])
            attempted=[]
            for variant in range(3):
                try:
                    if variant==2:tr=known_pose_trial(rig,case,initial,OFFSET)
                    else:tr=retarget(rig,case,initial,OFFSET,course,short_course=bool(variant))
                    score=row_from_trial(rig,tr);attempted.append(bool(score['success']))
                    if score['success']:break
                except (RuntimeError,ValueError) as e:attempted.append(str(e))
            ok=attempted[-1] is True
            record=dict(id=name,source_episode=episode,robot=robot,role=role,success=ok,attempts=attempted,**case)
            if ok:
                np.savez_compressed(trace,qpos=tr.pose_trace,commands=tr.actions)
                record.update(lift_mm=score['max_lift_mm'],stable_release_s=score['stable_release_s'],trace_sha256=sha(trace))
            write(stamp,record);out.append(record)
    finally:rig.close()
    return out
def group_render(job):
    robot,episode,records=job
    cv2.setNumThreads(1);rig=make_rig(episode,robot,sensors=True);out={}
    stats=tuple(np.asarray(read(META)['dataset_stats']['pos'][k],'f4') for k in ('mean','std'))
    try:
        for rec in records:
            name=rec['id'];file=ROOT/'marker'/(name+'.h5')
            if file.is_file():
                with h5py.File(file) as f:out[name]=len(f['frames'])
                continue
            with np.load(ROOT/'physics'/(name+'.npz')) as tr:qpos,cmd=tr['qpos'],tr['commands']
            idx=rec['index']+(1000 if rec['role']=='validation' else 0)
            board,est,tags=marker_for(rig,qpos,62603,idx)
            if est is None:raise ValueError(f'Marker missing {name}')
            inv=np.linalg.inv(est);rows,action,done=replay_windows(cmd,inv,stats)
            patch=randomized_patch(rig,np.random.default_rng([62620,idx]))
            data={k:[] for k in ('rgb','ict','mask','uv','visibility','object_valid','pose_source','view_valid')}
            for row in rows:
                rig.set_qpos(qpos[row]);hand=rig.hand_pose(rig.data);g=int(cmd[row-1,-1]) if row else 0;state=hand_state(hand,g)
                front,z0,m0=rig.view(rig.front,'head',True);side,z1,m1=rig.view(rig.right,'side',True)
                data['rgb'].append((rig.clean(front,m0,0,state),rig.clean(side,m1,1,state)))
                a=centers(front,z0,rig,0);b=centers(side,z1,rig,1)
                masked=centers(paint_patch(front,patch,(0,0,0)),paint_patch(z0,patch,0),rig,0)
                blocks=[[] for _ in range(7)]
                for i,first in enumerate((a,a,masked,(None,None))):
                    if i==0:
                        poses,valid,visible=rig.objects(front,None,None,hand,g)
                        ids=np.where(valid,0,-1);seen=np.array((valid,[False,False]))
                    else:
                        poses,valid,src=choose(first,b);ids=[SOURCE_IDS[x] for x in src];seen=np.array([[p is not None for p in view] for view in (first,b)])
                    st,mask,u=rig.tokens(hand,g,poses,valid,inv,stats,(0,1) if i else (0,))
                    arm_token(st,mask,robot)
                    uv=np.full((2,2),np.nan,'f4');uv[:len(u)]=u
                    if i==3:uv[0]=np.nan
                    for dst,val in zip(blocks,(st,mask,uv,seen[:,1],valid,ids,seen)):dst.append(val)
                for k,v in zip(list(data)[1:],blocks):data[k].append(v)
            with h5py.File(file.with_suffix('.partial'),'w') as f:
                f.attrs.update(episode=name,source_episode=episode,robot=robot,pose_source_rule=PROTOCOL,trace_sha256=rec['trace_sha256'])
                for k,v in dict(**data,frames=rows,board_est=est,board_true=board,qpos=qpos,commands=cmd,y_action=action,y_done=done,
                                front_camera=rig.cameras[0],front_patch=np.tile(np.array(patch,'i4'),(len(rows),1))).items():
                    f.create_dataset(k,data=np.asarray(v),compression='lzf' if k=='rgb' else None)
            file.with_suffix('.partial').replace(file);out[name]=len(rows)
    finally:rig.close()
    return out

def run(stage):
    jobs=defaultdict(list);m=read(INPUT/'manifest.json')
    (ROOT/'physics').mkdir(parents=True,exist_ok=True);(ROOT/'marker').mkdir(exist_ok=True)
    if stage=='physics':
        rec=read(INPUT/'receipts.json')
        for role,names in m['splits'].items():
            for i,name in enumerate(names):
                r=rec[name];robot=ARMS[i%4]
                jobs[robot,r['source_episode']].append((i,name,role,r))
        records=[]
        with ProcessPoolExecutor(20) as pool:
            for t in as_completed([pool.submit(group_physics,(*key,rows)) for key,rows in jobs.items()]):
                records.extend(t.result());print('stack native physical',len(records),flush=True)
        write(ROOT/'replays.json',records)
    else:
        records=read(ROOT/'replays.json');counts={}
        for r in records:
            if r['success']:jobs[r['robot'],r['source_episode']].append(r)
        for k in ARMS:
            group=[r for r in records if r['robot']==k]
            if sum(r['success'] for r in group)<.85*len(group):raise ValueError('Native training replay gate '+k)
        with ProcessPoolExecutor(12) as pool:
            for t in as_completed([pool.submit(group_render,(*key,rows)) for key,rows in jobs.items()]):
                counts.update(t.result());print('stack native rendered',len(counts),flush=True)
        m.update(counts=counts,splits={k:[n for n in names if n in counts] for k,names in m['splits'].items()},
                 robots=list(ARMS),arm_conditioning='native_arm_one_hot_v1',dual_rgbd_pose=PROTOCOL,source_manifest_sha256=sha(INPUT/'manifest.json'))
        write(ROOT/'marker/manifest.json',m)
if __name__=='__main__':run(sys.argv[1])
