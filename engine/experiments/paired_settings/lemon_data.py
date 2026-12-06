"""Paired rigid-lemon free/native replays with a held-out 100-placement bank."""
from concurrent.futures import ProcessPoolExecutor,as_completed
from pathlib import Path
import sys
import cv2,h5py,mujoco,numpy as np
from settings import *
from setting49 import task_data,MENAGERIE,LEMON_PARENT,LEMON_SOURCE
from eval_fixed_dual import ExperimentalRig,continuous_axis
from eval_embodiment import make_env
from eval_rollout import Trial
from replay_dataset import Scene,SIZE
from prepare_embodiment_camera import sampled_frames,target_windows
from prepare_right_rgbd_embodiment import randomized_patch
from camera_rig import moved_board
from priority_sensors import depth_image,lemon_view,pick
from embodiment_tokens import RGBD_VIEW_LAYOUTS,RIGHT_RGBD_POSE

def rig_for(robot):
    if robot=='free_gripper':
        return ExperimentalRig(Scene(SCENE,SIZE[0]),SCENE,CAL)
    env=make_env(SCENE,CAL,MENAGERIE,robot,None,'dual_axis')
    env.arm_conditioning=True
    return env

def schedule():
    manifest=read(task_data('lemon')/'manifest.json')
    jobs=[]
    for role,count in [('train',320),('validation',64)]:
        sources=manifest['splits'][role]
        for i in range(count):
            name=f'{role}_{i:03}'
            jobs.append((name,role,i,sources[i%len(sources)],i<len(sources)))
    return jobs

def physics_free(job):
    from prepare_lemon100 import retarget
    name,role,i,source,recorded=job
    root=base('lemon','free')/'physics'
    target=root/(name+'.npz');stamp=root/(name+'.json')
    if stamp.exists():return read(stamp)
    with h5py.File(task_data('lemon')/(source+'.h5')) as f:
        states=f['qpos'][:];commands=f['commands'][:];lift=float(f.attrs['max_lift_mm'])
    test=np.asarray(read(BANK_LEMON)['positions_m'])
    result={'kind':'recorded_verified','lift_mm':lift}
    if not recorded:
        env=rig_for('free_gripper')
        try:
            for j in range(45):
                index=i+(5000 if role=='validation' else 1000)+10000*j
                found=retarget(env,source,index,test,states,commands)
                if found is None:continue
                states,commands,score,shift,distance,n=found
                result=dict(kind='physical_retarget',lift_mm=score['max_lift_mm'],stable_release_s=score['stable_release_s'],
                            shift_m=shift,min_test_distance_m=distance,attempt=j*40+n)
                break
            else:raise ValueError(f'No successful retarget for {name}/{source}')
        finally:env.close()
    np.savez_compressed(target,qpos=states,commands=commands)
    result.update(id=name,source_episode=source,role=role,robot='free_gripper',initial_xy_m=states[0,:2].tolist(),trace_sha256=sha(target))
    write(stamp,result);return result

def physics_native_group(jobs):
    from embodiment_waypoints import WaypointProfile,grasp_rotation,grasp_waypoints,replay_waypoints
    robot=ARMS[jobs[0][2]%4]
    env=rig_for(robot)
    profile=WaypointProfile(**read(LEMON_PARENT/'waypoint_profiles.json')[robot])
    split=read(task_data('lemon')/'manifest.json')['splits']
    training=sorted(split['train'])
    assert not set(training)&set(split['validation'])
    templates={}
    def template(episode):
        assert episode in training
        if episode not in templates:
            with h5py.File(LEMON_SOURCE/(episode+'.h5')) as f:
                reference=f['T_marker_grasp'][:];grasp=f['grasp_state'][:];axis=f['T_marker_lemon_replay'][0,:2,0]
            rotation=grasp_rotation(reference[np.flatnonzero(grasp)[0],:3,:3],axis,profile.tilt_deg)
            templates[episode]=(reference,rotation)
        return templates[episode]
    root=base('lemon','four')/'physics'
    out=[]
    try:
        for name,role,i,source,_ in jobs:
            stamp=root/(name+'.json');target=root/(name+'.npz')
            if stamp.exists():out.append(read(stamp));continue
            free=read(base('lemon','free')/'physics'/(name+'.json'))
            xy=np.asarray(free['initial_xy_m'])
            candidates=([source] if role=='train' else [])+training[::8]
            for episode in dict.fromkeys(candidates):
                reference,orientation=template(episode)
                env.controller.reference=reference[8::8]
                plan=grasp_waypoints(env,xy,orientation,profile)
                if profile.route_ik:env.controller.reference=plan.ik_reference(reference[0])
                env.controller.reset_q=None
                try:
                    tr=Trial(env,i,xy,reference[0],58431)
                except (ValueError,RuntimeError) as exc:
                    if 'initial' not in str(exc).lower() and 'reset' not in str(exc).lower():raise
                    continue
                replay_waypoints(env,tr,reference[0],plan,profile)
                score=tr.report(env)
                if tr.data.warning.number.any():raise ValueError(f'Numerical warning {name}')
                env.controller.commanded_joints.pop(id(tr.data),None)
                if score['success']:break
            else:
                raise ValueError(f'No verified training-only waypoint template for {name} on {robot}')
            record=dict(id=name,source_episode=source,robot=robot,role=role,initial_xy_m=xy.tolist(),kind='native_waypoint',
                        template_episode=episode,template_partition='train',success=bool(score['success']),
                        lift_mm=score['max_lift_mm'],stable_release_s=score['stable_release_s'])
            if score['success']:
                np.savez_compressed(target,qpos=tr.pose_trace,commands=tr.actions);record['trace_sha256']=sha(target)
            else:print('failed native replay',robot,name,flush=True)
            write(stamp,record);out.append(record)
    finally:env.close()
    return out

def lemon_measure(env,raw_front,side,z0,z1,prior=None):
    return pick(lemon_view(raw_front,z0,env.cameras[0],env.all_k[0],env.radii,prior) if raw_front is not None else (None,None),
                lemon_view(side,z1,env.cameras[1],np.asarray(env.measured_right['native_K']),env.radii,prior))
def render_group(job):
    setting,group=job
    cv2.setNumThreads(1)
    root=base('lemon',setting);folder=root/'marker'
    robot=group[0]['robot'];env=rig_for(robot);env.ring_consensus=False
    stats=tuple(np.asarray(read(META)['dataset_stats']['pos'][k],'f4') for k in ('mean','std'))
    try:
        result={}
        for rec in group:
            name=rec['id'];path=folder/(name+'.h5')
            if path.is_file():
                with h5py.File(path) as f:result[name]=len(f['frames'])
                continue
            with np.load(root/'physics'/(name+'.npz')) as file:
                states=file['qpos'];commands=file['commands']
            idx=int(name.rsplit('_',1)[1])+(1000 if rec['role']=='validation' else 0)
            data=env.scene.data;data.qpos[:]=states[0];mujoco.mj_forward(env.model,data)
            for board in (moved_board(58432,idx) if idx%2 else np.eye(4),np.eye(4),moved_board(58433,idx)):
                texture=env.table.texture_for(board)
                estimate,tags=env.calibrate(texture)
                if estimate is not None:break
            else:raise ValueError(f'Failed marker calibration {name}')
            inv=np.linalg.inv(estimate);rows=sampled_frames(commands,4);patch=randomized_patch(env,np.random.default_rng([76203,idx]))
            records={k:[] for k in ('rgb','ict','mask','uv','visibility','object_valid','pose_source','view_valid')}
            axes=[estimate[:3,1].copy() for _ in range(4)]
            prior=None
            for row in rows:
                data.qpos[:]=states[row];mujoco.mj_forward(env.model,data)
                hand=env.hand_pose(data);g=int(commands[row-1,-1]) if row else 0;cameras=env.camera_poses(hand)
                (front,_),clean=env.capture(hand,g,(0,1),texture)
                env.scene.renderer.update_scene(data,camera='head');z0=depth_image(env.scene.renderer)
                side=env.right_rgb(texture,native=True);z1=depth_image(env.right_renderer)
                secondary=lemon_view(side,z1,cameras[1],np.asarray(env.measured_right['native_K']),env.radii)
                a0=lemon_view(front,z0,cameras[0],env.all_k[0],env.radii)
                x0,y0,x1,y1=patch
                masked=front.copy();masked[y0:y1,x0:x1]=0
                masked_z=z0.copy();masked_z[y0:y1,x0:x1]=np.nan
                a1=lemon_view(masked,masked_z,cameras[0],env.all_k[0],env.radii)
                blocks=[[] for _ in range(7)]
                for layout,primary in enumerate((None,a0,a1,(None,None))):
                    if layout==0:
                        poses,valid,prior=env.detect([front],'fix',cameras,prior,g)
                        src=np.where(valid,0,-1);seen=np.array((valid,[False,False]))
                    else:
                        sel,valid,src,seen=pick(primary,secondary)
                        poses=np.repeat(np.eye(4)[None],2,axis=0)
                        for k,obj in enumerate(sel):
                            if obj is not None:poses[k]=obj
                    if valid[1]:
                        poses[1,:3,:3]=continuous_axis(poses[1,:3,:3],axes[layout]);axes[layout]=poses[1,:3,0].copy()
                    st,m,u=env.tokens(inv,hand,g,poses,valid,cameras,'fix_right' if layout else 'fix',*stats)
                    arm_token(st,m,robot)
                    uv=np.full((2,2),np.nan,'f4');uv[:len(u)]=u
                    if layout==3:uv[0]=np.nan
                    for dest,val in zip(blocks,(st,m,uv,seen[:,1],valid,src,seen)):dest.append(val)
                for key,val in zip(records,[clean,*blocks]):records[key].append(val)
            action,done=target_windows(commands,rows,inv,stats,50)
            with h5py.File(path.with_suffix('.partial'),'w') as f:
                f.attrs.update(episode=name,source_episode=rec['source_episode'],robot=robot,physical_trace_sha256=rec['trace_sha256'],pose_source_rule=RULE)
                for k,v in dict(**records,frames=rows,board_true=board,board_est=estimate,commands=commands,qpos=states,
                                front_patch=np.tile(np.array(patch,'i4'),(len(rows),1)),y_action=action,y_done=done,front_camera=cameras[0]).items():
                    f.create_dataset(k,data=np.asarray(v),compression='lzf' if k=='rgb' else None)
            path.with_suffix('.partial').replace(path);result[name]=len(rows)
        return result
    finally:env.close()

def chunks(items,n):
    return [items[i:i+n] for i in range(0,len(items),n)]
def run(setting,stage):
    jobs=schedule();root=base('lemon',setting)
    (root/'physics').mkdir(parents=True,exist_ok=True);(root/'marker').mkdir(exist_ok=True)
    records=[]
    if stage=='physics':
        if setting=='free':targets=jobs;func=physics_free
        else:
            targets=[g for r in range(4) for g in chunks([j for j in jobs if j[2]%4==r],6)];func=physics_native_group
        with ProcessPoolExecutor(16) as pool:
            for t in as_completed([pool.submit(func,x) for x in targets]):
                val=t.result();records.extend(val if isinstance(val,list) else [val])
                if len(records)%32<6:print('physics',len(records),flush=True)
        write(root/'replays.json',records)
    else:
        alldata=read(root/'replays.json')
        for role in ('train','validation'):
            role_rows=[r for r in alldata if r['role']==role]
            if sum(r.get('success',True) for r in role_rows)<.85*len(role_rows):raise ValueError(f'Replay gate {role}')
        records=[r for r in alldata if r.get('success',True)]
        grouped={}
        for r in records:grouped.setdefault(r['robot'],[]).append(r)
        counts={}
        with ProcessPoolExecutor(12) as pool:
            for t in as_completed([pool.submit(render_group,(setting,group)) for part in grouped.values() for group in chunks(part,5)]):
                counts.update(t.result());print('rendered',len(counts),flush=True)
        source=read(task_data('lemon')/'manifest.json')
        split={k:sorted(r['id'] for r in records if r['role']==k) for k in ('train','validation')}
        source.update(counts=counts,splits=split,robots=list(ARMS) if setting=='four' else ['free_gripper'],
                      arm_conditioning='native_arm_one_hot_v1' if setting=='four' else 'free_gripper_one_hot_v1',
                      dual_rgbd_pose=RULE,layouts=list(RGBD_VIEW_LAYOUTS),right_rgbd_pose=RIGHT_RGBD_POSE,
                      training_and_validation_replays={r['id']:r for r in records},materials=['rigid'],training_setting=setting)
        write(root/'marker/manifest.json',source)

if __name__=='__main__':run(*sys.argv[1:])
