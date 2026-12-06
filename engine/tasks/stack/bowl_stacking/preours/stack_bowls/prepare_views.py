"""Export camera-layout and real-HEAD/simulated-right training windows."""
from concurrent.futures import ProcessPoolExecutor, as_completed
import argparse
import json
from pathlib import Path
import sys

import cv2
import h5py
import mujoco
import numpy as np

from geometry import ROOT
sys.path[:0]=[str(ROOT),str(ROOT/'preprocess')]
from new_skill_1118_remote_runtime import read,write
from bowls import LOWER,UPPER,initial_bowls
from simulation import BowlRig
from camera_rig import LAYOUTS,REPLAN,VIEWS,moved_board
from rgb_geometry import build_ict
from hybrid_views import RECIPE
from camera_pose_tokens import add_camera_tokens


def place_frames(out, episode, raw, fixture, calibration, stats, mode, index, bounds, replay_dir=None):
    root = out/'views'/mode
    target = root/f'{episode}.h5'
    if target.is_file():
        with h5py.File(target) as h5:
            return len(h5['rows'])
    obs = out/'observations'/f'{episode}.h5'
    env = BowlRig(fixture,calibration,bounds)
    cv2.setNumThreads(1)
    mean,std = [np.asarray(stats[field],'f4') for field in ('mean','std')]
    replay_dir = replay_dir or out/'physical_replay'
    trace = read(replay_dir/f'{episode}.npz') if mode!='hybrid' else None
    try:
        with h5py.File(obs) as source:
            rows=source['rows'][:]
            ids=source['frame_index'][:]
            if trace is not None:
                rows=np.array([r for r in rows if np.isfinite(trace['qpos'][r]).all()])
            if not len(rows):
                raise ValueError(f'No paired complete action windows: {episode}/{mode}')
            hand=source['T_marker_grasp'][:]
            grasp=source['grasp_state'][:]
            K=source['K'][:]
            native=K.copy()
            native[:2,2]+=.375
            native[:2]*=4
            track=source['object_poses'][:]
            available=source['object_valid'][:]
            observed_camera=source['T_marker_head'][:]
            initial=initial_bowls(track,available)
            lower=initial[LOWER]
            lower[2,3]=env.shapes[LOWER]['height_m']
            props=json.loads((out/'object_tracks'/f'{episode}.json').read_text()).get('distractors',{})
            env.scene.set_distractors(props)
            partial=target.with_suffix('.partial.h5')
            with h5py.File(partial,'w') as h5:
                if mode=='hybrid':
                    hybrid_group(env,h5,source,rows,hand,grasp,track,available,initial,observed_camera,native,K,mean,std)
                else:
                    camera_mix(env,h5,rows,hand,grasp,trace,observed_camera,native,K,mean,std,mode,index)
                h5.create_dataset('rows',data=rows)
                h5.attrs.update(frames=len(ids),episode=episode,trace=index,moving_head=mode=='moving')
            partial.replace(target)
    finally:
        env.close()
    return len(rows)


def camera_mix(env,h5,rows,hand,grasp,trace,head,native,K,mean,std,mode,index):
    n,nl=len(rows),len(LAYOUTS)
    env.canonical_axis=False
    rgb=h5.create_dataset('rgb',(n,2,3,180,320,3),'u1',chunks=(1,1,3,180,320,3),compression='lzf')
    world_boards=np.stack([np.eye(4),moved_board(261126,index)])
    poses=np.empty((n,2,nl,2,4,4),'f4')
    available=np.empty((n,2,nl,2),bool)
    ict=np.empty((n,2,nl,8,20),'f4')
    mask=np.empty((n,2,nl,8),bool)
    uv=np.full((n,2,nl,2,2),np.nan,'f4')
    cameras=np.empty((n,3,4,4),'f4')
    actual_hand=np.empty((n,4,4),'f4')
    boards,tag_ids=[],[]
    for i,board in enumerate(world_boards):
        texture=env.table.texture_for(board)
        env.scene.data.qpos[:]=trace['qpos'][rows[0]]
        mujoco.mj_forward(env.model,env.scene.data)
        estimate,tags=env.calibrate(texture)
        if estimate is None:
            raise ValueError('Rendered marker reset failed')
        b_from_w=np.linalg.inv(estimate)
        tag_ids.append(tags)
        boards.append(estimate)
        prior={layout:{} for layout in LAYOUTS}
        for j,row in enumerate(rows):
            env.scene.data.qpos[:]=trace['qpos'][row]
            mujoco.mj_forward(env.model,env.scene.data)
            if mode=='moving':
                env.set_moving_head(head[row],native,K)
            current=env.hand_pose(env.scene.data)
            views=env.camera_poses(current)
            raw,clean=env.capture(current,grasp[row],range(3),texture)
            rgb[j,i]=clean
            cameras[j],actual_hand[j]=views,current
            for k,(layout,indices) in enumerate(LAYOUTS.items()):
                objects,ok,last=env.detect([raw[v] for v in indices],layout,views,prior[layout].get(row-REPLAN),grasp[row])
                prior[layout][row]=last
                tokens,valid,anchors=env.tokens(b_from_w,current,grasp[row],objects,ok,views,layout,mean,std)
                poses[j,i,k],available[j,i,k]=objects,ok
                ict[j,i,k],mask[j,i,k],uv[j,i,k,:len(indices)]=tokens,valid,anchors
    for key,value in dict(hand=actual_hand,cameras=cameras,K=env.all_k,source_actions=hand,source_grasp=grasp,
                          object_poses=poses,object_valid=available,board_true=world_boards,
                          board_est=boards,ict=ict,mask=mask,uv=uv).items():
        h5.create_dataset(key,data=value)
    h5.attrs['reset_tags']=json.dumps(tag_ids)


def hybrid_group(env,h5,source,rows,hand,grasp,track,available,initial,head,native,K,mean,std):
    n=len(rows)
    color=h5.create_dataset('rgb',(n,2,180,320,3),'u1',chunks=(1,2,180,320,3),compression='lzf')
    depth=h5.create_dataset('depth_mm',(n,2,180,320),'u2',chunks=(1,2,180,320),compression='lzf')
    ict=np.empty((n,8,20),'f4')
    mask=np.empty((n,8),bool)
    uv=np.full((n,2,2),np.nan,'f4')
    texture=env.table.texture_for(np.eye(4))
    prior={}
    env.ring_consensus=True
    for i,row in enumerate(rows):
        objects = track[row].copy()
        objects[LOWER]=initial[LOWER]
        objects[UPPER,2,3]=env.shapes[UPPER]['height_m']+max(0.,objects[UPPER,2,3]-initial[UPPER,2,3])
        env.scene.objects(objects,[True,available[row,UPPER]])
        env.scene.gripper(hand[row],grasp[row],width=.018)
        env.set_moving_head(head[row],native,K)
        side_pose=env.camera_poses(hand[row])
        raw,side_rgb,side_z=env.capture(hand[row],grasp[row],[1],texture,depth=True)
        color[i]=[source['rgb'][row],side_rgb[0]]
        depth[i]=[source['depth_mm'][row],side_z[0]]
        token_objects,valid,last=env.detect([source['rgb_raw'][row],raw[0]],'fix_right',
                                            side_pose,prior.get(row-REPLAN),grasp[row])
        prior[row]=last
        tokens,flags,anchors=build_ict(hand[row],grasp[row],token_objects,valid,
                                      side_pose[:2],env.all_k[:2],mean,std)
        tokens,flags=add_camera_tokens(tokens[None],flags[None],side_pose[None,:2])
        ict[i],mask[i],uv[i]=tokens[0],flags[0],anchors
    for key,value in dict(ict=ict,mask=mask,uv=uv,T_marker_grasp=hand,grasp_state=grasp).items():
        h5.create_dataset(key,data=value)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--raw',type=Path,required=True)
    p.add_argument('--scene',type=Path,required=True)
    p.add_argument('--calibration',type=Path,required=True)
    p.add_argument('--stats',type=Path,required=True)
    p.add_argument('--mode',choices=('moving','fixed','hybrid'),required=True)
    p.add_argument('--replay-dir',type=Path)
    p.add_argument('--workers',type=int,default=4)
    p.add_argument('--episode',action='append')
    a=p.parse_args()
    root=a.out/'views'/a.mode
    root.mkdir(parents=True,exist_ok=True)
    split=json.loads((a.out/'training_dataset/split.json').read_text())
    names=split['train']+split['validation']
    stats=json.loads(a.stats.read_text())['pos']
    settings=json.loads((a.out/'reset_geometry.json').read_text())
    bounds=np.asarray(settings['upper_xy_bounds'])
    counts={}
    names_to_render=a.episode or names
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        jobs={pool.submit(place_frames,a.out,name,a.raw,a.scene,a.calibration,stats,a.mode,
                          names.index(name),bounds,a.replay_dir):name for name in names_to_render}
        for job in as_completed(jobs):
            name=jobs[job]
            counts[name]=job.result()
            print(f'{a.mode} {len(counts)}/{len(names_to_render)} {name} {counts[name]} windows',flush=True)
    if a.episode:
        return
    value=dict(split=split,layouts=LAYOUTS,views=VIEWS,counts={},
               scene=str(a.scene),calibration=str(a.calibration),
               replay_dir=str(a.replay_dir or a.out/'physical_replay') if a.mode!='hybrid' else None,
               train_primary='recorded moving ego' if a.mode=='moving' else 'calibrated fixed front')
    if a.mode=='hybrid':
        meta=json.loads((a.scene/'reconstruction.json').read_text())
        right=meta['right_realsense']
        value.update(recipe=RECIPE,view_order=['recorded HEAD left','simulated right'],
                     right_camera_serial=right['serial'],right_camera_sha256=right['sha256']['extrinsics_realsense.yaml'])
    for name in names:
        with h5py.File(root/f'{name}.h5') as h5:
            value['counts'][name]=(dict(windows=counts[name],frames=int(h5.attrs['frames'])) if a.mode=='hybrid'
                                   else [counts[name],int(h5.attrs['frames'])])
    write(root/'manifest.json',value)


if __name__=='__main__':
    main()
