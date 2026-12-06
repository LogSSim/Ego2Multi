#!/usr/bin/env python3
"""Calibrate a shared personal MANO shape on clear stereo frames, then lock it.

This uses the existing MANO model and WiLoR pose estimates. It implements a
shape/pose separation, not the learned HARP or HaWoR reconstruction pipelines.
Anatomical joints have fixed rest lengths; five skin-tip vertices can deform
slightly with pose. No independent per-bone length variables are optimized.
"""
from __future__ import annotations
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import time

import numpy as np
import torch
import torch.nn.functional as F
from smplx.lbs import batch_rodrigues

from fit_nn_v4_depth_kinematics import mano_model
from optimize_skill_marker_pilot import (ROOT, BASES, PARENTS, CHILDREN, action_data,
    load_sequence, errors, distribution, palm_frames, read, sha, write)

# Anatomical MANO joint rotation order, expressed as standard21 child landmarks.
POSE_CHILDREN = [6,7,8,10,11,12,18,19,20,14,15,16,2,3,4]
INTERNAL_SEGMENTS = np.array([i for i in range(15) if i % 3 != 2])


def augment(d, source):
    p=source/'hand'/d['role']/d['episode']/'work_v6/episodes'/d['episode']/'hand_pose_wilor_official.npz'
    with np.load(p, allow_pickle=False) as z:
        np.testing.assert_array_equal(d['fit']['frame_index'],z['frame_index'])
        np.testing.assert_array_equal(d['fit']['zed_image_timestamp_ns'],z['zed_image_timestamp_ns'])
        d['mano_pose']=z['mano_hand_pose'][:,0]
        d['mano_root']=z['mano_global_orient'][:,0]
        d['mano_beta']=z['mano_betas'][:,0]
    d['provenance']['wilor_parameters']=dict(path=str(p.resolve()),sha256=sha(p))
    return d


def good_stereo(d):
    s=d['stereo']
    return (s['stereo_valid'] & (s['sigma_z_m']<.025)
            & (np.minimum(s['left_scores'],s['right_scores'])>.5)
            & (s['patch_zncc']>.3))


def calibration_rows(d):
    good=good_stereo(d);j=d['original']
    gap=np.linalg.norm(j[:,4]-j[:,8],axis=-1)/np.linalg.norm(j[:,0]-j[:,9],axis=-1)
    ok=(good[:,1:5].all(1) & (good[:,[0,5,9,13,17]].sum(1)>=3)
        & (gap>1.05) & (d['normal']['grasp_state']==0))
    rows=np.flatnonzero(ok)
    # Spread calibration views over the sequence, limiting correlated repeats.
    if len(rows)>24:rows=rows[np.unique(np.round(np.linspace(0,len(rows)-1,24)).astype(int))]
    return rows


def rest_profile(model,beta,scale,device):
    with torch.no_grad():
        eye=torch.eye(3,device=device).reshape(1,1,3,3)
        result=model(betas=torch.as_tensor(beta,dtype=torch.float32,device=device).reshape(1,10),
            global_orient=eye,hand_pose=eye.repeat(1,15,1,1),pose2rot=False)
        j=(result.joints[0]-result.joints[0,:1]).cpu().numpy()*np.array([-1,1,1])*scale
    frame=palm_frames(j[None])[0]
    local=j@frame
    return dict(bone_lengths_m=np.linalg.norm(j[CHILDREN]-j[PARENTS],axis=-1),
                palm_base_offsets_m=local[BASES],neutral_joints_m=j)


def read_personal_profile(path, model, device):
    profile=json.loads(Path(path).read_text())
    if profile.get('version')!='personal_mano_profile_v1' or profile.get('hand')!='left':
        raise ValueError('Expected a personal MANO profile for the same left hand')
    if profile.get('model_sha256')!=sha(ROOT/'preours/vendor/WiLoR/mano_data/MANO_RIGHT.pkl'):
        raise ValueError('Profile was calibrated with a different MANO model')
    beta=np.asarray(profile['mano_betas']);scale=float(profile['metric_scale'])
    if beta.shape!=(10,) or not np.isfinite(beta).all() or not np.isfinite(scale) or scale<=0:
        raise ValueError('Invalid personal shape or scale')
    expected=rest_profile(model,beta,scale,device)
    for key in ['bone_lengths_m','palm_base_offsets_m']:
        np.testing.assert_allclose(profile[key],expected[key],atol=1e-7,rtol=0)
    return profile


def fit(model, sequences, rows_by_name, profile, steps, device,
        calibrate=False, holdout=False, temporal=True):
    tensor=lambda v:torch.as_tensor(v,dtype=torch.float32,device=device)
    beta0=tensor(profile['mano_betas']);scale0=float(profile['metric_scale'])
    shape=torch.zeros(10,device=device,requires_grad=calibrate)
    size=torch.zeros((),device=device,requires_grad=calibrate)
    prepared=[];groups=[]
    for d in sequences:
        rows=rows_by_name[d['name']]
        if len(rows)==0:continue
        n=len(rows);s=d['stereo'];hidden=(rows%5==2) if holdout else np.zeros(n,bool)
        r0=tensor(d['mano_root'][rows]);h0=tensor(d['mano_pose'][rows])
        wrist0=d['fit']['keypoints_camera_m_standard21'][rows,0].copy()
        if holdout:
            # No full-data fitted trajectory or hidden stereo coordinates are
            # allowed into validation initialization.
            wrist0=d['original'][rows,0].copy();shifts=np.full((n,3),np.nan)
            for k in np.flatnonzero(~hidden):
                i=rows[k];keep=good_stereo(d)[i]
                if keep.sum()>=3:shifts[k]=np.median(s['stereo_points_camera_m'][i,keep]-d['original'][i,keep],axis=0)
            for axis in range(3):
                known=np.isfinite(shifts[:,axis]);shifts[:,axis]=np.interp(d['times'][rows],d['times'][rows][known],shifts[known,axis]) if known.any() else 0.
            wrist0+=shifts
        wrist=tensor(wrist0).requires_grad_();root=torch.zeros((n,3),device=device,requires_grad=True)
        pose=torch.zeros((n,15,3),device=device,requires_grad=True)
        groups += [dict(params=[wrist],lr=.0008),dict(params=[root,pose],lr=.007)]
        lv=s['left_valid'][rows].copy();rv=s['stereo_valid'][rows].copy()
        if calibrate:lv=rv=good_stereo(d)[rows]
        lw=np.clip(s['left_scores'][rows],0,1)*lv;rw=np.clip(s['right_scores'][rows],0,1)*rv
        rw*=np.minimum(1.,.025/np.maximum(np.nan_to_num(s['sigma_z_m'][rows],nan=1.),1e-5))
        # All five fingers constrain one coherent hand identity. Thumb/index
        # receive a moderate task weight, not independent anatomy parameters.
        lw[:,:9]*=1.3;rw[:,:9]*=1.3;lw[hidden]=0;rw[hidden]=0
        missing=~rv[:,POSE_CHILDREN];missing[hidden]=True
        g=d['geometry'];valid=g['head_marker_valid'][rows]
        T=np.broadcast_to(np.eye(4),(n,4,4)).copy();T[valid]=np.linalg.inv(g['T_head_marker'][rows[valid]])
        dt=np.diff(d['times'][rows]);pair=valid[1:]&valid[:-1]&(dt<.12);triple=pair[1:]&pair[:-1]
        prepared.append(dict(d=d,rows=rows,n=n,r0=r0,h0=h0,wrist=wrist,root=root,pose=pose,
            left=tensor(np.nan_to_num(s['left_uv'][rows])),right=tensor(np.nan_to_num(s['right_uv'][rows])),
            lw=tensor(lw),rw=tensor(rw),missing=tensor(missing),
            kl=tensor(s['camera_matrix_left']),kr=tensor(s['camera_matrix_right']),baseline=float(s['stereo_baseline_m']),
            world=tensor(T),dt=tensor(dt),pair=tensor(pair),triple=tensor(triple)))
    if not prepared:raise ValueError('No eligible calibration observations')
    if calibrate:groups+=[dict(params=[shape,size],lr=.012)]
    variables=[v for group in groups for v in group['params']]
    optimizer=torch.optim.Adam(groups);best=float('inf');snapshot=None;logs=[]
    def forward(p):
        beta=beta0+1.5*torch.tanh(shape)
        scale=scale0*torch.exp(.08*torch.tanh(size))
        root=(batch_rodrigues(p['root'])@p['r0'][:,0])[:,None]
        pose=batch_rodrigues(p['pose'].reshape(-1,3)).reshape(p['n'],15,3,3)@p['h0']
        m=model(global_orient=root,hand_pose=pose,betas=beta[None].expand(p['n'],-1),pose2rot=False)
        j=(m.joints-m.joints[:,:1])*tensor([-1.,1.,1.])*scale+p['wrist'][:,None]
        return j,pose,beta,scale
    def project(j,K,b=0.):
        q=j-tensor([b,0.,0.]);return q[...,:2]/q[...,2:].clamp_min(.05)*torch.stack([K[0,0],K[1,1]])+K[:2,2]
    def robust(x,w):
        loss=F.smooth_l1_loss(x,torch.zeros_like(x),reduction='none').sum(-1)
        return (loss*w).sum()/w.sum().clamp_min(1.)
    total_frames=sum(p['n'] for p in prepared)
    for step in range(steps):
        optimizer.zero_grad();loss=torch.zeros((),device=device)
        for p in prepared:
            j,h,beta,scale=forward(p)
            obs=robust((project(j,p['kl'])-p['left'])/2.5,p['lw'])+robust((project(j,p['kr'],p['baseline'])-p['right'])/2.5,p['rw'])
            prior=(p['pose'].square().sum(-1)*(.25+.75*p['missing'])).mean()/.5**2
            local=obs+.07*prior+.01*p['root'].square().mean()+1000*F.relu(.15-j[...,2]).square().mean()
            if temporal and p['n']>2:
                world=torch.einsum('nij,nkj->nki',p['world'][:,:3,:3],j)+p['world'][:,None,:3,3]
                vel=(world[1:]-world[:-1])/p['dt'][:,None,None]
                acc=2*(vel[1:]-vel[:-1])/(p['dt'][1:]+p['dt'][:-1])[:,None,None]
                local+=.12*robust((acc/4.).reshape(p['n']-2,-1),p['triple'])/21
                hp=(h[1:]-h[:-1])/p['dt'][:,None,None,None]
                local+=.035*robust((hp/4.).reshape(p['n']-1,-1),p['pair'])/45
            # Weight by actual clear observations; a seven-frame head subset
            # should not count as an entire 24-frame fixed-view sequence.
            loss+=local*p['n']/total_frames
        if calibrate:
            # MANO's correlated hand-shape space replaces 15 free bone lengths.
            loss+=.10*(beta-beta0).square().mean()+.18*(torch.log(scale/scale0)/.04)**2
        value=float(loss.detach())
        if value<best:
            best=value;snapshot=[v.detach().clone() for v in variables]
        loss.backward();optimizer.step()
        if step%150==0 or step==steps-1:
            logs.append(dict(step=step,loss=value))
            print(json.dumps(dict(stage='personal_shape' if calibrate else 'personal_pose',frames=total_frames,**logs[-1])),flush=True)
    with torch.no_grad():
        for a,b in zip(variables,snapshot):a.copy_(b)
        results={}
        for p in prepared:
            j,h,beta,scale=forward(p)
            results[p['d']['name']]=dict(joints=j.cpu().numpy(),hand_pose=h.cpu().numpy(),
                root=(batch_rodrigues(p['root'])@p['r0'][:,0]).cpu().numpy(),rows=p['rows'])
        profile=dict(profile,mano_betas=beta.cpu().numpy(),metric_scale=float(scale))
    return results,profile,logs


def main(args):
    start=time.monotonic();torch.set_num_threads(4)
    if args.output.exists():raise FileExistsError(args.output)
    previous=json.loads((args.previous/'manifest.json').read_text());episodes=previous['episodes']
    args.output.mkdir(parents=True);(args.output/'optimizer_source.py').write_text(Path(__file__).read_text())
    with ThreadPoolExecutor(max_workers=4) as pool:
        seq=list(pool.map(lambda pair:augment(load_sequence(args.source,*pair),args.source),[(e,r) for r in ['head','fix'] for e in episodes]))
    model=mano_model(args.device)
    for parameter in model.parameters():parameter.requires_grad_(False)
    calibration_seq=[d for d in seq if d['episode'] in episodes[:3]]
    selected={d['name']:calibration_rows(d) for d in calibration_seq}
    if sum(len(v) for v in selected.values())<30 and not args.profile:
        raise ValueError('Fewer than 30 clear stereo frames; do not manufacture a hand profile')
    clear_betas=[d['mano_beta'][selected[d['name']]] for d in calibration_seq if len(selected[d['name']])]
    beta0=np.median(np.concatenate(clear_betas if clear_betas else [d['mano_beta'] for d in calibration_seq]),axis=0)
    initial_scale=json.loads((args.previous/'calibration/initial_multisequence.json').read_text())['scale_relative_to_batch_wilor']
    initial=dict(version='personal_mano_profile_v1',hand='left',mano_betas=beta0,metric_scale=initial_scale,
        source='clear open-hand stereo calibration, shared MANO shape plus metric scale',
        calibration_episodes=episodes[:3],heldout_episodes=episodes[3:],calibration_rows=selected,
        profile_locked_for_pose_fitting=True,physical_measurement_supplied=False,
        fingertip_definition='MANO skin vertices 744/320/443/554/671; not internal bone endpoints',
        model_sha256=sha(ROOT/'preours/vendor/WiLoR/mano_data/MANO_RIGHT.pkl'))
    manifest=dict(previous,version='skill_marker_personal_mano_v3',source=str(args.source.resolve()),
        comparison_root=str(args.previous.resolve()),comparison_label='v2 自由骨段',
        title='个人手型标定 / 拇指专项对比',reuse_clean_root=str(args.previous.resolve()),
        script_sha256=sha(__file__),sources={d['name']:d['provenance'] for d in seq},
        method='shared MANO identity, fixed after clear-frame calibration; per-frame articulation',
        anatomy_model='MANO',shape_steps=args.shape_steps if not args.profile else 0,pose_steps=args.pose_steps,
        profile_reuse=(dict(path=str(args.profile.resolve()),sha256=sha(args.profile)) if args.profile else None))
    write(args.output/'manifest.json',manifest)
    write(args.output/'status.json',dict(stage='personal_shape_calibration',completed_sequences=0,total_sequences=10))
    if args.profile:
        profile=read_personal_profile(args.profile,model,args.device)
        logs=[dict(stage='reused_personal_profile',source=str(args.profile.resolve()),shape_optimization_performed=False)]
    else:
        _,profile,logs=fit(model,calibration_seq,selected,initial,args.shape_steps,args.device,True,temporal=False)
        profile.update(rest_profile(model,profile['mano_betas'],profile['metric_scale'],args.device))
    write(args.output/'calibration/personal_hand_profile.json',profile)
    write(args.output/'calibration/hand_calibration.json',profile)
    write(args.output/'calibration/optimization.json',logs)
    initial_rest=rest_profile(model,initial['mano_betas'],initial['metric_scale'],args.device)
    initial.update(initial_rest)
    write(args.output/'calibration/initial_personal_profile.json',initial)
    # Repeat on two disjoint sets of clear frames to expose profile instability.
    if args.profile:
        write(args.output/'calibration/stability.json',dict(profile_status='reused_without_shape_update',
            source_profile_sha256=sha(args.profile),new_stability_estimate=False))
    else:
        replicas=[]
        for parity in [0,1]:
            split={name:rows[parity::2] for name,rows in selected.items()}
            _,replica,_=fit(model,calibration_seq,split,initial,args.stability_steps,args.device,True,temporal=False)
            replicas.append(rest_profile(model,replica['mano_betas'],replica['metric_scale'],args.device))
        instability=np.abs(replicas[0]['bone_lengths_m']-replicas[1]['bone_lengths_m'])*1000
        write(args.output/'calibration/stability.json',dict(clear_frames=sum(len(v) for v in selected.values()),
            split_definition='alternating selected clear frames, disjoint fitting sets; not ground truth',
            bone_difference_mm=instability,thumb_difference_mm=instability[:3],
            max_internal_bone_difference_mm=float(instability[INTERNAL_SEGMENTS].max()),
            profile_status='pilot_consistent' if instability[INTERNAL_SEGMENTS].max()<3 else 'needs_more_calibration_views'))
    comparison=json.loads((args.previous/'calibration/hand_calibration.json').read_text())
    write(args.output/'calibration/bone_comparison.json',dict(old_bone_mm=np.array(comparison['bone_lengths_m'])*1000,
        new_bone_mm=np.array(profile['bone_lengths_m'])*1000,
        delta_percent=(np.array(profile['bone_lengths_m'])/comparison['bone_lengths_m']-1)*100,
        old_palm_mm=np.linalg.norm(comparison['palm_base_offsets_m'],axis=1)*1000,
        new_palm_mm=np.linalg.norm(profile['palm_base_offsets_m'],axis=1)*1000,
        note='New terminal lengths are neutral-pose skin-tip distances; internal bones remain constant'))
    # Same MANO model/pose optimizer before and after personalization; hidden
    # frames use image-only initialization, and no v2 trajectory initialization.
    val_seq=[d for d in seq if d['episode'] in episodes[3:]]
    val_rows={d['name']:np.arange(len(d['times'])) for d in val_seq};validation={}
    for label,p in [('old_lengths',initial),('new_lengths',profile)]:
        predictions,_,_=fit(model,val_seq,val_rows,p,args.validation_steps,args.device,holdout=True)
        vals=[];thumb=[]
        for d in val_seq:
            a,b=errors(d,predictions[d['name']]['joints']);valid=d['stereo']['stereo_valid'] & (np.arange(len(a))%5==2)[:,None]
            vals.extend([a[valid],b[valid]]);thumb.extend([a[:,:5][valid[:,:5]],b[:,:5][valid[:,:5]]])
        validation[label]=distribution(np.concatenate(vals));validation[label]['thumb']=distribution(np.concatenate(thumb))
    validation.update(comparison='same MANO fitting, image hand-shape prior versus personalized profile',
        metric='hidden stereo left/right landmark reprojection px; not independent truth')
    write(args.output/'calibration/heldout_validation.json',validation)
    reports=[]
    from skill_marker_repair import optimize as repair
    for i,d in enumerate(seq):
        write(args.output/'status.json',dict(stage='personal_pose_fitting',current=d['name'],completed_sequences=i,total_sequences=10))
        pred,locked,logs=fit(model,[d],{d['name']:np.arange(len(d['times']))},profile,args.pose_steps,args.device)
        np.testing.assert_array_equal(locked['mano_betas'],profile['mano_betas'])
        np.testing.assert_allclose(locked['metric_scale'],profile['metric_scale'],atol=1e-7,rtol=0)
        result=pred[d['name']];j=result['joints'];normal,left,right=action_data(d,j,profile)
        meta=json.loads(str(normal['metadata_json']));meta.update(version='skill_marker_personal_mano_v3',
            method='person-specific MANO shape locked; per-frame articulated pose',
            profile_sha256=sha(args.output/'calibration/personal_hand_profile.json'),
            terminal_skin_tip_distances_may_vary=True)
        normal['metadata_json']=np.asarray(json.dumps(meta))
        target_path=args.source/'targets'/d['episode']/'targets.json'
        ours,repair_report=repair(normal,json.loads(target_path.read_text()))
        folder=args.output/'data'/d['role']/d['episode'];folder.mkdir(parents=True)
        np.savez_compressed(folder/'normal.npz',**normal);np.savez_compressed(folder/'ours.npz',**ours)
        lengths=np.linalg.norm(j[:,CHILDREN]-j[:,PARENTS],axis=-1)
        internal_error=np.abs(lengths[:,INTERNAL_SEGMENTS]-np.array(profile['bone_lengths_m'])[INTERNAL_SEGMENTS]).max()
        if internal_error>2e-6:raise ValueError('Anatomical bones changed with pose')
        np.savez_compressed(folder/'skeleton.npz',frame_index=normal['frame_index'],
            zed_image_timestamp_ns=normal['head_image_timestamp_ns'],keypoints_camera_m_standard21=j,
            keypoints_marker_m_standard21=normal['keypoints_marker_m_standard21'],mano_betas=profile['mano_betas'],
            metric_scale=profile['metric_scale'],mano_hand_pose=result['hand_pose'],mano_root=result['root'],
            per_frame_segment_lengths_m=lengths,reference_neutral_segment_lengths_m=profile['bone_lengths_m'],
            fixed_internal_segment_indices=INTERNAL_SEGMENTS,
            valid=np.isfinite(j).all((1,2)),metadata_json=normal['metadata_json'])
        previous_fit=read(args.previous/'data'/d['role']/d['episode']/'skeleton.npz')
        oldleft,oldright=errors(d,previous_fit['keypoints_camera_m_standard21']);valid=d['stereo']['stereo_valid']
        def edges(a):return (np.flatnonzero(np.diff(a))+1).tolist()
        report=dict(episode=d['episode'],role=d['role'],frames=len(j),
            old_reprojection_px=distribution(np.r_[oldleft[valid],oldright[valid]]),
            new_reprojection_px=distribution(np.r_[left[valid],right[valid]]),
            new_thumb_reprojection_px=distribution(np.r_[left[:,:5][valid[:,:5]],right[:,:5][valid[:,:5]]]),
            internal_bone_max_error_m=float(internal_error),terminal_skin_tip_range_mm=np.ptp(lengths[:,2::3],axis=0)*1000,
            normal_valid_frames=int(normal['action_valid'].sum()),ours_valid_frames=int(ours['action_valid'].sum()),
            old_grasp_edges=edges(d['normal']['grasp_state']),new_grasp_edges=edges(normal['grasp_state']),
            low_confidence_frames=int(normal['review_required'].sum()),tip_supported_frames=int(normal['tip_stereo_supported'].sum()),
            repair=repair_report)
        write(folder/'report.json',report);write(folder/'optimization.json',logs);reports.append(report)
    write(args.output/'summary.json',dict(sequences=reports,frames=sum(r['frames'] for r in reports),
        heldout_validation=validation,elapsed_s=time.monotonic()-start,
        limitations=['No physical bone/contact ground truth.','Clear stereo observations are detector measurements.',
                     'MANO skin fingertips are not anatomical bone centers.','Offline future frames used.']))
    write(args.output/'status.json',dict(stage='actions_complete_visuals_pending',completed_sequences=10,total_sequences=10))
    print(str(args.output),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source',type=Path,default=ROOT/'our_data/1112_50_marker')
    p.add_argument('--previous',type=Path,default=ROOT/'our_data/1112_50_marker_v2_pilot5')
    p.add_argument('--output',type=Path,required=True);p.add_argument('--device',default='cuda:0')
    p.add_argument('--profile',type=Path,help='Reuse this same-person hand profile without updating shape or scale')
    p.add_argument('--shape-steps',type=int,default=600);p.add_argument('--pose-steps',type=int,default=600)
    p.add_argument('--stability-steps',type=int,default=400);p.add_argument('--validation-steps',type=int,default=450)
    main(p.parse_args())
