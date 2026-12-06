#!/usr/bin/env python3
"""Build five-episode synchronized gripper and path comparisons from saved fits."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys

import cv2
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/'preours')]
from build_skill_marker_pilot import gripper_segments
from preprocess.EmbodimentCleanRGB import CleanRGBConfig, render_virtual_gripper
from skill_marker_gripper_review import first_close, pick_only, stabilize_close

MODELS=[dict(id='old',label='旧版 nn_v5',color='#c294f3'),
        dict(id='v2',label='v2 骨长优化',color='#72b4ff'),
        dict(id='personal',label='个人手型 MANO',color='#52d9b0'),
        dict(id='hawor',label='HaWoR 参考',color='#f0b970')]
VARIANTS=[dict(id='normal',label='原动作',note='骨架转换的 normal 动作',color='#9baec2'),
          dict(id='ours',label='原 ours',note='0.01 mm · 抓前 / 搬运两阶段',color='#c294f3'),
          dict(id='pick5',label='抓前 5 mm',note='只约束首次闭合前',color='#72b4ff'),
          dict(id='pick10',label='抓前 10 mm',note='只约束首次闭合前',color='#f0b970'),
          dict(id='normal_hold',label='仅闭合稳位',note='原动作 · 稳住后继续搬运',color='#f18dad'),
          dict(id='hold',label='5 mm + 闭合稳位',note='稳住 0.2 s · 0.3 s 接回搬运',color='#52d9b0')]


def read(path):
    with np.load(path,allow_pickle=False) as z:
        return {k:z[k] for k in z.files}


def plain(value):
    if isinstance(value,np.ndarray):return plain(value.tolist())
    if isinstance(value,(np.integer,np.bool_)):return value.item()
    if isinstance(value,(float,np.floating)):return float(value) if np.isfinite(value) else None
    if isinstance(value,dict):return {k:plain(v) for k,v in value.items()}
    if isinstance(value,(tuple,list)):return [plain(v) for v in value]
    return value


def write(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_suffix(path.suffix+'.tmp')
    temp.write_text(json.dumps(plain(value),ensure_ascii=False,allow_nan=False,separators=(',',':'))+'\n')
    temp.replace(path)


def sha(path):
    with Path(path).open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()


def relative(path,base):return os.path.relpath(path,base)


def hawor_actions(hp):
    """Independent geometry conversion for review; never borrow another grasp label."""
    from extract_oct22_n_v5 import geometry_rotations
    from process_grasp_nn_v5 import MPS_MAP
    from reprocess_lemon_gripper_close085 import threshold_states
    joints=hp['joints_camera_m'][0];n=len(joints)
    present=hp['valid'][0].astype(bool)&np.isfinite(joints).all((1,2))
    mps=np.empty_like(joints);mps[:,:20]=joints[:,MPS_MAP];mps[:,20]=joints[:,[0,5,9]].mean(1)
    rot,rvalid,_,_=geometry_rotations(mps,hp['time_s'],present)
    gap=np.linalg.norm(joints[:,4]-joints[:,8],axis=-1)
    palm=np.linalg.norm(joints[:,0]-joints[:,9],axis=-1)
    signals=threshold_states(gap/palm,gap,palm,present,close=.90,reopen=1.)
    valid=present&rvalid&hp['marker_valid']&signals['grasp_valid']
    camera=np.repeat(np.eye(4)[None],n,axis=0);camera[:,:3,:3]=rot;camera[:,:3,3]=joints[:,[4,8]].mean(1)
    poses=np.full_like(camera,np.nan);poses[valid]=np.linalg.inv(hp['T_camera_marker'][valid])@camera[valid]
    return dict(frame_index=hp['frame_index'],head_image_timestamp_ns=hp['image_timestamp_ns'],
        time_s=hp['time_s'],T_marker_grasp=poses,position_marker_m=poses[:,:3,3],
        action=np.c_[poses[:,:3,3],poses[:,:3,:2].reshape(n,6),signals['grasp_state']],
        grasp_state=signals['grasp_state'],grasp_valid=signals['grasp_valid'],pose_valid=valid,action_valid=valid,
        aperture_m=gap,metadata_json=np.asarray(json.dumps(dict(purpose='comparison_only',
            method='HaWoR left hand + HumanEgo midpoint frame + .90/1.0 threshold',
            depth_scale_refitted=False,target_distance_repair=False,training_export=False))))


def build_sequence(args,episode,role):
    cfg=CleanRGBConfig();root=args.output/'viewer'/role/episode;root.mkdir(parents=True)
    (root/'frames').mkdir();dest=args.output/'data'/role/episode;dest.mkdir(parents=True)
    source=args.source;v2=args.v2;personal=args.personal
    pview=personal/'viewer'/role/episode
    vview=v2/'viewer'/role/episode
    prior=json.loads((pview/'episode.json').read_text())
    previous=json.loads((vview/'episode.json').read_text())
    n=prior['frames'];hashes={}
    def track(path):
        hashes[str(path.resolve())]=sha(path);return path
    for path in [pview/'episode.json',vview/'episode.json']:track(path)
    variants={};reports={};existing={}
    for model,parent in [('old',source),('v2',v2),('personal',personal)]:
        if model=='old':
            paths={v:parent/'data'/role/v/episode/('actions_marker_smoothed.npz' if v=='normal' else 'actions_marker_ours.npz') for v in ('normal','ours')}
        else:paths={v:parent/'data'/role/episode/f'{v}.npz' for v in ('normal','ours')}
        variants[model]={v:read(track(path)) for v,path in paths.items()}
        for data in variants[model].values():
            np.testing.assert_array_equal(data['frame_index'],[f['index'] for f in prior['frames_data']])
            np.testing.assert_array_equal(data['head_image_timestamp_ns'],[int(f['timestamp_ns']) for f in prior['frames_data']])
        targets=json.loads(track(source/'targets'/episode/'targets.json').read_text())
        reports[model]={}
        for variant,tol in [('pick5',.005),('pick10',.010)]:
            variants[model][variant],reports[model][variant]=pick_only(variants[model]['normal'],targets,tol)
        variants[model]['hold'],reports[model]['hold']=stabilize_close(variants[model]['pick5'])
        variants[model]['normal_hold'],reports[model]['normal_hold']=stabilize_close(variants[model]['normal'])
        for variant in ('pick5','pick10','normal_hold','hold'):
            np.savez_compressed(dest/f'{model}_{variant}.npz',**variants[model][variant])
        c=first_close(variants[model]['normal']);xyz=variants[model]['normal']['position_marker_m']
        reports[model]['close_row']=c
        reports[model]['close_xyz_step_mm']=float(np.linalg.norm(xyz[c]-xyz[c-1])*1000)
        if model!='old':
            existing[model]=parent/'viewer'/role/episode
    cleanpath=track(personal/'data'/role/episode/'cleaned_rgb.npz');clean=read(cleanpath)
    normal=variants['personal']['normal']
    np.testing.assert_array_equal(clean['frame_index'],normal['frame_index'])
    np.testing.assert_array_equal(clean['head_image_timestamp_ns'],normal['head_image_timestamp_ns'])
    receipt=json.loads(track(personal/'data'/role/episode/'visual_validation.json').read_text())
    if receipt['status']!='passed':raise ValueError('Unvalidated clean background')
    rgbd=source/'data'/role/'normal'/episode/'rgbd.npz'
    if sha(rgbd)!=receipt['source_rgbd_sha256']:raise ValueError('Baseline RGB-D changed')
    hashes[str(rgbd.resolve())]=receipt['source_rgbd_sha256']
    with np.load(rgbd,allow_pickle=False) as z:
        K=z['camera_matrix'];T=z['T_marker_camera']
    hp=None
    if role=='fix':
        hp=read(track(args.hawor/'episodes'/episode/'hawor.npz'))
        np.testing.assert_array_equal(hp['frame_index'],normal['frame_index'])
        np.testing.assert_array_equal(hp['image_timestamp_ns'],normal['head_image_timestamp_ns'])
        np.testing.assert_allclose(hp['T_camera_marker'],[f['T_camera_marker'] for f in prior['frames_data']],atol=1e-8)
        reference=hawor_actions(hp);variants['hawor']={'normal':reference}
        np.savez_compressed(dest/'hawor_reference.npz',**reference)
    # Check existing RGB arrays at transitions and representative ordinary frames.
    render_checks=0
    for model in ('v2','personal'):
        parent=v2 if model=='v2' else personal
        c=reports[model]['close_row'];samples=sorted(set([0,n//2,n-1,c-1,c,c+1]))
        for variant in ('normal','ours'):
            with np.load(parent/'data'/role/episode/f'{variant}_rgbd.npz',allow_pickle=False) as z:
                saved=z['rgb']
            for i in samples:
                for eye in (0,1):
                    d=variants[model][variant];action=d['action'][i].copy()
                    if not d['action_valid'][i]:action[:]=np.nan
                    rendered,_=render_virtual_gripper(clean['rgb'][i,eye],action,K[eye],T[i,eye],np.eye(4),cfg)
                    np.testing.assert_array_equal(rendered,saved[i,eye]);render_checks+=1
            del saved
    frames=[];images=0;geometry_checks=0;projection_checks=0;max_projection_error_px=0.
    for i,pf in enumerate(prior['frames_data']):
        marker=pf['marker_valid'];f=dict(row=i,index=pf['index'],time_s=pf['time_s'],timestamp_ns=pf['timestamp_ns'],
            marker_valid=marker,T_camera_marker=pf['T_camera_marker'],point_count=pf['point_count'],
            cloud=relative((pview/pf['cloud']).resolve(),root),mask=relative((pview/pf['mask']).resolve(),root),
            raw={eye:relative(pview/'frames'/f'{i:06d}.raw_{eye}.jpg',root) for eye in ('left','right')},
            clean={eye:relative(pview/'frames'/f'{i:06d}.clean_{eye}.jpg',root) for eye in ('left','right')},models={})
        skeletons={'old':previous['frames_data'][i]['old_skeleton'],
                   'v2':previous['frames_data'][i]['new_skeleton'],'personal':pf['new_skeleton']}
        if hp is not None:skeletons['hawor']=hp['joints_marker_m'][0,i] if marker else hp['joints_camera_m'][0,i]
        for model,versions in variants.items():
            a=versions['normal'];j=np.asarray(skeletons[model],float)
            modeldata=dict(skeleton=j,aperture_mm=float(np.linalg.norm(j[4]-j[8])*1000),
                state=int(a['grasp_state'][i]),review=bool(a.get('review_required',np.zeros(n,bool))[i]),variants={})
            if model=='hawor':modeldata['review']=bool(hp['bbox_interpolated'][0,i] or not hp['valid'][0,i])
            for variant,d in versions.items():
                valid=bool(marker and d['action_valid'][i]);pose=d['T_marker_grasp'][i]
                segments=gripper_segments(pose,d['grasp_state'][i],valid,cfg)
                if valid:
                    np.testing.assert_allclose(np.asarray(segments)[[2,3],1].mean(0),d['action'][i,:3],atol=1e-9)
                    np.testing.assert_allclose(pose[:3,:2].reshape(6),d['action'][i,3:9],atol=1e-9)
                    # Opening/closing changes width, never the pose origin.
                    for state in (0,1):
                        other=gripper_segments(pose,state,True,cfg)
                        np.testing.assert_allclose(other[[2,3],1].mean(0),pose[:3,3],atol=1e-9)
                    geometry_checks+=1
                item=dict(valid=valid,center=d['position_marker_m'][i],gripper=segments,
                    repaired=bool(d.get('xyz_repair_mask',np.zeros(n,bool))[i]),
                    unresolved=bool(d.get('xyz_unresolved_mask',np.zeros(n,bool))[i]),
                    hold=bool(d.get('closure_hold_mask',np.zeros(n,bool))[i]),
                    blend=bool(d.get('closure_blend_mask',np.zeros(n,bool))[i]),images={})
                for eye,name in enumerate(('left','right')):
                    if model in existing and variant in ('normal','ours'):
                        path=existing[model]/'frames'/f'{i:06d}.{variant}_{name}.jpg'
                        if not path.is_file():raise FileNotFoundError(path)
                    else:
                        action=d['action'][i].copy()
                        if not valid:action[:]=np.nan
                        rendered,diag=render_virtual_gripper(clean['rgb'][i,eye],action,K[eye],T[i,eye],np.eye(4),cfg)
                        if not valid:np.testing.assert_array_equal(rendered,clean['rgb'][i,eye])
                        elif i in (0,n//2,n-1,reports['personal']['close_row']):
                            points=np.concatenate([np.linspace(a,b,cfg.points_per_segment) for a,b in segments])
                            camera=np.linalg.inv(T[i,eye]);points=points@camera[:3,:3].T+camera[:3,3]
                            points=points[points[:,2]>.1];uv=points@K[eye].T;uv=uv[:,:2]/uv[:,2:]
                            # Legacy float32 rotations are orthonormalized by
                            # the RGB decoder; allow sub-0.0001-pixel roundoff.
                            np.testing.assert_allclose(diag['gripper_uv'],uv,atol=1e-4,rtol=0)
                            max_projection_error_px=max(max_projection_error_px,float(np.max(np.abs(np.asarray(diag['gripper_uv'])-uv))))
                            projection_checks+=1
                        path=root/'frames'/f'{i:06d}.{model}_{variant}_{name}.jpg'
                        if not cv2.imwrite(str(path),cv2.cvtColor(rendered,cv2.COLOR_RGB2BGR),[cv2.IMWRITE_JPEG_QUALITY,94]):raise IOError(path)
                        images+=1
                    item['images'][name]=relative(path,root)
                modeldata['variants'][variant]=item
            f['models'][model]=modeldata
        frames.append(f)
    for f in frames:
        for kind in ('cloud','mask'):
            path=root/f[kind]
            expected=f['point_count']*(15 if kind=='cloud' else 1)
            if path.stat().st_size!=expected:raise ValueError('Cloud or mask mismatch')
        for kind in ('raw','clean'):
            for path in f[kind].values():
                if not (root/path).is_file():raise FileNotFoundError(path)
    data=dict(episode=episode,role=role,frames=n,fps=prior['fps'],K=prior['K'],K_right=prior['K_right'],
        image_size=prior['image_size'],baseline_m=prior['baseline_m'],targets=prior['targets'],
        frames_data=frames,reports=reports)
    write(root/'episode.json',data)
    result=dict(status='passed',role=role,episode=episode,frames=n,generated_images=images,
        existing_render_pixel_checks=render_checks,geometry_checks=geometry_checks,projection_checks=projection_checks,
        max_projection_error_px=max_projection_error_px,
        close_reports=reports,source_sha256=hashes,model_grasp_labels_unchanged=True,
        protected_clean_background_shared=True,measured_cloud_unchanged=True,
        invalid_actions_not_rendered=True,training_started=False,robot_commands_sent=False)
    write(dest/'validation.json',result)
    print(json.dumps(dict(role=role,episode=episode,frames=n,status='passed',generated_images=images)),flush=True)
    return result


def main(args):
    cv2.setNumThreads(1)
    if args.output.exists():raise FileExistsError('Use a fresh review directory')
    manifest=json.loads((args.personal/'manifest.json').read_text())
    args.source=Path(manifest['source']);args.v2=Path(manifest['comparison_root'])
    args.output.mkdir(parents=True)
    shutil.copyfile(__file__,args.output/'builder_source.py')
    shutil.copyfile(ROOT/'scripts/skill_marker_gripper_review.py',args.output/'path_candidates_source.py')
    m=dict(title='虚拟夹爪 · 方法与路径对比',episodes=manifest['episodes'],roles=['head','fix'],
        frames_per_role=manifest['frames_per_role'],models=MODELS,variants=VARIANTS,
        gripper_config=asdict(CleanRGBConfig()),new_path_default_model='personal',
        purpose='five_episode_visual_review_only',default_mode='paths',
        close_hold_s=.2,close_blend_s=.3,original_sources_unchanged=True,
        reference_notes='HaWoR only FIX; own gap/palm .90/1.0 label; no target repair',
        source=str(args.source),v2=str(args.v2),personal=str(args.personal),hawor=str(args.hawor),
        script_sha256=sha(__file__),path_script_sha256=sha(ROOT/'scripts/skill_marker_gripper_review.py'))
    write(args.output/'manifest.json',m)
    write(args.output/'status.json',dict(stage='building',completed=0,total=10))
    results=[]
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        jobs=[pool.submit(build_sequence,args,ep,role) for role in ('head','fix') for ep in manifest['episodes']]
        for future in as_completed(jobs):
            results.append(future.result())
            write(args.output/'status.json',dict(stage='building',completed=len(results),total=10))
    # Small inputs and review geometry are hashed again after all processing.
    all_hashes={k:v for r in results for k,v in r['source_sha256'].items()}
    for path,digest in all_hashes.items():
        if sha(path)!=digest:raise ValueError('Source changed during build: '+path)
    write(args.output/'validation.json',dict(status='passed',sequences=len(results),
        frames=sum(r['frames'] for r in results),generated_images=sum(r['generated_images'] for r in results),
        source_files_verified=len(all_hashes),source_unchanged=True,
        existing_render_pixel_checks=sum(r['existing_render_pixel_checks'] for r in results),
        geometry_checks=sum(r['geometry_checks'] for r in results),
        projection_checks=sum(r['projection_checks'] for r in results),training_started=False,robot_commands_sent=False))
    write(args.output/'summary.json',results)
    shutil.copyfile(ROOT/'skills/skill-marker/assets/gripper_compare.html',args.output/'index.html')
    write(args.output/'status.json',dict(stage='complete',completed=10,total=10,viewer='index.html'))
    print(args.output/'index.html',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--personal',type=Path,default=ROOT/'our_data/1112_50_marker_personal_mano_pilot5')
    p.add_argument('--hawor',type=Path,default=ROOT/'our_data/1112_50_hawor_fix5')
    p.add_argument('--output',type=Path,default=ROOT/'our_data/1112_50_gripper_compare_pilot5')
    p.add_argument('--workers',type=int,default=2)
    main(p.parse_args())
