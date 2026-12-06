#!/usr/bin/env python3
"""Append bounded XYZ candidates to an existing, validated five-episode review."""
from __future__ import annotations
import argparse
from concurrent.futures import ThreadPoolExecutor,as_completed
import json
from pathlib import Path
import shutil
import sys
import cv2
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from build_skill_marker_gripper_compare import read,write,sha,relative
from build_skill_marker_pilot import gripper_segments
from preprocess.EmbodimentCleanRGB import CleanRGBConfig,render_virtual_gripper
from skill_marker_gripper_review import first_close,stabilize_close
from skill_marker_xyz_smoothing import smooth_xyz,valid_blocks,motion_summary

EXTRA=[dict(id='xyz10',label='XYZ · 限改 1 cm',note='σ 0.10 s · 前后各 0.30 s',color='#72b4ff'),
       dict(id='xyz20',label='XYZ · 限改 2 cm',note='相同窗口 · 更大改点上限',color='#52d9b0'),
       dict(id='xyz20_hold',label='2 cm + 闭合稳位',note='平滑后稳住 0.2 s，再接回搬运',color='#f18dad')]


def sequence(root,manifest,role,episode):
    cfg=CleanRGBConfig();view=root/'viewer'/role/episode;folder=root/'data'/role/episode
    receipt_path=folder/'xyz_validation.json'
    if receipt_path.exists():
        receipt=json.loads(receipt_path.read_text())
        assert receipt['status']=='passed'
        for p,digest in {**receipt['source_sha256'],**receipt['candidate_sha256']}.items():
            if sha(p)!=digest:raise ValueError('Existing XYZ receipt differs: '+p)
        return receipt
    data=json.loads((view/'episode.json').read_text());n=data['frames']
    baseline=Path(manifest['source']);personal=Path(manifest['personal'])
    sources={};candidates={};metrics={}
    def track(path):sources[str(path.resolve())]=sha(path);return path
    cleanpath=personal/'data'/role/episode/'cleaned_rgb.npz'
    prior=json.loads((folder/'validation.json').read_text())
    if sha(cleanpath)!=prior['source_sha256'][str(cleanpath.resolve())]:raise ValueError('Clean background changed')
    clean=read(track(cleanpath))
    rgbd=baseline/'data'/role/'normal'/episode/'rgbd.npz'
    if sha(rgbd)!=prior['source_sha256'][str(rgbd.resolve())]:raise ValueError('RGB-D calibration changed')
    sources[str(rgbd.resolve())]=prior['source_sha256'][str(rgbd.resolve())]
    with np.load(rgbd,allow_pickle=False) as z:K=z['camera_matrix'];T=z['T_marker_camera']
    geometry_checks=0;projection_checks=0;image_count=0;max_projection_error=0.
    for model in ('old','v2','personal'):
        src=(baseline/'data'/role/'normal'/episode/'actions_marker_smoothed.npz' if model=='old'
             else Path(manifest[model])/'data'/role/episode/'normal.npz')
        normal=read(track(src));close=first_close(normal)
        np.testing.assert_array_equal(normal['frame_index'],clean['frame_index'])
        np.testing.assert_array_equal(normal['head_image_timestamp_ns'],clean['head_image_timestamp_ns'])
        outputs={};reports={}
        outputs['xyz10'],reports['xyz10']=smooth_xyz(normal,.01)
        outputs['xyz20'],reports['xyz20']=smooth_xyz(normal,.02)
        outputs['xyz20_hold'],reports['xyz20_hold']=stabilize_close(outputs['xyz20'])
        metrics[model]=reports
        for variant,out in outputs.items():
            path=folder/f'{model}_{variant}.npz'
            if path.exists():raise FileExistsError('Partial XYZ run needs review: '+str(path))
            for key in ('frame_index','head_image_timestamp_ns','time_s','grasp_state','grasp_valid','pose_valid','action_valid'):
                np.testing.assert_array_equal(out[key],normal[key])
            np.testing.assert_array_equal(out['action'][:,3:],normal['action'][:,3:])
            np.testing.assert_array_equal(out['T_marker_grasp'][:,:3,:3],normal['T_marker_grasp'][:,:3,:3])
            if variant!='xyz20_hold':
                bound=.01 if variant=='xyz10' else .02
                delta=np.linalg.norm(out['position_marker_m']-normal['position_marker_m'],axis=1)
                assert np.nanmax(delta)<=bound+1e-10
                anchors=reports[variant]['endpoint_anchor_rows']
                np.testing.assert_array_equal(out['action'][anchors],normal['action'][anchors])
                np.testing.assert_array_equal(out['action'][~normal['action_valid']],normal['action'][~normal['action_valid']])
            elif reports[variant]['status']=='passed':
                r=reports[variant];anchor=outputs['xyz20']['position_marker_m'][close-1]
                np.testing.assert_allclose(out['position_marker_m'][out['closure_hold_mask']],np.broadcast_to(anchor,(out['closure_hold_mask'].sum(),3)),atol=1e-12)
                np.testing.assert_array_equal(out['action'][r['rejoin_row']:],outputs['xyz20']['action'][r['rejoin_row']:])
            np.savez_compressed(path,**out);candidates[str(path.resolve())]=sha(path)
            data['reports'][model][variant]=reports[variant]
            for i,f in enumerate(data['frames_data']):
                np.testing.assert_equal(f['index'],int(normal['frame_index'][i]))
                assert f['timestamp_ns']==str(int(normal['head_image_timestamp_ns'][i]))
                valid=bool(out['action_valid'][i] and f['marker_valid']);pose=out['T_marker_grasp'][i]
                segments=gripper_segments(pose,out['grasp_state'][i],valid,cfg)
                v=dict(valid=valid,center=out['position_marker_m'][i],gripper=segments,repaired=False,unresolved=False,
                    smoothed=bool(out['xyz_smoothing_mask'][i]),
                    smoothing_change_mm=float(np.linalg.norm(out['position_marker_m'][i]-normal['position_marker_m'][i])*1000),
                    hold=bool(out['closure_hold_mask'][i]),blend=bool(out['closure_blend_mask'][i]),images={})
                if valid:
                    np.testing.assert_allclose(segments[[2,3],1].mean(0),out['action'][i,:3],atol=1e-9)
                    geometry_checks+=1
                for eye,name in enumerate(('left','right')):
                    action=out['action'][i].copy()
                    if not valid:action[:]=np.nan
                    rendered,diag=render_virtual_gripper(clean['rgb'][i,eye],action,K[eye],T[i,eye],np.eye(4),cfg)
                    if not valid:np.testing.assert_array_equal(rendered,clean['rgb'][i,eye])
                    elif i in (0,n//2,n-1,close):
                        points=np.concatenate([np.linspace(a,b,cfg.points_per_segment) for a,b in segments])
                        camera=np.linalg.inv(T[i,eye]);points=points@camera[:3,:3].T+camera[:3,3]
                        points=points[points[:,2]>.1];uv=points@K[eye].T;uv=uv[:,:2]/uv[:,2:]
                        np.testing.assert_allclose(diag['gripper_uv'],uv,atol=1e-4,rtol=0)
                        max_projection_error=max(max_projection_error,float(np.abs(np.asarray(diag['gripper_uv'])-uv).max()))
                        projection_checks+=1
                    image=view/'frames'/f'{i:06d}.{model}_{variant}_{name}.jpg'
                    assert cv2.imwrite(str(image),cv2.cvtColor(rendered,cv2.COLOR_RGB2BGR),[cv2.IMWRITE_JPEG_QUALITY,94])
                    v['images'][name]=relative(image,view);image_count+=1
                f['models'][model]['variants'][variant]=v
    for p,digest in sources.items():
        if sha(p)!=digest:raise ValueError('Input changed: '+p)
    shutil.copyfile(view/'episode.json',folder/'episode_before_xyz.json')
    write(view/'episode.json',data)
    receipt=dict(status='passed',role=role,episode=episode,frames=n,source_sha256=sources,
        candidate_sha256=candidates,metrics=metrics,geometry_checks=geometry_checks,
        projection_checks=projection_checks,max_projection_error_px=max_projection_error,
        generated_images=image_count,prior_variants_unchanged=True,grasp_rotation_timestamps_unchanged=True,
        source_unchanged=True,measured_pointcloud_unchanged=True)
    write(receipt_path,receipt)
    print(json.dumps(dict(role=role,episode=episode,status='passed',images=image_count)),flush=True)
    return receipt


def main(args):
    cv2.setNumThreads(1);root=args.output.resolve();manifest=json.loads((root/'manifest.json').read_text())
    if json.loads((root/'validation.json').read_text())['status']!='passed':raise ValueError('Baseline review not validated')
    provenance=root/'provenance/xyz_smoothing';provenance.mkdir(parents=True,exist_ok=True)
    if not (provenance/'manifest_before_xyz.json').exists():shutil.copyfile(root/'manifest.json',provenance/'manifest_before_xyz.json')
    for path in [Path(__file__),ROOT/'scripts/skill_marker_xyz_smoothing.py',ROOT/'scripts/skill_marker_gripper_review.py',ROOT/'scripts/test_skill_marker_xyz_smoothing.py']:
        shutil.copyfile(path,provenance/path.name)
    results=[];write(root/'xyz_status.json',dict(stage='processing',completed=0,total=10))
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        jobs=[pool.submit(sequence,root,manifest,role,ep) for role in ('head','fix') for ep in manifest['episodes']]
        for future in as_completed(jobs):
            results.append(future.result());write(root/'xyz_status.json',dict(stage='processing',completed=len(results),total=10))
    existing={v['id'] for v in manifest['variants']}
    manifest['variants'] += [v for v in EXTRA if v['id'] not in existing]
    manifest['comparison_groups']={'paths':['normal','ours','pick5','pick10','normal_hold','hold'],
                                   'xyz':['normal','xyz10','xyz20','xyz20_hold']}
    manifest.update(default_mode='xyz',default_display='cloud',xyz_summary='xyz_summary.json')
    write(root/'manifest.json',manifest);write(root/'xyz_summary.json',results)
    write(root/'xyz_validation.json',dict(status='passed',sequences=10,frames=sum(r['frames'] for r in results),
        candidates=sum(len(r['candidate_sha256']) for r in results),generated_images=sum(r['generated_images'] for r in results),
        geometry_checks=sum(r['geometry_checks'] for r in results),projection_checks=sum(r['projection_checks'] for r in results),
        grasp_rotation_timestamps_unchanged=True,prior_variants_unchanged=True,source_unchanged=True,
        smoothing_contract=dict(sigma_s=.10,support_each_side_s=.30,point_change_bounds_mm=[10,20],max_gap_s=.12,
            event_and_gap_endpoints_locked=True,targets_used=False),training_started=False,robot_commands_sent=False))
    write(root/'xyz_status.json',dict(stage='complete',completed=10,total=10))
    print(root/'index.html',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,default=ROOT/'our_data/1112_50_gripper_compare_pilot5')
    p.add_argument('--workers',type=int,default=2)
    main(p.parse_args())
