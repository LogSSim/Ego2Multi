"""FIX-only, rotation-only HaWoR versus nn_v5 pinch-frame review.

All candidates retain the selected ours XYZ, timestamps, and binary grasp.
HaWoR joints are the existing official temporal predictions, not a new fit.
"""
from __future__ import annotations
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import shutil
import sys
import cv2
import numpy as np
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from build_skill_marker_gripper_compare import read, write, sha, relative
from build_skill_marker_pilot import gripper_segments
from preprocess.EmbodimentCleanRGB import CleanRGBConfig, render_virtual_gripper
from review_skill_marker_table_collision import clearance, stats

SPECS = [dict(id='old_mcp', label='当前 ours 姿态', color='#9baec2', model='old', variant='xyz20', note='旧骨架 · 指根 / 手腕方向'),
         dict(id='hawor_mcp', label='HaWoR · 掌部方向', color='#f0b970', model='hawor_mcp', variant='normal', note='换 HaWoR · 保留指根 / 手腕定义'),
         dict(id='old_pinch', label='旧骨架 · 捏取方向', color='#72b4ff', model='old_pinch', variant='normal', note='指尖开合轴 · 指根到捏取中点'),
         dict(id='hawor_pinch', label='HaWoR · 捏取方向', color='#52d9b0', model='hawor_pinch', variant='normal', note='HaWoR 关节构建局部捏取坐标')]


def frames_from_joints(joints, valid, pinch=True, min_gap_m=.015, min_lever_m=.015):
    """Right-handed frame. Degenerate/missing geometry remains invalid."""
    j = np.asarray(joints, float); n = len(j)
    rot = np.full((n,3,3), np.nan)
    good = np.asarray(valid, bool).copy() & np.isfinite(j[:,[0,2,4,5,8]]).all((1,2))
    x0 = j[:,8]-j[:,4] if pinch else j[:,5]-j[:,2]
    arm = (j[:,4]+j[:,8]-j[:,2]-j[:,5])/2 if pinch else (j[:,2]+j[:,5])/2-j[:,0]
    gap = np.linalg.norm(x0, axis=1)
    good &= gap >= min_gap_m
    x = x0/np.maximum(gap[:,None], 1e-12)
    y0 = arm-(arm*x).sum(1)[:,None]*x
    lever = np.linalg.norm(y0, axis=1); good &= lever >= min_lever_m
    y = y0/np.maximum(lever[:,None], 1e-12)
    z = np.cross(x, y); y = np.cross(z, x)
    rot[good] = np.stack([x,y,z],axis=-1)[good]
    return rot, good, dict(gap_m=gap, approach_lever_m=lever)


def replace_rotation(source, rot, valid, variant):
    out = {k:v.copy() for k,v in source.items()}
    out['T_marker_grasp'][:,:3,:3] = rot
    out['rotation_matrix'] = rot.copy()
    out['rotation_6d'] = rot[:,:,:2].reshape(-1,6)
    out['action'][:,3:9] = out['rotation_6d']
    out['quaternion_xyzw'] = np.full((len(rot),4),np.nan)
    out['rpy_xyz_rad'] = np.full((len(rot),3),np.nan)
    if np.any(valid):
        out['quaternion_xyzw'][valid] = Rotation.from_matrix(rot[valid]).as_quat()
        out['rpy_xyz_rad'][valid] = Rotation.from_matrix(rot[valid]).as_euler('xyz')
    out['pose_valid'] &= valid; out['action_valid'] &= valid
    meta = json.loads(str(source['metadata_json']))
    meta.update(stage='rotation_only_hawor_pinch_review', orientation_variant=variant,
        current_ours_xyz_preserved=True, original_binary_grasp_preserved=True,
        original_grasp_and_rotation_preserved=False, original_rotation_preserved=False,
        orientation_future_frames_used=True, new_orientation_smoothing=False,
        purpose='FIX five-episode orientation comparison; not selected production action',
        head_orientation_inferred=False)
    out['metadata_json'] = np.asarray(json.dumps(meta,ensure_ascii=False))
    return out


def distribution(a):
    a = np.asarray(a,float); a=a[np.isfinite(a)]
    return dict(count=len(a),median=float(np.median(a)),p95=float(np.percentile(a,95)),mean=float(np.mean(a))) if len(a) else dict(count=0,median=None,p95=None,mean=None)


def angles2d(a,b,axis=False):
    dot = np.sum(a*b,axis=-1)/(np.linalg.norm(a,axis=-1)*np.linalg.norm(b,axis=-1))
    if axis: dot = abs(dot)
    return np.degrees(np.arccos(np.clip(dot,-1,1)))


def observation_angles(data, rot, valid, obs, transforms):
    n=len(rot); x=np.full((n,2),np.nan); y=x.copy()
    # Same detected-image geometry for all candidates, not each model's own joints.
    for eye,name in enumerate(['left','right']):
        uv=obs[f'keypoints_{name}_2d_px']; score=obs[f'scores_{name}']
        known=obs[f'keypoint_valid_{name}']
        tipvec=uv[:,8]-uv[:,4]
        approach=(uv[:,4]+uv[:,8]-uv[:,2]-uv[:,5])/2
        K=obs[f'camera_matrix_{name}']; M=transforms.copy()
        if eye: M[:,0,3]-=float(obs['stereo_baseline_m'])
        C=data['position_marker_m'];points=np.stack([C-.04*rot[:,:,0],C+.04*rot[:,:,0],C-.08*rot[:,:,1],C],axis=1)
        camera=np.einsum('nij,nkj->nki',M[:,:3,:3],points)+M[:,None,:3,3]
        pixels=camera[...,:2]/camera[...,2:]*[K[0,0],K[1,1]]+K[:2,2]
        gx=pixels[:,1]-pixels[:,0];gy=pixels[:,3]-pixels[:,2]
        vx=valid&known[:,[4,8]].all(1)&(score[:,[4,8]]>.5).all(1)&(np.linalg.norm(tipvec,axis=1)>10)&(np.linalg.norm(gx,axis=1)>2)
        vy=vx&known[:,[2,5]].all(1)&(score[:,[2,5]]>.5).all(1)&(np.linalg.norm(approach,axis=1)>10)&(np.linalg.norm(gy,axis=1)>2)
        x[vx,eye]=angles2d(gx[vx],tipvec[vx],axis=True)
        y[vy,eye]=angles2d(gy[vy],approach[vy])
    return x,y


def build_sequence(root, manifest, episode):
    source=Path(manifest['source']);view=root/'viewer/fix'/episode
    dest=root/'orientation_review'/episode;dest.mkdir(parents=True,exist_ok=False)
    (dest/'frames').mkdir();sources={}
    def track(p):sources[str(p.resolve())]=sha(p);return p
    baseline=read(track(root/'data/fix'/episode/'old_xyz20.npz'))
    prior=json.loads(track(view/'episode.json').read_text());n=prior['frames']
    hp=read(track(Path(manifest['hawor'])/'episodes'/episode/'hawor.npz'))
    reference=read(track(root/'data/fix'/episode/'hawor_reference.npz'))
    obs=read(track(source/'hand/fix'/episode/'nn_v5/episodes'/episode/'stereo_observations.npz'))
    cleanpath=Path(manifest['personal'])/'data/fix'/episode/'cleaned_rgb.npz'
    receipt=json.loads((root/'data/fix'/episode/'validation.json').read_text())
    assert sha(cleanpath)==receipt['source_sha256'][str(cleanpath.resolve())]
    clean=read(track(cleanpath));rgbd=source/'data/fix/normal'/episode/'rgbd.npz'
    assert sha(rgbd)==receipt['source_sha256'][str(rgbd.resolve())]
    track(rgbd)
    with np.load(rgbd,allow_pickle=False) as z:K=z['camera_matrix'];transforms=z['T_marker_camera']
    table=json.loads(track(root/'table_review'/f'{episode}.json').read_text());plane=table['plane']
    for a,k in [(hp,'image_timestamp_ns'),(obs,'zed_image_timestamp_ns'),(clean,'head_image_timestamp_ns')]:
        np.testing.assert_array_equal(a['frame_index'],baseline['frame_index'])
        np.testing.assert_array_equal(a[k],baseline['head_image_timestamp_ns'])
    np.testing.assert_allclose(hp['T_camera_marker'],[f['T_camera_marker'] for f in prior['frames_data']],atol=1e-8)
    oldj=np.array([f['models']['old']['skeleton'] for f in prior['frames_data']])
    hj=hp['joints_marker_m'][0].astype(float)
    good=baseline['action_valid']&hp['valid'][0]&hp['marker_valid']&~hp['bbox_interpolated'][0]
    rp,vp,dp=frames_from_joints(oldj,good)
    rh,vh,dh=frames_from_joints(hj,good)
    rm,vm,_=frames_from_joints(hj,good,pinch=False)
    # Existing reference independently called the original HumanEgo builder.
    np.testing.assert_allclose(rm[vm],reference['T_marker_grasp'][vm,:3,:3],atol=2e-6)
    variants={'old_mcp':baseline,
        'hawor_mcp':replace_rotation(baseline,rm,vm,'hawor_mcp'),
        'old_pinch':replace_rotation(baseline,rp,vp,'old_pinch'),
        'hawor_pinch':replace_rotation(baseline,rh,vh,'hawor_pinch')}
    result=dict(episode=episode,frames=n,specs=SPECS,reports={},frames_data=[dict(models={}) for _ in range(n)],
        table_frame_values={},source_sha256=sources,candidate_sha256={},diagnostics={},common_rows=[])
    cfg=CleanRGBConfig();c=prior['reports']['old']['close_row'];checks=0;images=0
    for name,out in variants.items():
        valid=out['action_valid'];rot=out['T_marker_grasp'][:,:3,:3]
        for key in ['position_marker_m','frame_index','time_s','head_image_timestamp_ns','grasp_state','grasp_valid']:
            np.testing.assert_array_equal(out[key],baseline[key])
        np.testing.assert_array_equal(out['action'][:,:3],baseline['action'][:,:3])
        np.testing.assert_array_equal(out['action'][:,9],baseline['action'][:,9])
        np.testing.assert_allclose(rot[valid].transpose(0,2,1)@rot[valid],np.broadcast_to(np.eye(3),(valid.sum(),3,3)),atol=2e-6)
        assert np.min(np.linalg.det(rot[valid]))>.99999
        if name!='old_mcp':
            np.savez_compressed(dest/f'{name}.npz',**out);result['candidate_sha256'][str((dest/f'{name}.npz').resolve())]=sha(dest/f'{name}.npz')
        dt=np.diff(baseline['time_s']);pairs=valid[1:]&valid[:-1]&(dt>0)&(dt<=.12)
        speed=np.full(n-1,np.nan)
        speed[pairs]=np.degrees(Rotation.from_matrix(rot[:-1][pairs].transpose(0,2,1)@rot[1:][pairs]).magnitude())/dt[pairs]
        xa,ya=observation_angles(out,rot,valid,obs,hp['T_camera_marker'])
        delta=np.full(n,np.nan);baseR=baseline['T_marker_grasp'][:,:3,:3]
        delta[valid]=np.degrees(Rotation.from_matrix(baseR[valid].transpose(0,2,1)@rot[valid]).magnitude())
        detail=dict(valid_frames=int(valid.sum()),angular_speed_deg_s=distribution(speed),
                    projected_x_angle_deg=distribution(xa),projected_y_angle_deg=distribution(ya),
                    rotation_change_deg=distribution(delta),x_angles=xa,y_angles=ya,angular_speeds=speed,
                    close_row=c,close_xyz_step_mm=prior['reports']['old']['close_xyz_step_mm'])
        result['reports'][name]=detail;result['table_frame_values'][name]=[]
        for i,f in enumerate(prior['frames_data']):
            pose=out['T_marker_grasp'][i];segments=gripper_segments(pose,out['grasp_state'][i],bool(valid[i]),cfg)
            coll=clearance(segments,plane) if valid[i] else None
            result['table_frame_values'][name].append(coll)
            if name=='old_mcp':continue
            srcmodel=f['models']['old'] if name=='old_pinch' else f['models']['hawor']
            model=dict(skeleton=srcmodel['skeleton'],aperture_mm=srcmodel['aperture_mm'],
                state=int(baseline['grasp_state'][i]),review=bool(srcmodel['review']),variants={})
            value=dict(valid=bool(valid[i]),center=out['position_marker_m'][i],gripper=segments,
                repaired=False,unresolved=not bool(valid[i]),hold=False,blend=False,images={},
                orientation_changed=True,rotation_change_deg=delta[i])
            if valid[i]:
                np.testing.assert_allclose(segments[[2,3],1].mean(0),out['position_marker_m'][i],atol=1e-10);checks+=1
            for eye,eye_name in enumerate(['left','right']):
                action=out['action'][i].copy()
                if not valid[i]:action[:]=np.nan
                rgb,diag=render_virtual_gripper(clean['rgb'][i,eye],action,K[eye],transforms[i,eye],np.eye(4),cfg)
                if valid[i] and i in [0,c-1,c,c+1,n-1]:
                    points=np.concatenate([np.linspace(a,b,cfg.points_per_segment) for a,b in segments])
                    M=np.linalg.inv(transforms[i,eye]);q=points@M[:3,:3].T+M[:3,3];q=q[q[:,2]>.1]
                    uv=q@K[eye].T;uv=uv[:,:2]/uv[:,2:]
                    np.testing.assert_allclose(diag['gripper_uv'],uv,atol=1e-4);checks+=1
                path=dest/'frames'/f'{i:06d}.{name}_{eye_name}.jpg'
                assert cv2.imwrite(str(path),cv2.cvtColor(rgb,cv2.COLOR_RGB2BGR),[cv2.IMWRITE_JPEG_QUALITY,94])
                value['images'][eye_name]=relative(path,view);images+=1
            model['variants']['normal']=value;result['frames_data'][i]['models'][name]=model
    common=np.array([all(result['table_frame_values'][k][i] is not None for k in variants) for i in range(n)])
    result['common_rows']=np.flatnonzero(common)
    for name in variants:
        result['reports'][name]['collision']=stats([v['min_mm'] for i,v in enumerate(result['table_frame_values'][name]) if common[i]])
    for path,digest in sources.items():assert sha(path)==digest
    result['validation']=dict(status='passed',xyz_and_grasp_and_timestamps_exact=True,source_unchanged=True,
        proper_right_handed_rotations=True,geometry_projection_checks=checks,generated_images=images,
        source_hawor_detected_frames=int(hp['detected'][0].sum()),source_hawor_interpolated_boxes=int(hp['bbox_interpolated'][0].sum()),
        pinch_gap_min_mm=min(dp['gap_m'].min(),dh['gap_m'].min())*1000,
        pinch_lever_min_mm=min(dp['approach_lever_m'].min(),dh['approach_lever_m'].min())*1000)
    write(dest/'episode.json',result)
    print(json.dumps(dict(episode=episode,frames=n,images=images,status='passed')),flush=True)
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True);p.add_argument('--workers',type=int,default=2)
    args=p.parse_args();root=args.output.resolve();manifest=json.loads((root/'manifest.json').read_text())
    dest=root/'orientation_review';dest.mkdir(exist_ok=False)
    cv2.setNumThreads(1)
    write(dest/'status.json',dict(stage='processing',completed=0,total=5))
    with ThreadPoolExecutor(args.workers) as pool:
        futures=[pool.submit(build_sequence,root,manifest,ep) for ep in manifest['episodes']]
        reports=[]
        for f in futures:
            reports.append(f.result());write(dest/'status.json',dict(stage='processing',completed=len(reports),total=5))
    summary=dict(status='complete',camera='fix',frames=sum(r['frames'] for r in reports),
        specs=SPECS,variants={},comparison='same ours XYZ and binary gripper, change rotation only',
        head_results_available=False,observations_are_not_ground_truth=True,new_temporal_smoothing=False,
        root_rotation_directly_used=False,primary_ours_replaced=False,
        observation_limit='Sapiens2 detections also constrain nn_v5 fitting; this is observation agreement, not independent accuracy.',
        comparison_smoothing='Current ours retains its existing postfilter; no new rotation filter was added to candidates.')
    names=[s['id'] for s in SPECS]
    all_x={name:np.concatenate([r['reports'][name]['x_angles'] for r in reports]) for name in names}
    all_y={name:np.concatenate([r['reports'][name]['y_angles'] for r in reports]) for name in names}
    common_x=np.logical_and.reduce([np.isfinite(all_x[name]) for name in names])
    common_y=np.logical_and.reduce([np.isfinite(all_y[name]) for name in names])
    for name in [s['id'] for s in SPECS]:
        values=[v['min_mm'] for r in reports for i,v in enumerate(r['table_frame_values'][name]) if i in set(r['common_rows'])]
        x=all_x[name][common_x];y=all_y[name][common_y];speed=np.concatenate([r['reports'][name]['angular_speeds'] for r in reports])
        summary['variants'][name]=dict(collision=stats(values),projected_x_angle_deg=distribution(x),projected_y_angle_deg=distribution(y),angular_speed_deg_s=distribution(speed))
    write(dest/'summary.json',summary);write(dest/'status.json',dict(stage='complete',completed=5,total=5))
    shutil.copyfile(__file__,dest/Path(__file__).name)


if __name__=='__main__':main()
