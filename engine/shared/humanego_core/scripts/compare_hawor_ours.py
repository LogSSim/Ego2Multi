#!/usr/bin/env python3
"""Compare the five HaWoR trials to the existing nn_v5 skeleton/ours action.

Reports disagreement and measurement consistency, never ground-truth accuracy.
The final target-guided ours action is kept distinct from its nn_v5 skeleton.
"""
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
from run_hawor_fixed_review import plain, read, write, transform, sha
import cv2
import h5py
import numpy as np

HAWOR = ROOT / 'our_data/1112_50_hawor_fix5'
OURS = ROOT / 'our_data/1112_50_marker'
OUT = ROOT / 'our_data/1112_50_hawor_ours_compare'


def load(path):
    with np.load(path, allow_pickle=False) as z:
        return {k:z[k].copy() for k in z.files}


def stats(values):
    values = np.asarray(values)
    values = values[np.isfinite(values)]
    return dict(count=len(values), median=float(np.median(values)), mean=float(np.mean(values)),
                p95=float(np.percentile(values,95))) if len(values) else dict(count=0,median=None,mean=None,p95=None)


def project(points,K,baseline=0.):
    p = points.copy()
    p[...,0] -= baseline
    q = p @ K.T
    return q[...,:2] / q[...,2:]


def depth_residual(points,depth,K):
    uv = project(points,K)
    result = np.full(points.shape[:-1],np.nan)
    for side in range(len(points)):
        for joint,(x,y) in enumerate(uv[side]):
            if not np.isfinite([x,y]).all():
                continue
            col,row = int(round(x)),int(round(y))
            if 1 <= row < depth.shape[0]-1 and 1 <= col < depth.shape[1]-1:
                samples=depth[row-1:row+2,col-1:col+2]
                samples=samples[np.isfinite(samples)&(samples>.1)&(samples<3)]
                if len(samples):result[side,joint]=points[side,joint,2]-np.median(samples)
    return result


def main():
    cv2.setNumThreads(1)
    OUT.mkdir(exist_ok=True)
    manifest=read(HAWOR/'manifest.json')
    write(OUT/'manifest.json',manifest)
    shutil.copyfile(HAWOR/'mano_faces.bin',OUT/'mano_faces.bin')
    summary=[]
    pooled={key:[] for key in ['joint','root_relative','wrist','tips','center_ours','opening','depth_hawor','depth_nn_v5']}
    for index,item in enumerate(manifest['episodes']):
        name=item['episode'];old=HAWOR/'episodes'/name;dest=OUT/'episodes'/name;dest.mkdir(parents=True,exist_ok=True)
        hp=load(old/'hawor.npz')
        paths=dict(hawor=old/'hawor.npz',nn_v5=OURS/'hand/fix'/name/'nn_v5/episodes'/name/'nn_v5_stereo_fit.npz',
                   ours=OURS/'data/fix/ours'/name/'actions_marker_ours.npz',
                   normal=OURS/'data/fix/normal'/name/'actions_marker_smoothed.npz',
                   raw=OURS/'data/fix/normal'/name/'actions_marker_raw.npz')
        fit,ours,normal,raw=[load(paths[k]) for k in ['nn_v5','ours','normal','raw']]
        for data in [fit,ours,normal,raw]:np.testing.assert_array_equal(hp['frame_index'],data['frame_index'])
        np.testing.assert_array_equal(hp['image_timestamp_ns'],fit['zed_image_timestamp_ns'])
        np.testing.assert_array_equal(hp['image_timestamp_ns'],ours['head_image_timestamp_ns'])
        np.testing.assert_allclose(hp['K'],fit['camera_matrix'],atol=1e-9,rtol=0)
        n=len(hp['frame_index']);a=hp['joints_camera_m'][0].astype(float);b=fit['keypoints_camera_m_standard21'].astype(float)
        skeleton_valid=hp['valid'][0]&fit['valid']
        T=np.linalg.inv(hp['T_camera_marker'])
        am=(a[:,4]+a[:,8])/2;bm=(b[:,4]+b[:,8])/2
        am_marker=transform(T,am[:,None])[:,0];bm_marker=transform(T,bm[:,None])[:,0]
        np.testing.assert_allclose(bm_marker,raw['position_marker_m'],atol=2e-7,rtol=0)
        joint=np.linalg.norm(a-b,axis=-1)*1000
        relative=np.linalg.norm((a-a[:,:1])-(b-b[:,:1]),axis=-1)*1000
        center_ours=np.linalg.norm(am_marker-ours['position_marker_m'],axis=-1)*1000
        center_raw=np.linalg.norm(am-bm,axis=-1)*1000
        opening_a=np.linalg.norm(a[:,4]-a[:,8],axis=-1)*1000
        opening_b=np.linalg.norm(b[:,4]-b[:,8],axis=-1)*1000
        action_valid=skeleton_valid&ours['action_valid']&hp['marker_valid']
        correction=np.linalg.norm(ours['position_marker_m']-bm_marker,axis=-1)*1000
        interpolation=np.linalg.norm(ours['position_marker_m']-normal['position_marker_m'],axis=-1)*1000
        baseline=float(fit['stereo_baseline_m']);K=hp['K'];Kr=fit['camera_matrix_right']
        reprojection=np.stack([[np.linalg.norm(project(joints,K)-fit['left_uv'],axis=-1),
                               np.linalg.norm(project(joints,Kr,baseline)-fit['right_uv'],axis=-1)] for joints in [a,b]])
        stereo_valid=fit['stereo_measurement_valid']&skeleton_valid[:,None]
        stereo_distance=np.stack([np.linalg.norm(joints-fit['stereo_points_camera_m'],axis=-1)*1000 for joints in [a,b]])
        depth=np.full((2,n,21),np.nan)
        display=read(old/'episode.json')
        with h5py.File(item['source'],'r') as capture:
            for i,frame in enumerate(display['frames_data']):
                depth[:,i]=depth_residual(np.stack([a[i],b[i]]),capture['data/fix_depth_m'][i],K)*1000
                right=dest/f'{i:06d}.right.jpg'
                if not right.exists():
                    if not cv2.imwrite(str(right),cv2.cvtColor(capture['data/fix_right_rgb'][i],cv2.COLOR_RGB2BGR),[cv2.IMWRITE_JPEG_QUALITY,92]):raise IOError(right)
                for field in ['cloud','rgb']:
                    frame[field]=os.path.relpath((old/frame[field]).resolve(),dest)
                for hand in frame['hands']:hand['mesh']=os.path.relpath(old/hand['mesh'],dest)
                frame['rgb_right']=right.name
                bmarker=transform(T[i:i+1],b[i:i+1])[0]
                np.testing.assert_allclose(np.array(frame['reference_skeleton']),bmarker,atol=2e-7)
                frame.update(reference_skeleton=bmarker,ours_center=ours['position_marker_m'][i],
                             ours_valid=bool(ours['action_valid'][i]),hawor_center=am_marker[i],
                             raw_center=bm_marker[i],ours_repaired=bool(ours['xyz_repair_mask'][i]),
                             joint_difference_mm=float(np.median(joint[i])),
                             root_relative_difference_mm=float(np.median(relative[i,1:])),
                             center_difference_mm=float(center_ours[i]) if action_valid[i] else None,
                             left_uv=fit['left_uv'][i],right_uv=fit['right_uv'][i],stereo_supported=fit['stereo_measurement_valid'][i])
        common_depth=np.isfinite(depth).all(0)&skeleton_valid[:,None]
        m=dict(episode=name,frames=n,common_skeleton_frames=int(skeleton_valid.sum()),common_action_frames=int(action_valid.sum()),
               joint_disagreement_mm=stats(joint[skeleton_valid]),wrist_disagreement_mm=stats(joint[skeleton_valid,0]),
               root_relative_disagreement_mm=stats(relative[skeleton_valid,1:]),tip_disagreement_mm=stats(joint[skeleton_valid][:,[4,8]]),
               midpoint_disagreement_raw_mm=stats(center_raw[skeleton_valid]),midpoint_disagreement_ours_mm=stats(center_ours[action_valid]),
               aperture_disagreement_mm=stats(np.abs(opening_a-opening_b)[skeleton_valid]),
               total_ours_vs_raw_displacement_mm=stats(correction[skeleton_valid]),
               ours_interpolated_frames=int(ours['xyz_repair_mask'].sum()),ours_invalid_action_frames=int((~ours['action_valid']).sum()),
               ours_interpolation_displacement_mm=stats(interpolation[ours['xyz_repair_mask']]),
               stereo_joint_support=int(stereo_valid.sum()),joint_frame_count=int(skeleton_valid.sum()*21),
               depth_abs_difference_mm={'hawor':stats(np.abs(depth[0][common_depth])),'nn_v5':stats(np.abs(depth[1][common_depth]))},
               input_stereo_3d_consistency_mm={'hawor':stats(stereo_distance[0][stereo_valid]),'nn_v5':stats(stereo_distance[1][stereo_valid])},
               input_right_2d_consistency_px={'hawor':stats(reprojection[0,1][stereo_valid]),'nn_v5':stats(reprojection[1,1][stereo_valid])})
        changes=np.flatnonzero((ours['grasp_state'][1:]!=ours['grasp_state'][:-1])&ours['grasp_valid'][1:]&ours['grasp_valid'][:-1])+1
        close=next((int(i) for i in changes if ours['grasp_state'][i]==1),n//2)
        m['review_frame']=close
        display.update(K_right=Kr,stereo_baseline_m=baseline,comparison=m)
        write(dest/'episode.json',display)
        write(dest/'comparison.json',m)
        write(dest/'inputs.json',{key:dict(path=str(path),sha256=sha(path)) for key,path in paths.items()})
        np.savez_compressed(dest/'comparison_arrays.npz',frame_index=hp['frame_index'],image_timestamp_ns=hp['image_timestamp_ns'],
                time_s=hp['time_s'],joint_difference_mm=joint,root_relative_difference_mm=relative,
                center_hawor_marker_m=am_marker,center_nn_v5_marker_m=bm_marker,
                center_ours_marker_m=ours['position_marker_m'],center_difference_ours_mm=center_ours,
                action_valid=action_valid,skeleton_valid=skeleton_valid,depth_difference_mm=depth,
                opening_hawor_mm=opening_a,opening_nn_v5_mm=opening_b,stereo_supported=stereo_valid)
        values=dict(joint=joint[skeleton_valid],root_relative=relative[skeleton_valid,1:],wrist=joint[skeleton_valid,0],
                    tips=joint[skeleton_valid][:,[4,8]],center_ours=center_ours[action_valid],opening=np.abs(opening_a-opening_b)[skeleton_valid],
                    depth_hawor=np.abs(depth[0][common_depth]),depth_nn_v5=np.abs(depth[1][common_depth]))
        for key,value in values.items():pooled[key].append(value.ravel())
        summary.append(m)
        print(name,json.dumps(plain(m),ensure_ascii=False),flush=True)
    result=dict(episodes=summary,frames=sum(x['frames'] for x in summary),
                aggregate={key:stats(np.concatenate(values)) for key,values in pooled.items()},
                ours_definition='nn_v5 stereo skeleton + normal trajectory filtering + target-guided XYZ span interpolation. The ours stage only modifies the grasp-center trajectory, not 21 hand joints.',
                limitations=['No independent ground truth for these 1112_50 captures. Distances between methods are disagreements, not accuracy.',
                             'nn_v5 is fitted to the same Sapiens2 stereo observations used for input-consistency diagnostics. Those metrics favor it by design and do not establish a fair accuracy ranking.',
                             'A joint is internal, while RGB-D depth measures visible surfaces, sometimes an occluding object or background. Projected joint-depth differences are only coarse diagnostics.',
                             'Target-guided interpolation deliberately changes trajectories. Smoother motion and approaching a target do not prove the hand position is correct.'],
                existing_independent_benchmark=str(ROOT/'benchmarks/skill_marker_hot3d/RESULTS_20261116.md'))
    write(OUT/'summary.json',result)
    print('AGGREGATE',json.dumps(result['aggregate']),flush=True)


if __name__=='__main__':main()
