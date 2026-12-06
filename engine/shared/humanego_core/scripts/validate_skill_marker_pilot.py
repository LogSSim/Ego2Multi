#!/usr/bin/env python3
"""Audit completed pilot outputs, provenance, geometry and visual contracts."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import sys

import numpy as np

from optimize_skill_marker_pilot import CHILDREN, PARENTS, read, sha, write, distribution


def sequence(output, source, episode, role, calibration):
    from preprocess.EmbodimentCleanRGB import CleanRGBConfig, render_virtual_gripper
    from reprocess_lemon_gripper_close085 import threshold_states
    p=output/'data'/role/episode
    normal,ours,skel=[read(p/name) for name in ['normal.npz','ours.npz','skeleton.npz']]
    g=read(source/'geometry'/episode/role/'geometry.npz')
    old=read(source/'data'/role/'normal'/episode/'actions_marker_smoothed.npz')
    n=len(normal['frame_index'])
    records=[json.loads(line) for line in (source/'converted'/episode/'frames.jsonl').read_text().splitlines()]
    np.testing.assert_array_equal(normal['frame_index'],[r['index'] for r in records])
    np.testing.assert_array_equal(normal['head_image_timestamp_ns'],[r[role]['image_timestamp_ns'] for r in records])
    for x in [ours,skel,g,old]:
        np.testing.assert_array_equal(normal['frame_index'],x['frame_index'])
    np.testing.assert_array_equal(normal['head_image_timestamp_ns'],old['head_image_timestamp_ns'])
    np.testing.assert_array_equal(normal['head_image_timestamp_ns'],skel['zed_image_timestamp_ns'])
    assert (np.diff(normal['head_image_timestamp_ns'])>0).all()
    j=skel['keypoints_camera_m_standard21']
    bone_error=np.linalg.norm(j[:,CHILDREN]-j[:,PARENTS],axis=-1)-np.array(calibration['bone_lengths_m'])
    anatomical=calibration.get('version')=='personal_mano_profile_v1'
    if anatomical:
        internal=skel['fixed_internal_segment_indices']
        assert np.abs(bone_error[:,internal]).max()<2e-6
        np.testing.assert_array_equal(skel['mano_betas'],calibration['mano_betas'])
        np.testing.assert_allclose(skel['metric_scale'],calibration['metric_scale'],atol=1e-7,rtol=0)
        np.testing.assert_allclose(skel['reference_neutral_segment_lengths_m'],calibration['bone_lengths_m'],atol=0,rtol=0)
    else:
        internal=np.arange(15)
        assert np.abs(bone_error).max()<1e-7
        np.testing.assert_allclose(skel['fixed_bone_lengths_m'],calibration['bone_lengths_m'],atol=0,rtol=0)
    good=normal['pose_valid']
    np.testing.assert_allclose(normal['position_marker_m'][good],normal['keypoints_marker_m_standard21'][good][:,[4,8]].mean(1),atol=1e-7,rtol=0)
    inv=np.linalg.inv(g['T_head_marker'][good])
    expected=np.einsum('nij,nkj->nki',inv[:,:3,:3],j[good])+inv[:,None,:3,3]
    np.testing.assert_allclose(expected,normal['keypoints_marker_m_standard21'][good],atol=1e-7,rtol=0)
    assert not normal['action_valid'][~g['head_marker_valid']].any()
    length=np.linalg.norm(np.array(calibration['palm_base_offsets_m'])[2])
    gap=np.linalg.norm(j[:,4]-j[:,8],axis=-1)
    relabel=threshold_states(gap/length,gap,np.full(n,length),np.isfinite(j).all((1,2)),close=.9,reopen=1.)
    np.testing.assert_array_equal(relabel['grasp_state'],normal['grasp_state'])
    np.testing.assert_array_equal(normal['grasp_state'],ours['grasp_state'])
    np.testing.assert_array_equal(normal['rotation_matrix'],ours['rotation_matrix'])
    assert not ours['action_valid'][ours['xyz_unresolved_mask']].any()
    review=json.loads((output/'viewer'/role/episode/'episode.json').read_text())
    assert len(review['frames_data'])==n
    base=output/'viewer'/role/episode
    for frame in review['frames_data']:
        assert (base/frame['cloud']).stat().st_size==frame['point_count']*15
        assert (base/frame['mask']).stat().st_size==frame['point_count']
        for eye in ['left','right']:
            for v in ['raw','clean','normal','ours']:
                assert (base/'frames'/f'{frame["row"]:06d}.{v}_{eye}.jpg').stat().st_size>0
    with np.load(source/'data'/role/'normal'/episode/'rgbd.npz') as z:
        old_depth=z['depth'];old_mask=z['arm_removal_mask'];old_encoding=z['camera_pose_encoding18']
    cleaned=read(p/'cleaned_rgb.npz')['rgb']
    for variant,action in [('normal',normal),('ours',ours)]:
        data=read(p/f'{variant}_rgbd.npz')
        np.testing.assert_array_equal(data['depth'],old_depth)
        np.testing.assert_array_equal(data['arm_removal_mask'],old_mask)
        np.testing.assert_array_equal(data['camera_pose_encoding18'],old_encoding)
        np.testing.assert_array_equal(data['action'],action['action'])
        assert not data['depth'][old_mask>0].any()
        valid=action['pose_valid']
        R=action['T_marker_grasp'][valid,:3,:3]
        np.testing.assert_allclose(R@R.transpose(0,2,1),np.broadcast_to(np.eye(3),R.shape),atol=1e-6,rtol=0)
        np.testing.assert_allclose(np.linalg.det(R),1,atol=1e-6,rtol=0)
        np.testing.assert_allclose(action['action'][valid,3:9],R[:,:,:2].reshape(-1,6),atol=0,rtol=0)
        # Geometry must also agree with the saved raster, including invalid poses.
        samples=set([0,n//2,n-1])|set((np.flatnonzero(np.diff(action['grasp_state']))+1).tolist())
        for i in samples:
            for eye in [0,1]:
                state=action['action'][i].copy()
                if not action['action_valid'][i]:state[:]=np.nan
                expected,_=render_virtual_gripper(cleaned[i,eye],state,data['camera_matrix'][eye],data['T_marker_camera'][i,eye],np.eye(4),CleanRGBConfig())
                np.testing.assert_array_equal(data['rgb'][i,eye],expected)
        if (~action['action_valid']).any():
            np.testing.assert_array_equal(data['rgb'][~action['action_valid']],cleaned[~action['action_valid']])
    obs=read(source/'hand'/role/episode/'nn_v5/episodes'/episode/'stereo_observations.npz')
    oldfit=read(source/'hand'/role/episode/'nn_v5/episodes'/episode/'nn_v5_stereo_fit.npz')
    comparison=json.loads((output/'manifest.json').read_text()).get('comparison_root')
    if comparison:
        oldfit=read(Path(comparison)/'data'/role/episode/'skeleton.npz')
    from optimize_skill_marker_pilot import projection
    def reprojection(j):
        a=np.linalg.norm(projection(j,obs['camera_matrix_left'])-obs['keypoints_left_2d_px'],axis=-1)
        b=np.linalg.norm(projection(j,obs['camera_matrix_right'],float(obs['stereo_baseline_m']))-obs['keypoints_right_2d_px'],axis=-1)
        return np.r_[a[obs['stereo_valid']],b[obs['stereo_valid']]]
    return dict(episode=episode,role=role,frames=n,normal_valid=int(normal['action_valid'].sum()),
        ours_valid=int(ours['action_valid'].sum()),review_frames=int(normal['review_required'].sum()),
        max_bone_error_m=float(np.abs(bone_error[:,internal]).max()),old_errors=reprojection(oldfit['keypoints_camera_m_standard21']),
        new_errors=reprojection(j),low_confidence_is_not_removed_from_normal=True)


def main(args):
    out=args.output;manifest=json.loads((out/'manifest.json').read_text());source=Path(manifest['source'])
    assert sha(out/'optimizer_source.py')==manifest['script_sha256']
    for group in manifest['sources'].values():
        for entry in group.values():
            assert sha(entry['path'])==entry['sha256'],entry['path']
    cal=json.loads((out/'calibration/hand_calibration.json').read_text())
    assert set(cal['calibration_episodes']).isdisjoint(cal['heldout_episodes'])
    tasks=[(out,source,e,r,cal) for r in manifest['roles'] for e in manifest['episodes']]
    with ThreadPoolExecutor(max_workers=2) as pool:
        reports=list(pool.map(lambda x:sequence(*x),tasks))
    aggregate={}
    for role in manifest['roles']:
        subset=[r for r in reports if r['role']==role]
        aggregate[role]=dict(frames=sum(x['frames'] for x in subset),
            normal_valid=sum(x['normal_valid'] for x in subset),ours_valid=sum(x['ours_valid'] for x in subset),
            review_frames=sum(x['review_frames'] for x in subset),
            old_reprojection_px=distribution(np.concatenate([x['old_errors'] for x in subset])),
            new_reprojection_px=distribution(np.concatenate([x['new_errors'] for x in subset])))
    for r in reports:r.pop('old_errors');r.pop('new_errors')
    provenance=dict(validator_sha256=sha(__file__),source_inputs_unchanged=True,
        viewer_sha256=sha(out/'index.html'),calibration_sha256=sha(out/'calibration/hand_calibration.json'))
    write(out/'validation.json',dict(status='passed',sequences=reports,aggregate=aggregate,
        provenance=provenance,all_frames_checked=True,visual_raster_checked_at_endpoints_and_grasp_transitions=True,
        original_converted_rgb_frame_ids_and_camera_timestamps_checked=True,
        metric_is_ground_truth=False,low_confidence_frames_require_review=True))
    print(json.dumps(dict(status='passed',aggregate=aggregate),ensure_ascii=False))


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--output',type=Path,required=True)
    main(parser.parse_args())
