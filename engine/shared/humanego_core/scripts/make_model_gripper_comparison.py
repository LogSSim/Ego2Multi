#!/usr/bin/env python3
"""Export four matched offline gripper variants with shared Sapiens2/depth XYZ.

WiLoR and EgoForce supply their own raw rotation and continuous aperture.
Only the smoothed variants receive the same time-domain Gaussian filter.
No hardware SDK is used and original inputs are never overwritten.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from preprocess.AriaHandsTypes import MidpointFrameBuilder
from make_continuous_gripper_trajectories import (
    load, plain, rotation_encodings, smooth_pose, smooth_scalar, statistics,
    step_values, write_json,
)

VARIANTS = ('wilor_raw', 'wilor_smoothed', 'egoforce_raw', 'egoforce_smoothed')


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_episode(ep, max_gap_s=.2):
    shared = load(ep / 'sapiens2_depth_fused_actions.npz')
    records = [json.loads(line) for line in (ep / 'frames.jsonl').read_text().splitlines() if line.strip()]
    ids = np.asarray([r['index'] for r in records], dtype=np.int64)
    zed_ns = np.asarray([r['zed']['image_timestamp_ns'] for r in records], dtype=np.int64)
    host_ns = np.asarray([r['zed']['host_unix_ns'] for r in records], dtype=np.int64)
    np.testing.assert_array_equal(shared['frame_index'], ids)
    np.testing.assert_array_equal(shared['zed_image_timestamp_ns'], zed_ns)
    if not (np.diff(zed_ns) > 0).all():
        raise ValueError(f'Non-increasing ZED image time: {ep}')
    # EgoForce consumed sorted frame paths. Saved inference can be exported
    # without copying RGB arrays, provided its manifest retains that order.
    filenames = [Path(r['file']).name for r in records]
    if filenames != sorted(set(filenames)):
        raise ValueError(f'Manifest frame-file order mismatch: {ep}')
    if (ep / 'frames').is_dir() and filenames != [p.name for p in sorted((ep / 'frames').glob('*.npz'))]:
        raise ValueError(f'Frame-file order mismatch: {ep}')
    models = {}
    for name, filename, field in (
        ('wilor', 'hand_pose_wilor_official.npz', 'keypoints_camera_m'),
        ('egoforce', 'hand_pose_egoforce.npz', 'keypoints_camera_raw_m'),
    ):
        source = load(ep / filename)
        np.testing.assert_array_equal(source['frame_index'], ids)
        if str(source['camera_name']) != 'zed_left':
            raise ValueError(f'Wrong camera: {ep / filename}')
        if name == 'egoforce':
            np.testing.assert_array_equal(source['timestamp_unix_ns'], host_ns)
        else:
            np.testing.assert_array_equal(source['zed_image_timestamp_ns'], zed_ns)
        joints = source[field][:, 1].astype(float)
        present = source['output_present'][:, 1].astype(bool)
        models[name] = derive_hand(joints, present, (zed_ns-zed_ns[0])*1e-9, max_gap_s)
        models[name].update(source_file=filename, source_field=field,
                            source_sha256=sha(ep / filename))
    return shared, models, host_ns


def derive_hand(joints, present, time_s, max_gap_s=.2):
    n = len(joints)
    needed = joints[:, [0, 1, 5, 6, 8, 11]]
    finite = present & np.isfinite(needed).all(axis=(1, 2))
    front = finite & (needed[..., 2] > 0).all(axis=1)
    rotation = np.full((n, 3, 3), np.nan)
    unchecked = rotation.copy()
    fallback = np.zeros(n, bool)
    sign_flip = np.zeros(n, bool)
    builder = MidpointFrameBuilder(use_sign_consistency=True)
    previous = None
    for i in range(n):
        if not finite[i]:
            previous = None
            continue
        if i and time_s[i]-time_s[i-1] > max_gap_s:
            previous = None
        p = joints[i]
        kwargs = dict(thumb_w=p[0], index_w=p[1], thumb_base_w=p[6],
                      index_base_w=p[8], wrist_w=p[5], midpoint_w=(p[0]+p[1])/2)
        geometric = builder.build(**kwargs, prev_R=None)
        oriented = builder.build(**kwargs, prev_R=previous)
        fallback[i] = geometric is None
        if oriented is not None:
            unchecked[i] = oriented
            sign_flip[i] = geometric is not None and geometric[:, 0] @ oriented[:, 0] < 0
        # Do not silently export a behind-camera skeleton or a carried-over
        # orientation as a measured valid pose. Keep diagnostic R separately.
        if front[i] and geometric is not None and oriented is not None:
            rotation[i] = oriented
            previous = oriented
        else:
            previous = None
    rotation_valid = np.isfinite(rotation).all(axis=(1, 2))
    palm = np.linalg.norm(joints[:, 11]-joints[:, 5], axis=1)
    gap = np.linalg.norm(joints[:, 0]-joints[:, 1], axis=1)
    aperture_valid = finite & (palm > .01) & np.isfinite(gap)
    ratio = np.full(n, np.nan)
    ratio[aperture_valid] = gap[aperture_valid]/palm[aperture_valid]
    diagnostic_T = np.repeat(np.eye(4)[None], n, axis=0)
    diagnostic_T[:, :3, :3] = unchecked
    _, diagnostic_angle = step_values(diagnostic_T, np.isfinite(unchecked).all(axis=(1, 2)))
    return dict(joints=joints, present=present, finite=finite, front=front,
                rotation=rotation, rotation_unchecked=unchecked, rotation_valid=rotation_valid,
                aperture_valid=aperture_valid, pinch_ratio=ratio, pinch_distance_m=gap,
                palm_length_m=palm, fallback=fallback, sign_flip=sign_flip,
                diagnostic_rotation_step_deg=diagnostic_angle)


def filtered_rotation(time_s, rotation, valid, sigma, gap):
    t = np.repeat(np.eye(4)[None], len(time_s), axis=0)
    t[:, :3, :3] = rotation
    return smooth_pose(time_s, t, valid, sigma, gap)[:, :3, :3]


def save_variant(ep, out, model, stage, shared, hand, host_ns, position, position_valid,
                 opening, rotation, common_valid, refs, source_hashes, args):
    time_s = shared['time_s']; n = len(time_s)
    valid = position_valid & hand['rotation_valid']
    aperture_valid = hand['aperture_valid']
    action_valid = valid & aperture_valid
    pose = np.repeat(np.eye(4)[None], n, axis=0)
    pose[:, :3, :3] = rotation
    pose[:, :3, 3] = position
    quat, rpy, unwrapped = rotation_encodings(pose, valid, time_s, args.max_gap_s)
    closure = 1-opening
    action7 = np.full((n, 7), np.nan); action10 = np.full((n, 10), np.nan)
    action7[action_valid] = np.c_[position[action_valid], unwrapped[action_valid], closure[action_valid]]
    action10[action_valid] = np.c_[position[action_valid], rotation[action_valid, :, :2].reshape(-1, 6), closure[action_valid]]
    dt = np.r_[np.nan, np.diff(time_s)]
    step_valid = valid & np.r_[False, valid[:-1]] & (dt > 0) & (dt <= args.max_gap_s)
    pstep = np.r_[np.nan, np.linalg.norm(np.diff(position, axis=0), axis=1)]
    _, rstep = step_values(pose, valid)
    pvalid = position_valid & np.r_[False, position_valid[:-1]] & (dt > 0) & (dt <= args.max_gap_s)
    pspeed = np.full(n, np.nan); rspeed = np.full(n, np.nan)
    pspeed[pvalid] = pstep[pvalid]/dt[pvalid]
    rspeed[step_valid] = rstep[step_valid]/dt[step_valid]
    reasons = np.full(n, '', dtype='<U100')
    for i in range(n):
        labels = []
        if not position_valid[i]: labels.append('invalid_shared_position')
        if not hand['finite'][i]: labels.append('missing_or_nonfinite_hand')
        elif not hand['front'][i]: labels.append('source_hand_behind_camera')
        if hand['fallback'][i]: labels.append('degenerate_hand_frame')
        if not aperture_valid[i]: labels.append('invalid_aperture_geometry')
        reasons[i] = ';'.join(labels)
    metadata = dict(
        episode=ep.name, model=model, variant=f'{model}_{stage}', stage=stage, frames=n,
        camera_name='zed_left', hand='right', coordinate_frame='ZED left optical: x right, y down, z forward',
        translation_unit='m', angle_unit='rad', robot_base_calibrated=False, actual_robot_commands_sent=False,
        position_source='Shared existing sapiens2_depth_fused_actions.npz translation; Sapiens2/depth-assisted WiLoR virtual midpoint, not independent fingertip depth',
        position_shared_across_models=True,
        model_source_file=hand['source_file'], model_source_field=hand['source_field'],
        egoforce_builtin_kalman_used=False,
        source_sha256=source_hashes,
        orientation_definition='Same HumanEgo MidpointFrameBuilder: X index_MCP-thumb_MCP; Y orthogonalized MCP midpoint-wrist; Z=X cross Y; temporal sign consistency, reset across invalid/gap',
        orientation_validity='finite, present, nondegenerate source skeleton with needed joints in front of camera; no fallback pose carry or automatic interpolation',
        aperture_definition='own-model raw 3D thumb/index-tip distance / wrist-middle_MCP distance',
        opening_reference_low=float(refs[0]), opening_reference_high=float(refs[1]),
        opening_reference_policy='Shared 5th/95th percentiles pooled over both models and all three episodes with valid pose/aperture geometry; fixed across all four variants',
        opening_mapping='clip((ratio-low)/(high-low),0,1)',
        opening_convention='0=closed,1=open; closure=1-opening; action last dimension is continuous closure, not binary',
        aperture_physical_units=False,
        temporal_filter='none' if stage == 'raw' else 'normalized time-domain Gaussian for XYZ/aperture; Gaussian weighted chordal SO(3) rotation mean',
        sigma_s=0.0 if stage == 'raw' else args.sigma_s,
        support_s=0.0 if stage == 'raw' else 3*args.sigma_s,
        max_gap_s=args.max_gap_s, offline_future_frames_used=stage != 'raw',
        endpoint_policy='truncate and renormalize; do not cross invalid samples or >max_gap_s gaps; no resampling',
        validity='position_valid/rotation_valid/aperture_valid independent; valid=position_valid&rotation_valid; action_valid=valid&aperture_valid; comparison_valid common to all four variants',
        raw_definition='No added temporal filter on exported R/aperture. Shared input depth-fusion position retains its existing upstream processing.',
        timestamp_definition='zed_image_timestamp_ns/time_s from ZED SDK images; zed_host_timestamp_unix_ns separately preserves manifest host time; timestamp_unix_ns matches shared input',
        action_7d_order=['x_m','y_m','z_m','roll_unwrapped_rad','pitch_unwrapped_rad','yaw_unwrapped_rad','closure_fraction'],
        action_10d_order=['x_m','y_m','z_m','R00','R01','R10','R11','R20','R21','closure_fraction'],
        accuracy_note='Offline smoothing changes actual motion/timing and does not establish accuracy; virtual frame still depends on moving thumb MCP. Robot base/TCP and jaw calibration required for hardware targets',
    )
    data = {k: shared[k].copy() for k in ('frame_index','timestamp_unix_ns','zed_image_timestamp_ns','time_s','camera_matrix')}
    data.update(zed_host_timestamp_unix_ns=host_ns, T_camera_gripper=pose, position_camera_m=position,
        position_valid=position_valid, rotation_valid=hand['rotation_valid'], aperture_valid=aperture_valid,
        valid=valid, action_valid=action_valid, comparison_valid=common_valid,
        invalid_reason=reasons, source_hand_front_of_camera=hand['front'], source_hand_present=hand['present'],
        source_rotation_unchecked=hand['rotation_unchecked'], source_rotation_step_unchecked_deg=hand['diagnostic_rotation_step_deg'],
        frame_sign_corrected=hand['sign_flip'], frame_geometry_degenerate=hand['fallback'],
        source_keypoints_camera_m=hand['joints'], hand_pinch_ratio=hand['pinch_ratio'],
        hand_pinch_distance_m=hand['pinch_distance_m'], hand_palm_length_m=hand['palm_length_m'],
        gripper_open_fraction=opening, gripper_closure_fraction=closure,
        quaternion_xyzw=quat, rpy_xyz_rad=rpy, rpy_xyz_unwrapped_rad=unwrapped,
        action_camera_xyz_rpy_closure=action7, action_camera_10d_closure=action10,
        delta_time_s=dt, step_valid=step_valid, position_step_valid=pvalid,
        translation_step_m=pstep, rotation_step_deg=rstep,
        translation_speed_m_s=pspeed, angular_speed_deg_s=rspeed,
        camera_name=np.asarray('zed_left'), hand=np.asarray('right'),
        robot_base_calibrated=np.asarray(False), metadata_json=np.asarray(json.dumps(metadata)))
    stem=out/f'{model}_{stage}'
    np.savez_compressed(stem.with_suffix('.npz'), **data)
    columns=['frame_index','zed_image_timestamp_ns','time_s','position_valid','rotation_valid','aperture_valid',
             'valid','action_valid','comparison_valid','x_m','y_m','z_m','qx','qy','qz','qw',
             'roll_unwrapped_rad','pitch_unwrapped_rad','yaw_unwrapped_rad',
             'gripper_open_fraction','gripper_closure_fraction','invalid_reason']
    records=[]
    with stem.with_suffix('.csv').open('w',newline='') as stream:
        writer=csv.writer(stream);writer.writerow(columns)
        for i in range(n):
            row=plain([data['frame_index'][i],data['zed_image_timestamp_ns'][i],time_s[i],position_valid[i],
                       hand['rotation_valid'][i],aperture_valid[i],valid[i],action_valid[i],common_valid[i],
                       *position[i],*quat[i],*unwrapped[i],opening[i],closure[i],reasons[i]])
            writer.writerow(row)
            record=dict(zip(columns,row))
            # Avoid silent JS Number precision loss for nanosecond timestamps.
            record['zed_image_timestamp_ns']=str(int(data['zed_image_timestamp_ns'][i]))
            records.append(record)
    write_json(stem.with_suffix('.json'),dict(metadata=metadata,frames=records))
    invalid_ids=data['frame_index'][~action_valid]
    return dict(variant=f'{model}_{stage}',frames=n,valid_actions=int(action_valid.sum()),
                invalid_frame_indices=invalid_ids,common_comparison_frames=int(common_valid.sum()),
                opening_range=[float(np.nanmin(opening)),float(np.nanmax(opening))],
                opening_max_step=float(np.nanmax(np.abs(np.diff(opening)))),
                rotation_step_deg=statistics(rstep),translation_speed_m_s=statistics(pspeed),
                angular_speed_deg_s=statistics(rspeed),source_sha256=source_hashes,
                file_sha256=sha(stem.with_suffix('.npz')))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-root',type=Path,default=ROOT/'new_data')
    parser.add_argument('--output-root',type=Path,default=ROOT/'new_data/model_gripper_comparison')
    parser.add_argument('--sigma-s',type=float,default=.10)
    parser.add_argument('--max-gap-s',type=float,default=.20)
    args=parser.parse_args()
    if not np.isfinite(args.sigma_s) or args.sigma_s<=0:parser.error('sigma-s must be positive')
    if not np.isfinite(args.max_gap_s) or args.max_gap_s<=0:parser.error('max-gap-s must be positive')
    eps=sorted(p.parent for p in args.data_root.glob('episode_*/sapiens2_depth_fused_actions.npz'))
    if not eps:parser.error('No input episodes')
    inputs=[read_episode(ep, args.max_gap_s) for ep in eps]
    ratios=np.concatenate([hand['pinch_ratio'][hand['rotation_valid']&hand['aperture_valid']]
                           for _,models,_ in inputs for hand in models.values()])
    refs=np.percentile(ratios,[5,95])
    if refs[1]-refs[0]<1e-6:parser.error('Insufficient opening range')
    args.output_root.mkdir(parents=True,exist_ok=True)
    summaries=[]
    for ep,(shared,models,host_ns) in zip(eps,inputs):
        time=shared['time_s']; n=len(time)
        position=shared['T_camera_gripper'][:,:3,3].copy()
        position_valid=shared['valid']&np.isfinite(position).all(axis=1)
        p_smooth=np.stack([smooth_scalar(time,position[:,j],position_valid,args.sigma_s,args.max_gap_s) for j in range(3)],axis=1)
        common_valid=position_valid.copy()
        for hand in models.values():common_valid &= hand['rotation_valid'] & hand['aperture_valid']
        out=args.output_root/ep.name;out.mkdir(parents=True,exist_ok=True)
        hashes={name:sha(ep/name) for name in ('sapiens2_depth_fused_actions.npz','hand_pose_wilor_official.npz','hand_pose_egoforce.npz','frames.jsonl')}
        episode_summaries=[]
        for model,hand in models.items():
            open_raw=np.full(n,np.nan)
            good=hand['aperture_valid']
            open_raw[good]=np.clip((hand['pinch_ratio'][good]-refs[0])/(refs[1]-refs[0]),0,1)
            open_smooth=smooth_scalar(time,open_raw,good,args.sigma_s,args.max_gap_s)
            r_smooth=filtered_rotation(time,hand['rotation'],hand['rotation_valid'],args.sigma_s,args.max_gap_s)
            for stage,p,r,o in [('raw',position,hand['rotation'],open_raw),('smoothed',p_smooth,r_smooth,open_smooth)]:
                episode_summaries.append(save_variant(ep,out,model,stage,shared,hand,host_ns,p,position_valid,o,r,
                                                       common_valid,refs,hashes,args))
        report=dict(episode=ep.name,frames=n,common_valid_frames=int(common_valid.sum()),
                    common_excluded_frame_indices=shared['frame_index'][~common_valid],variants=episode_summaries)
        write_json(out/'summary.json',report);summaries.append(report)
        print(f'{ep.name}: {n} frames x 4 variants; common valid {int(common_valid.sum())}',flush=True)
    write_json(args.output_root/'summary.json',dict(variants=VARIANTS,episodes=summaries,
        unique_source_frames=sum(r['frames'] for r in summaries),total_variant_rows=4*sum(r['frames'] for r in summaries),
        common_valid_source_frames=sum(r['common_valid_frames'] for r in summaries),
        opening_reference_ratio=refs,sigma_s=args.sigma_s,support_s=3*args.sigma_s,
        position_policy='Shared Sapiens2/depth fusion; identical across models within each smoothing stage'))


if __name__=='__main__':main()
