#!/usr/bin/env python3
"""Verify all serialized nn_v5 camera trajectories independently of inference.

Checks frame identity, geometry, smoothing, representations and binary signals.
Motion/reprojection thresholds generate review flags, never accuracy claims.
"""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from extract_oct22_n_v5 import geometry_rotations
from make_continuous_gripper_trajectories import smooth_pose
from prepare_oct19_robot_trajectories import checked_transform, encodings, pose_steps
from process_grasp_nn_v5 import MPS_MAP, ROOT, digest, load, write


def stats(values):
    good = np.asarray(values)[np.isfinite(values)]
    return dict(median=float(np.median(good)), p95=float(np.percentile(good, 95)),
                maximum=float(np.max(good))) if len(good) else None


def compare_number(actual, expected):
    if not np.isfinite(expected):
        assert actual in ('', 'nan', None), (actual, expected)
    else:
        np.testing.assert_allclose(float(actual), expected, atol=1e-12, rtol=1e-12)


def serialized_points(stem, data):
    n = len(data['frame_index'])
    with stem.with_suffix('.csv').open(newline='') as f:
        rows = list(csv.DictReader(f))
    doc = json.loads(stem.with_suffix('.json').read_text())
    assert len(rows) == len(doc['frames']) == n
    assert doc['metadata'] == json.loads(str(data['metadata_json']))
    for i, (row, record) in enumerate(zip(rows, doc['frames'])):
        for r in (row, record):
            assert int(r['frame_index']) == int(data['frame_index'][i])
            assert int(r['zed_image_timestamp_ns']) == int(data['zed_image_timestamp_ns'][i])
            compare_number(r['time_s'], data['time_s'][i])
            for key, val in zip(('center_x_m', 'center_y_m', 'center_z_m'), data['grasp_center_position_m'][i]):
                compare_number(r[key], val)
            for key, val in zip(('qx', 'qy', 'qz', 'qw'), data['quaternion_xyzw'][i]):
                compare_number(r[key], val)
            for key, val in zip(('roll_rad', 'pitch_rad', 'yaw_rad'), data['rpy_xyz_unwrapped_rad'][i]):
                compare_number(r[key], val)
            for key in ('translation_step_mm', 'rotation_step_deg'):
                compare_number(r[key], data[key][i])
        np.testing.assert_allclose(record['T_reference_grasp_center'], data['T_reference_grasp_center'][i],
                                   atol=0, rtol=0)


def check_episode(batch, name):
    ep = batch/'grasp'/name
    out = batch/'nn_v5/episodes'/name
    records = [json.loads(s) for s in (ep/'frames.jsonl').read_text().splitlines() if s.strip()]
    meta = json.loads((ep/'metadata.json').read_text())
    n = len(records)
    source_audit = json.loads((batch/'source_audits'/(name+'.json')).read_text())
    assert source_audit['status']=='passed' and source_audit['frames']==n
    for source_file in source_audit['files']:
        source_path=batch/'grasp'/source_file['path']
        actual=source_path.stat()
        assert actual.st_size==source_file['bytes']
        assert actual.st_mtime_ns==source_file['local_mtime_ns'], 'Audited source changed: '+str(source_path)
    ids = np.asarray([r['index'] for r in records])
    times = np.asarray([r['zed']['image_timestamp_ns'] for r in records], np.int64)
    host = np.asarray([r['zed']['host_unix_ns'] for r in records], np.int64)
    t = (times-times[0])*1e-9
    assert n == meta['saved_pairs'] and np.array_equal(ids, np.arange(n))
    fit = load(out/'nn_v5_stereo_fit.npz')
    fused = load(batch/'work_v6/episodes'/name/'sapiens2_depth_fused_actions.npz')
    xyz = fit['keypoints_camera_m_standard21'].astype(float)
    np.testing.assert_allclose(fit['grasp_center_camera_m'], xyz[:, [4,8]].mean(1), atol=6e-8, rtol=0)
    mps = np.empty_like(xyz)
    mps[:, :20] = xyz[:, MPS_MAP]
    mps[:, 20] = xyz[:, [0,5,9]].mean(1)
    rotations, rvalid, fallback, flips = geometry_rotations(mps, t, fit['valid'])
    valid = fit['valid'] & rvalid
    assert valid.all(), 'No frame may disappear or be fabricated'
    expected = np.broadcast_to(np.eye(4), (n,4,4)).copy()
    expected[:, :3,:3] = rotations
    expected[:, :3,3] = fit['grasp_center_camera_m']
    states = fused['grasp_state']
    assert np.isin(states, [0,1]).all() and fused['grasp_valid'].all()
    np.testing.assert_array_equal(fit['grasp_state'], states)
    switches = np.flatnonzero(np.diff(states)!=0)+1
    variants = {}
    for stage in ('raw','smoothed'):
        stem = out/('grasp_center_camera_nn_v5_'+stage)
        data = load(stem.with_suffix('.npz'))
        for key, expected_id in [('frame_index',ids), ('zed_image_timestamp_ns',times),
                                 ('timestamp_unix_ns',host), ('time_s',t), ('grasp_state',states)]:
            np.testing.assert_array_equal(data[key], expected_id)
        np.testing.assert_array_equal(data['camera_matrix'], meta['cameras']['zed']['left']['K'])
        np.testing.assert_array_equal(data['pose_source_index'], np.arange(n))
        np.testing.assert_array_equal(data['pose_valid'], valid)
        assert not data['gripper_pose_replaced'].any()
        np.testing.assert_array_equal(data['orientation_previous_frame_fallback'], fallback)
        np.testing.assert_array_equal(data['orientation_sign_consistency_flip'], flips)
        poses = expected if stage == 'raw' else smooth_pose(t, expected, valid, .1, .2)
        np.testing.assert_allclose(data['T_reference_grasp_center'], poses, atol=1e-13, rtol=0)
        checked_transform(data['T_reference_grasp_center'])
        quat,rpy,unwrap = encodings(poses, valid, t)
        for key,value in [('quaternion_xyzw',quat),('rpy_xyz_rad',rpy),('rpy_xyz_unwrapped_rad',unwrap)]:
            np.testing.assert_allclose(data[key], value, atol=1e-13, rtol=0)
        np.testing.assert_allclose(Rotation.from_quat(data['quaternion_xyzw']).as_matrix(), rotations if stage=='raw' else poses[:,:3,:3], atol=1e-12, rtol=0)
        np.testing.assert_allclose(Rotation.from_euler('xyz',data['rpy_xyz_unwrapped_rad']).as_matrix(), poses[:,:3,:3], atol=1e-12, rtol=0)
        pair,step,angle = pose_steps(poses, valid, t)
        np.testing.assert_array_equal(data['step_valid'], pair)
        # NumPy/SciPy builds differ at last-bit arithmetic; tolerances here are
        # far below micrometres and microradians and cannot hide a pose change.
        np.testing.assert_allclose(data['translation_step_mm'], step, atol=1e-10, rtol=0)
        np.testing.assert_allclose(data['rotation_step_deg'], angle, atol=1e-10, rtol=0)
        info = json.loads(str(data['metadata_json']))
        assert info['coordinate_frame']=='zed_left_rectified_optical'
        assert not info['camera_extrinsics_applied'] and not info['flange_targets_exported']
        assert not info['gripper_changes_pose'] and not info['switch_pose_replacement']
        assert info['source_fit_sha256'] == digest(out/'nn_v5_stereo_fit.npz')
        serialized_points(stem,data)
        variants[stage] = dict(translation_step_mm=stats(step), rotation_step_deg=stats(angle),
            frames_above_30mm=ids[np.isfinite(step)&(step>30)].tolist(),
            frames_above_50mm=ids[np.isfinite(step)&(step>50)].tolist(),
            frames_above_30deg=ids[np.isfinite(angle)&(angle>30)].tolist(),
            gripper_switch_steps=[dict(frame_index=int(ids[i]), translation_mm=float(step[i]),
                                      rotation_deg=float(angle[i])) for i in switches],
            total_path_length_m=float(np.nansum(step)*.001))
    with (out/'gripper_signals.csv').open(newline='') as f:
        signals = list(csv.DictReader(f))
    events = json.loads((out/'gripper_events.json').read_text())
    assert len(signals) == len(events['signals']) == n
    for i, signal in enumerate(signals):
        assert int(signal['frame_index']) == ids[i]
        assert int(signal['zed_image_timestamp_ns']) == times[i]
        assert int(signal['grasp_state']) == states[i]
        assert int(signal['gripper_sdk_position']) == 850*(1-int(states[i]))
    assert [e['source_index'] for e in events['events']] == switches.tolist()
    for i,event in zip(switches,events['events']):
        assert event['from_state'] == states[i-1] and event['to_state'] == states[i]
    quality = list(csv.DictReader((out/'frame_quality.csv').open()))
    assert len(quality)==n and [int(r['frame_index']) for r in quality]==ids.tolist()
    report = json.loads((out/'fit_report.json').read_text())
    return dict(episode=name,frames=n,all_checks_passed=True,
        capture_delta_time_ms=stats(np.diff(t)*1000),
        gaps_above_200ms_frame_indices=ids[1:][np.diff(t)>.2].tolist(),
        accepted_stereo_joint_frames=report['valid_stereo_observations'],
        total_joint_frames=report['total_joint_frames'],
        both_tips_stereo_supported_frames=int(fit['stereo_measurement_valid'][:,[4,8]].all(1).sum()),
        left_reprojection_median_px=report['reprojection_left_median_px'],
        left_reprojection_p95_px=report['reprojection_left_p95_px'],
        gripper_switch_frames=ids[switches].tolist(), variants=variants,
        fit_sha256=digest(out/'nn_v5_stereo_fit.npz'))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--batch',type=Path,default=ROOT/'our_data/policy_data')
    p.add_argument('--completed-only',action='store_true')
    args=p.parse_args();batch=args.batch.resolve()
    state=json.loads((batch/'batch_status.json').read_text())
    inventory=json.loads((batch/'remote_inventory.json').read_text())
    names=[e['name'] for e in inventory]
    if args.completed_only:
        names=[n for n in names if state['episodes'][n]['stage']=='completed']
    reports=[];failed=[]
    for name in names:
        try:
            report=check_episode(batch,name);reports.append(report)
            print(name,'PASSED',report['frames'],flush=True)
        except Exception as error:
            failed.append(dict(episode=name,error=repr(error)))
            print(name,'FAILED',repr(error),flush=True)
    variants={}
    for stage in ('raw','smoothed'):
        variants[stage]={key:sum(bool(r['variants'][stage][key]) for r in reports) for key in
                         ('frames_above_30mm','frames_above_50mm','frames_above_30deg')}
        variants[stage]['episode_counts_exceeding_review_thresholds']=variants[stage].copy()
        for key in ('frames_above_30mm','frames_above_50mm','frames_above_30deg'):
            variants[stage][key]=sum(len(r['variants'][stage][key]) for r in reports)
        variants[stage]['maximum_translation_step_mm']=max(
            (r['variants'][stage]['translation_step_mm']['maximum'] for r in reports),default=None)
        variants[stage]['maximum_rotation_step_deg']=max(
            (r['variants'][stage]['rotation_step_deg']['maximum'] for r in reports),default=None)
        variants[stage]['episodes_with_review_flags']=[r['episode'] for r in reports if any(
            r['variants'][stage][key] for key in ('frames_above_30mm','frames_above_30deg'))]
    source_methods=state.get('method_source_sha256',{})
    assert source_methods and all(digest(ROOT/'scripts'/name)==expected_hash
                                  for name,expected_hash in source_methods.items()), 'Core method source changed'
    result=dict(status='passed' if not failed else 'failed',
        completed_utc=datetime.now(timezone.utc).isoformat(),scope='completed subset' if args.completed_only else 'entire requested batch',
        requested_episodes=len(inventory),checked_episodes=len(reports),checked_frames=sum(r['frames'] for r in reports),
        accepted_stereo_joint_frames=sum(r['accepted_stereo_joint_frames'] for r in reports),
        total_joint_frames=sum(r['total_joint_frames'] for r in reports),
        both_tips_stereo_supported_frames=sum(r['both_tips_stereo_supported_frames'] for r in reports),
        source_hash_audits_unchanged=True,core_method_source_sha256_verified=source_methods,
        camera_frame_only=True,no_robot_extrinsics=True,no_pose_lock_or_state_compensation=True,
        full_frames_and_serialization_checked=True,variants=variants,episodes=reports,failures=failed,
        note='Review thresholds flag motion and reprojection consistency; they do not establish physical grasp accuracy.')
    filename='trajectory_validation_interim.json' if args.completed_only else 'trajectory_validation.json'
    write(batch/'nn_v5'/filename,result)
    print(json.dumps({k:v for k,v in result.items() if k!='episodes'},ensure_ascii=False),flush=True)
    return int(bool(failed))


if __name__=='__main__':
    raise SystemExit(main())
