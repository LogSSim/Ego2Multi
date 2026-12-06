#!/usr/bin/env python3
"""Prepare shared RGB/RGB-D ACT data from the audited grasp nn_v5 batch.

Current inputs are an estimated demonstration proxy from the same-frame legacy
Sapiens2 + depth/WiLoR cache, not robot feedback and not the offline nn_v5 fit.
Future labels copy the saved nn_v5 smoothed base-frame flange actions exactly.
No robot connections, new inference, or source modifications occur.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys
import time

import cv2
import numpy as np
import yaml

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from preprocess.AriaHandsTypes import MidpointFrameBuilder
from prepare_oct19_robot_trajectories import checked_transform, load_geometry, GEOMETRY_REPORT

HEIGHT, WIDTH = 180, 320
MIN_DEPTH_M, MAX_DEPTH_M = .05, 5.
STATE_FIELDS = ('frame_index', 'zed_image_timestamp_ns', 'time_s', 'camera_matrix',
    'camera_name', 'hand', 'metadata_json', 'T_camera_gripper',
    'T_camera_gripper_wilor', 'output_present', 'grasp_valid', 'grasp_state_raw',
    'pinch_ratio', 'pinch_distance_m', 'palm_length_m', 'keypoints_wilor_camera_m')
TARGET_FIELDS = ('frame_index', 'zed_image_timestamp_ns', 'time_s', 'camera_matrix',
    'camera_name', 'hand', 'metadata_json', 'T_base_zed', 'T_base_flange',
    'T_flange_pinch_open', 'T_camera_gripper', 'grasp_state', 'valid',
    'action_base_10d_closure')


def now():
    return datetime.now(timezone.utc).isoformat()


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
    temporary.replace(path)


def load_fields(path, fields):
    with np.load(path, allow_pickle=False) as archive:
        return {key: archive[key].copy() for key in fields}


def encode(pose, grasp, valid):
    result = np.full((len(pose), 10), np.nan, np.float32)
    result[valid] = np.c_[pose[valid, :3, 3], pose[valid, :3, :2].reshape(-1, 6), grasp[valid]]
    return result


def full_windows(valid, indices, times, horizon, stride, max_gap):
    """Compute independent full t+1..t+H windows without gaps/tail padding."""
    starts = []
    for i in range(0, len(valid) - horizon, stride):
        end = i + horizon + 1
        if (valid[i:end].all() and (np.diff(indices[i:end]) == 1).all()
            and (np.diff(times[i:end]) > 0).all() and (np.diff(times[i:end]) <= max_gap).all()):
            starts.append(i)
    return starts


def geometry_rotations(points, present):
    """Rebuild geometry using only frame i and the previous accepted sign."""
    n = len(points)
    rotations = np.full((n, 3, 3), np.nan)
    valid = np.zeros(n, bool)
    builder = MidpointFrameBuilder(use_sign_consistency=True)
    previous = None
    needed = points[:, [0, 1, 5, 6, 8, 11]]
    hand_valid = present & np.isfinite(needed).all(axis=(1, 2)) & (needed[..., 2] > 0).all(axis=1)
    for i in range(n):
        if not hand_valid[i]:
            previous = None
            continue
        p = points[i]
        rotation = builder.build(thumb_w=p[0], index_w=p[1], thumb_base_w=p[6],
            index_base_w=p[8], wrist_w=p[5], midpoint_w=(p[0]+p[1])/2, prev_R=previous)
        if rotation is None or not np.isfinite(rotation).all():
            previous = None
            continue
        rotations[i] = rotation
        valid[i] = True
        previous = rotation
    return rotations, valid, hand_valid


def current_state(state, base, tool):
    """Do not read final/debounced grasp or legacy final valid masks."""
    points = state['keypoints_wilor_camera_m'].astype(float)
    rotations, geometric_valid, hand_valid = geometry_rotations(points, state['output_present'])
    np.testing.assert_array_equal(state['grasp_valid'], hand_valid)
    gap = np.linalg.norm(points[:, 0] - points[:, 1], axis=1)
    palm = np.linalg.norm(points[:, 11] - points[:, 5], axis=1)
    ratio = np.full(len(points), np.nan)
    ratio[hand_valid & (palm > .01)] = gap[hand_valid & (palm > .01)] / palm[hand_valid & (palm > .01)]
    for k, expected in [('pinch_distance_m', gap), ('palm_length_m', palm), ('pinch_ratio', ratio)]:
        np.testing.assert_allclose(state[k], expected, atol=0, rtol=0, equal_nan=True)
    raw = np.full(len(points), -1, np.int8)
    raw[hand_valid & (palm > .01)] = (ratio[hand_valid & (palm > .01)] < 1.).astype(np.int8)
    raw[hand_valid & (palm <= .01)] = (gap[hand_valid & (palm <= .01)] < .105).astype(np.int8)
    np.testing.assert_array_equal(state['grasp_state_raw'], raw)
    camera = state['T_camera_gripper'].astype(float)
    np.testing.assert_allclose(camera[geometric_valid, :3, :3], rotations[geometric_valid], atol=1e-12, rtol=0)
    np.testing.assert_allclose(state['T_camera_gripper_wilor'][geometric_valid, :3, :3], rotations[geometric_valid], atol=1e-12, rtol=0)
    valid = geometric_valid & np.isin(raw, [0, 1]) & np.isfinite(camera).all(axis=(1, 2))
    checked_transform(camera[valid])
    flange = np.full_like(camera, np.nan)
    flange[valid] = base @ camera[valid] @ np.linalg.inv(tool)
    checked_transform(flange[valid])
    # Independent vector form also checks one fixed tool rotation/translation.
    rotation = base[:3, :3] @ camera[valid, :3, :3] @ tool[:3, :3].T
    translation = camera[valid, :3, 3] @ base[:3, :3].T + base[:3, 3] - rotation @ tool[:3, 3]
    np.testing.assert_allclose(flange[valid, :3, :3], rotation, atol=1e-12, rtol=0)
    np.testing.assert_allclose(flange[valid, :3, 3], translation, atol=1e-12, rtol=0)
    return encode(flange, raw, valid), valid


def source_identity(batch, name, manifest_rows):
    """Reuse final SHA/CRC audit and require source sizes + mtimes unchanged."""
    episode = batch/'grasp'/name
    audit_path = batch/'source_audits'/(name+'.json')
    audit = json.loads(audit_path.read_text())
    assert audit['status'] == 'passed' and audit['episode'] == name
    assert audit['source_unchanged'] and audit['npz_all_arrays_read_crc_checked']
    signature = hashlib.sha256(json.dumps(manifest_rows, sort_keys=True).encode()).hexdigest()
    assert audit['manifest_signature'] == signature
    original = {r['path']: r for r in manifest_rows}
    assert set(original) == {r['path'] for r in audit['files']}
    for row in audit['files']:
        p = batch/'grasp'/row['path']
        stat = p.stat()
        assert row['sha256'] == original[row['path']]['sha256']
        assert stat.st_size == row['bytes'] and stat.st_mtime_ns == row['local_mtime_ns'], str(p)
    capture = json.loads((episode/'metadata.json').read_text())
    records = [json.loads(s) for s in (episode/'frames.jsonl').read_text().splitlines() if s.strip()]
    assert capture['session_id'] == name and capture['status'] == 'completed' and capture.get('error') is None
    assert capture['saved_pairs'] == audit['frames'] == len(records)
    return episode, capture, records, audit_path


def contract_qa(batch, output, report, base, tool, targets, horizon, stride, max_gap):
    """Second read verifies the saved trainer contract against independent sources."""
    qa = dict(schema_version=1, status='running', created_utc=now(), episodes=[],
        target_version='nn_v5', current_state_causal=True, state_is_measured_robot_feedback=False,
        raw_nn_v5_fit_is_causal=False, future_label_offsets=list(range(1, horizon+1)),
        raw_source_sha256_audit_reused=True, fixed_open_tool_mapping=True,
        labels_apply_no_additional_compensation=True)
    for row in report['episodes']:
        name = row['episode']
        state = load_fields(batch/'work_v6/episodes'/name/'sapiens2_depth_fused_actions.npz', STATE_FIELDS)
        target = load_fields(targets[name], TARGET_FIELDS)
        with np.load(row['prepared_act_path'], allow_pickle=False) as saved:
            n = len(saved['valid'])
            meta = json.loads(str(saved['metadata_json']))
            assert meta['current_state_causal'] and meta['state_uses_future_frames'] is False
            assert meta['target_version'] == 'nn_v5' and meta['target_uses_offline_future_frames']
            for key in ('frame_index','zed_image_timestamp_ns','time_s'):
                np.testing.assert_array_equal(saved[key], target[key])
                np.testing.assert_array_equal(saved[key], state[key])
            np.testing.assert_array_equal(saved['target_action10'], target['action_base_10d_closure'].astype(np.float32))
            # Reconstruct saved state directly from individual point transforms,
            # without calling the preparation encoder/current_state routine.
            mask = saved['state_valid']
            camera = state['T_camera_gripper'][mask]
            r = base[:3,:3] @ camera[:,:3,:3] @ tool[:3,:3].T
            p = camera[:,:3,3] @ base[:3,:3].T + base[:3,3] - r @ tool[:3,3]
            expected = np.concatenate((p, r[:,:,:2].reshape(-1,6), state['grasp_state_raw'][mask,None]),axis=1).astype(np.float32)
            np.testing.assert_array_equal(saved['state_action10'][mask], expected)
            np.testing.assert_array_equal(saved['valid'], saved['state_valid'] & saved['target_valid'])
            np.testing.assert_array_equal(saved['target_valid'], target['valid'])
            assert np.isnan(saved['state_action10'][~mask]).all()
            assert np.isnan(saved['target_action10'][~saved['target_valid']]).all()
            checked_transform(target['T_base_flange'][target['valid']])
            np.testing.assert_allclose(target['T_base_flange']@tool, base@target['T_camera_gripper'], atol=1e-12, rtol=0)
            np.testing.assert_array_equal(target['T_flange_pinch_open'], tool)
            assert np.isin(saved['state_action10'][mask,9], [0,1]).all()
            assert np.isin(saved['target_action10'][saved['target_valid'],9], [0,1]).all()
            windows = full_windows(saved['valid'], saved['frame_index'], saved['time_s'], horizon, stride, max_gap)
            assert windows == row['window_start_rows'] and windows
            assert saved['rgb'].shape == (n,HEIGHT,WIDTH,3) and saved['rgb'].dtype == np.uint8
            depth = saved['depth']
            assert depth.shape == (n,HEIGHT,WIDTH) and depth.dtype == np.float32
            assert np.isfinite(depth).all() and ((depth == 0) | ((depth>MIN_DEPTH_M)&(depth<MAX_DEPTH_M))).all()
            sample_rows = sorted({0,n//2,n-1})
            for i in sample_rows:
                with np.load(batch/'grasp'/name/'frames'/f'{i:06d}.npz',allow_pickle=False) as capture:
                    rgb = capture['zed_left_rgb']
                    raw_depth = capture['zed_depth_m']
                    # Every output RGB pixel and depth value on first/mid/last.
                    np.testing.assert_array_equal(saved['rgb'][i],cv2.resize(rgb,(WIDTH,HEIGHT),interpolation=cv2.INTER_AREA))
                    ys=(np.arange(HEIGHT)*raw_depth.shape[0]//HEIGHT).astype(int)
                    xs=(np.arange(WIDTH)*raw_depth.shape[1]//WIDTH).astype(int)
                    expected_depth=raw_depth[ys[:,None],xs[None,:]].astype(np.float32)
                    expected_depth[~(np.isfinite(expected_depth)&(expected_depth>MIN_DEPTH_M)&(expected_depth<MAX_DEPTH_M))]=0
                    np.testing.assert_array_equal(depth[i],expected_depth)
            np.testing.assert_array_equal(saved['camera_state9'],np.broadcast_to(np.r_[base[:3,3],base[:3,:2].reshape(6)].astype(np.float32),(n,9)))
            np.testing.assert_array_equal(saved['camera_matrix'],np.diag([WIDTH/1280,HEIGHT/720,1.])@saved['original_camera_matrix'])
        qa['episodes'].append(dict(episode=name,frames=n,full_future_windows=len(windows),
            target_all_frames_exact_float32=True,state_fixed_transform_all_frames=True,
            raw_binary_threshold_verified=True,unfiltered_geometry_verified=True,
            original_timestamp_identity_verified=True,independent_masks_verified=True,
            rgb_depth_full_pixel_sample_frame_rows=sample_rows))
    assert len(qa['episodes']) == report['episodes_count']
    qa.update(status='passed',episodes_count=len(qa['episodes']),frames_total=sum(r['frames'] for r in qa['episodes']),
        windows_total=sum(r['full_future_windows'] for r in qa['episodes']),completed_utc=now())
    write_json(output/'contract_qa.json',qa)
    return qa


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--batch-root',type=Path,default=REPO/'our_data/policy_data')
    parser.add_argument('--output',type=Path)
    parser.add_argument('--horizon',type=int,default=8)
    parser.add_argument('--stride',type=int,default=1)
    parser.add_argument('--max-gap-s',type=float,default=.10)
    parser.add_argument('--seed',type=int,default=7)
    parser.add_argument('--split-counts',type=int,nargs=3,default=[48,1,1])
    args=parser.parse_args()
    started=time.monotonic();cv2.setNumThreads(4)
    batch=args.batch_root.resolve(); output=(args.output or batch/'act_training').resolve()
    destination=output/'prepared_act/episodes';destination.mkdir(parents=True,exist_ok=True)
    progress=output/'preparation_progress.txt'
    def update(message):
        progress.write_text(now()+' '+message+'\n');print(message,flush=True)
    transfer_path=batch/'transfer_verification.json';transfer=json.loads(transfer_path.read_text())
    assert transfer['status']=='passed' and transfer['all_sha256_verified'] and not transfer['hash_mismatches']
    inventory=json.loads((batch/'remote_inventory.json').read_text())
    manifest=json.loads((batch/'remote_transfer_manifest.json').read_text())
    names=sorted(r['name'] for r in inventory)
    assert len(names)==transfer['episodes_total']==50 and len(set(names))==len(names)
    assert transfer['frames_total']==manifest['frames']==5799
    assert {p.name for p in (batch/'grasp').glob('episode_*') if p.is_dir()}==set(names)
    assert not ({p.stem for p in destination.glob('episode_*.npz')}-set(names))
    assert sum(args.split_counts)==len(names) and min(args.split_counts)>0
    confirmation_path=batch/'camera_calibration_confirmation.json'
    confirmation=json.loads(confirmation_path.read_text())
    assert confirmation['status']=='confirmed' and confirmation['camera_unchanged'] and confirmation['user_confirmed']
    calibration_path=Path(confirmation['calibration_path']);calibration=yaml.safe_load(calibration_path.read_text())
    calibration_sha=sha(calibration_path); assert calibration_sha==confirmation['calibration_sha256']
    assert calibration['cammount_link']=='link_base' and calibration['camera']['stream']=='left_rectified_optical'
    base=checked_transform(calibration['T_base_zed']);tools,geometry=load_geometry();tool=tools[0]
    geometry_sha=sha(GEOMETRY_REPORT);camera9=np.r_[base[:3,3],base[:3,:2].reshape(6)].astype(np.float32)
    target_paths=sorted((batch/'replay_upload/nn_v5').glob('trajectory_*/robot_nn_v5_smoothed.npz'))
    targets={json.loads(str(load_fields(p,('metadata_json',))['metadata_json']))['episode']:p for p in target_paths}
    assert set(targets)==set(names)
    manifest_by_episode={name:[r for r in manifest['files'] if r['path'].split('/')[0]==name] for name in names}
    order=np.random.default_rng(args.seed).permutation(names).tolist();a,b=args.split_counts[:2]
    split=dict(train=sorted(order[:a]),validation=sorted(order[a:a+b]),test=sorted(order[a+b:]))
    write_json(output/'split.json',split)
    inputs=[]
    def record(path,role):
        path=Path(path).resolve(); digest=sha(path)
        inputs.append(dict(path=str(path),role=role,sha256=digest,bytes=path.stat().st_size))
        return digest
    for path,role in [(calibration_path,'fixed_camera_extrinsics'),(confirmation_path,'direct_user_calibration_confirmation'),
        (GEOMETRY_REPORT,'fixed_nominal_URDF_tool'),(Path(__file__),'preparation_code'),
        (transfer_path,'complete_transfer_SHA256_verification'),(batch/'remote_transfer_manifest.json','remote_raw_SHA256_manifest')]:record(path,role)
    report=dict(schema_version=1,status='running',created_utc=now(),source_root=str(batch),output_root=str(output),
        camera='zed_left',camera_serial=str(calibration['camera']['serial']),image_hw=[HEIGHT,WIDTH],
        target_version='nn_v5',current_state_causal=True,state_uses_future_frames=False,
        state_is_measured_robot_feedback=False,robot_feedback_available=False,
        state_source='same-frame legacy Sapiens2+depth/WiLoR T_camera_gripper plus grasp_state_raw; estimated demonstration proxy',
        state_pose_filter='none; orientation previous-sign continuity only',state_grasp_filter='none; same-frame raw pinch threshold',
        state_valid_policy='current output_present and raw landmark geometry/finite transform and raw grasp; never final debounced mask',
        target_source='saved robot_nn_v5_smoothed.npz:action_base_10d_closure copied with float32 cast only',
        target_uses_offline_future_frames=True,raw_nn_v5_fit_uses_offline_future_frames=True,
        target_smoothing='existing full-sequence nn_v5 fit plus Gaussian XYZ/SO3 sigma=100ms; no preparation smoothing',
        state_target_distribution_gap='state uses same-frame legacy RGB-D fusion; labels use offline stereo kinematic fit; neither is measured robot feedback',
        action_order='base flange XYZ metres, R[:, :2].reshape(6) row-major, binary grasp 0=open/1=closed',
        T_base_zed=base.tolist(),T_flange_pinch_open=tool.tolist(),tool_mapping_mode='fixed_open_nominal_URDF',
        mapping='T_base_flange = T_base_zed @ T_camera_gripper @ inverse(T_flange_pinch_open)',
        binary_state_tool_compensation=False,target_additional_transform=False,
        camera_extrinsics=str(calibration_path),camera_extrinsics_sha256=calibration_sha,
        calibration_confirmation=confirmation,geometry_source=str(GEOMETRY_REPORT),geometry_sha256=geometry_sha,
        tool_calibration_measured=False,calibration_validation_status=calibration.get('validation',{}).get('status','insufficient_independent_poses'),
        rgb_policy=dict(field='zed_left_rgb',dtype='uint8',order='RGB',resize='cv2.INTER_AREA'),
        depth_policy=dict(field='zed_depth_m',units='metres optical Z',dtype='float32',resize='cv2.INTER_NEAREST',
            valid_depth_min_m=MIN_DEPTH_M,valid_depth_max_m=MAX_DEPTH_M,invalid_value_m=0.,temporal_fill=False,spatial_fill=False),
        raw_source_audit_reused=True,raw_source_arrays_read=['zed_left_rgb','zed_depth_m'],
        modalities_share_prepared_files=True,rgb_trainer_must_not_deserialize_depth=True,
        seed=args.seed,split_counts=args.split_counts,horizon=args.horizon,stride=args.stride,max_gap_s=args.max_gap_s,
        future_label_rule='t+1..t+8 within full valid/index/time contiguous chunks; no tail padding',
        hardware_connections=0,robot_commands_sent=False,episodes=[])
    update('Starting shared ACT preparation: 50 episodes, 5799 frames')
    for number,name in enumerate(names,1):
        episode,capture,records,audit_path=source_identity(batch,name,manifest_by_episode[name])
        camera=capture['cameras']['zed'];assert str(camera['serial'])==str(calibration['camera']['serial'])
        assert camera['left']['rectified'] and capture['color_order']=='RGB'
        assert camera['left']['image_size']==[1280,720]
        n=len(records);ids=np.asarray([r['index'] for r in records],np.int64)
        timestamps=np.asarray([r['zed']['image_timestamp_ns'] for r in records],np.int64)
        np.testing.assert_array_equal(ids,np.arange(n));assert (np.diff(timestamps)>0).all()
        time_s=(timestamps-timestamps[0])*1e-9;K=np.asarray(camera['left']['K'],float)
        np.testing.assert_allclose(K,calibration['camera']['K'],atol=.1,rtol=0)
        state_path=batch/'work_v6/episodes'/name/'sapiens2_depth_fused_actions.npz'
        state=load_fields(state_path,STATE_FIELDS);target=load_fields(targets[name],TARGET_FIELDS)
        target_meta=json.loads(str(target['metadata_json']));state_meta=json.loads(str(state['metadata_json']))
        assert target_meta['trajectory_version']=='nn_v5' and target_meta['stage']=='smoothed'
        assert target_meta['camera_extrinsics_sha256']==calibration_sha
        assert target_meta['physical_gripper_geometry_sha256']==geometry_sha
        assert target_meta['tool_mapping_mode']=='fixed_open_nominal_URDF'
        assert target_meta['binary_state_tool_compensation'] is False and target_meta['switch_pose_replacement'] is False
        assert state_meta['no_temporal_smoothing'] is True and state_meta['model_metadata']['temporal_smoothing'] is False
        for source in (state,target):
            for k,expected in [('frame_index',ids),('zed_image_timestamp_ns',timestamps),('time_s',time_s),('camera_matrix',K)]:
                np.testing.assert_array_equal(source[k],expected)
            assert str(source['hand'])=='left' and str(source['camera_name'])=='zed_left'
        np.testing.assert_array_equal(target['T_base_zed'],base);np.testing.assert_array_equal(target['T_flange_pinch_open'],tool)
        state_action,state_valid=current_state(state,base,tool)
        target_action=target['action_base_10d_closure'].astype(np.float32);target_valid=target['valid'].astype(bool)
        np.testing.assert_array_equal(target_action,encode(target['T_base_flange'],target['grasp_state'],target_valid))
        valid=state_valid&target_valid
        images=np.empty((n,HEIGHT,WIDTH,3),np.uint8);depths=np.empty((n,HEIGHT,WIDTH),np.float32)
        depth_nonzero=0
        for i,r in enumerate(records):
            frame=(episode/r['file']).resolve();assert frame==(episode/'frames'/f'{i:06d}.npz').resolve()
            with np.load(frame,allow_pickle=False) as raw:
                rgb=raw['zed_left_rgb'];depth=raw['zed_depth_m']
                assert rgb.shape==(720,1280,3) and rgb.dtype==np.uint8
                assert depth.shape==(720,1280) and depth.dtype==np.float32
                images[i]=cv2.resize(rgb,(WIDTH,HEIGHT),interpolation=cv2.INTER_AREA)
                reduced=cv2.resize(depth,(WIDTH,HEIGHT),interpolation=cv2.INTER_NEAREST)
                good=np.isfinite(reduced)&(reduced>MIN_DEPTH_M)&(reduced<MAX_DEPTH_M)
                depths[i]=np.where(good,reduced,0.).astype(np.float32);depth_nonzero+=int(good.sum())
        windows=full_windows(valid,ids,time_s,args.horizon,args.stride,args.max_gap_s);assert windows
        state_sha=record(state_path,'current_same_frame_legacy_fusion_state')
        target_sha=record(targets[name],'future_nn_v5_smoothed_flange_labels')
        audit_sha=record(audit_path,'original_raw_SHA256_and_CRC_audit')
        description={k:report[k] for k in ('target_version','current_state_causal','state_uses_future_frames',
            'state_is_measured_robot_feedback','state_source','state_pose_filter','state_grasp_filter',
            'state_valid_policy','target_source','target_uses_offline_future_frames','target_smoothing',
            'raw_nn_v5_fit_uses_offline_future_frames','state_target_distribution_gap','action_order','tool_mapping_mode',
            'mapping','binary_state_tool_compensation','target_additional_transform','camera_extrinsics_sha256',
            'geometry_sha256','rgb_policy','depth_policy','hardware_connections','robot_commands_sent')}
        description.update(schema_version=1,episode=name,camera='zed_left',camera_serial=str(camera['serial']),
            fps=float(camera['fps']),image_hw=[HEIGHT,WIDTH],original_image_hw=[720,1280],
            source_state_npz=str(state_path),source_state_sha256=state_sha,
            source_target_npz=str(targets[name]),source_target_sha256=target_sha,
            source_audit_json=str(audit_path),source_audit_sha256=audit_sha,
            camera_state9_order='T_base_zed XYZ metres; R[:, :2].reshape(6) row-major',
            valid_policy='state_valid & target_valid; all original rows retained; invalid individual actions all-NaN',
            same_frame_rgb_depth_archive=True,depth_optional_input=True,done_supervision=False)
        path=destination/(name+'.npz');temporary=path.with_suffix('.tmp.npz')
        np.savez(temporary,rgb=images,depth=depths,state_action10=state_action,target_action10=target_action,
            camera_state9=np.broadcast_to(camera9,(n,9)).copy(),frame_index=ids,time_s=time_s,
            zed_image_timestamp_ns=timestamps,valid=valid,state_valid=state_valid,target_valid=target_valid,
            camera_matrix=np.diag([WIDTH/1280,HEIGHT/720,1.])@K,original_camera_matrix=K,T_base_zed=base,
            T_flange_pinch_open=tool,metadata_json=np.asarray(json.dumps(description,ensure_ascii=False)))
        temporary.replace(path)
        with np.load(path,allow_pickle=False) as saved:
            for key,expected in [('state_action10',state_action),('target_action10',target_action),('valid',valid),('frame_index',ids)]:
                np.testing.assert_array_equal(saved[key],expected)
        summary=dict(episode=name,frames=n,state_valid_frames=int(state_valid.sum()),target_valid_frames=int(target_valid.sum()),
            valid_frames=int(valid.sum()),invalid_frame_indices=ids[~valid].astype(int).tolist(),windows=len(windows),
            window_start_rows=windows,window_start_frame_indices=ids[windows].astype(int).tolist(),
            prepared_act_path=str(path),prepared_act_sha256=sha(path),prepared_act_bytes=path.stat().st_size,
            depth_valid_fraction=depth_nonzero/(n*HEIGHT*WIDTH),raw_threshold_verified=True,unfiltered_geometry_verified=True)
        report['episodes'].append(summary);write_json(output/'preparation_report.partial.json',report)
        update(f'{number:02d}/{len(names)} {name}: {n} frames, {valid.sum()} valid, {len(windows)} full future windows')
    total=sum(r['frames'] for r in report['episodes']);assert total==transfer['frames_total']==5799
    report.update(status='passed',episodes_count=len(names),frames_total=total,
        state_valid_frames_total=sum(r['state_valid_frames'] for r in report['episodes']),
        target_valid_frames_total=sum(r['target_valid_frames'] for r in report['episodes']),
        valid_frames_total=sum(r['valid_frames'] for r in report['episodes']),windows_total=sum(r['windows'] for r in report['episodes']),
        prepared_bytes_total=sum(r['prepared_act_bytes'] for r in report['episodes']),
        completed_utc=now(),elapsed_seconds=time.monotonic()-started)
    write_json(output/'input_sha256_manifest.json',dict(algorithm='SHA-256',raw_53GB_rehashed=False,
        raw_full_SHA256_source=str(transfer_path),source_audits_size_mtime_rechecked=True,inputs=inputs))
    write_json(output/'preparation_report.json',report)
    update('All 50 prepared episodes written; running independent persisted-contract QA')
    qa=contract_qa(batch,output,report,base,tool,targets,args.horizon,args.stride,args.max_gap_s)
    report.update(contract_qa_status=qa['status'],contract_qa_sha256=sha(output/'contract_qa.json'))
    write_json(output/'preparation_report.json',report)
    (output/'README.md').write_text(
        '# grasp nn_v5 shared ACT preparation\n\n'
        f'50 complete episodes, {total} captured rows, {report["windows_total"]} full future-8 windows. '
        'Whole-episode split is seed 7: 48 train, 1 validation, 1 test; split.json is shared.\n\n'
        '`prepared_act/episodes/*.npz` is shared by RGB and RGB-D. RGB is uint8 RGB 320x180 INTER_AREA; '
        'depth is same-frame ZED optical-Z float32 metres, INTER_NEAREST, invalid zero, no fill. '
        'RGB training must use an explicit array whitelist that excludes depth.\n\n'
        '`state_action10` uses each frame\'s unfiltered legacy Sapiens2 + depth/WiLoR fusion pose and '
        '`grasp_state_raw`, with previous-sign geometry continuity only. It is a causal estimated '
        'demonstration proxy, not measured robot feedback; deployment robot feedback has a distribution gap. '
        'It never uses the nn_v5 full-sequence skeleton as a causal state. Raw grasp thresholds and '
        'geometry are independently checked; final debounced grasp/valid fields are not selected.\n\n'
        '`target_action10` copies saved nn_v5 smoothed robot-base flange actions, float32 cast only. '
        'These labels include offline full-sequence kinematics plus 100 ms XYZ/SO3 smoothing. '
        'Both raw and smoothed nn_v5 fits are offline labels; raw does not imply causal.\n\n'
        'Both state and label use the same user-confirmed Oct22 fixed camera extrinsics and nominal '
        'open URDF tool mapping. State is transformed once; target labels already contain the mapping '
        'and receive no second transform. No state-dependent tool offset, no opening/closing pose lock. '
        'Actions are flange XYZ metres, row-major first two rotation columns, binary 0=open/1=closed.\n\n'
        'All original frame identities and exact ZED timestamps remain; independent valid masks are saved. '
        'Future targets are t+1..t+8, full valid continuous chunks only, no padding across gaps/tails. '
        'Normalization is computed by the trainer on train episodes only.\n\n'
        'The complete raw-transfer SHA-256 + per-episode CRC audits are reused after source size/mtime checks. '
        'Preparation reads RGB/depth members and their ZIP CRC; contract_qa.json re-reads saved arrays, '
        'checks all action/timestamp/mask rows and full first/middle/last RGB/depth pixels per episode. '
        'No hardware is connected and no robot command is sent.\n',encoding='utf-8')
    update(f'PASSED: {len(names)} episodes, {total} frames, {report["windows_total"]} future-8 windows; contract QA passed')


if __name__=='__main__':
    main()
