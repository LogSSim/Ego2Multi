#!/usr/bin/env python3
"""Resume offline nn_v5 base/flange exports as audited episodes finish.

This watcher never launches inference, changes batch_status.json, connects to a
robot, or uploads files. Numerical pose/tool conversion reuses prior exporters.
"""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import time
import traceback

import numpy as np
from scipy.spatial.transform import Rotation
import yaml

import export_nn_v1 as legacy
from export_nn_v5_robot import POSITION, ORIENTATION
from extract_oct22_n_v3_n_v4 import load, write_points
from prepare_oct19_robot_trajectories import checked_transform, encodings, load_geometry, plain, pose_steps, sha, write_json

ROOT = Path(__file__).resolve().parents[1]
LEGACY_FIELDS = ('frame_index', 'timestamp_unix_ns', 'zed_image_timestamp_ns', 'time_s', 'camera_matrix',
    'zed_host_timestamp_unix_ns', 'grasp_state', 'grasp_valid', 'position_source', 'position_source_raw',
    'position_source_weight_classes', 'position_source_weights', 'depth_anchor_count_raw', 'invalid_reason',
    'gripper_switch', 'pose_held_for_gripper_switch', 'pose_hold_source_index', 'pose_replaced_with_next_frame',
    'gripper_pose_replaced', 'pose_source_side', 'pose_source_index', 'source_pose_valid', 'source_action_valid',
    'valid', 'T_camera_gripper', 'T_base_zed', 'T_base_virtual_hand', 'T_base_flange', 'T_flange_pinch',
    'T_flange_pinch_open', 'position_base_m', 'rotation_base_matrix', 'quaternion_xyzw', 'rpy_xyz_rad',
    'rpy_xyz_unwrapped_rad', 'gripper_sdk_position', 'gripper_closure_fraction', 'gripper_open_fraction',
    'action_base_xyz_rpy_closure', 'action_base_10d_closure', 'step_valid', 'translation_step_mm',
    'rotation_step_deg', 'pinch_step_valid', 'pinch_translation_step_mm', 'pinch_rotation_step_deg',
    'camera_name', 'hand', 'robot_base_calibrated', 'tool_mapping_mode', 'metadata_json')


def now():
    return datetime.now(timezone.utc).isoformat()


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.tmp')
    write_json(temporary, value)
    temporary.replace(path)


def source_identity(batch, name, expected_rows):
    ep = batch / 'grasp' / name
    capture = json.loads((ep/'metadata.json').read_text())
    records = [json.loads(s) for s in (ep/'frames.jsonl').read_text().splitlines() if s.strip()]
    audit = json.loads((batch/'source_audits'/(name+'.json')).read_text())
    assert audit['status'] == 'passed' and audit['episode'] == name
    assert audit['frames'] == len(records) == capture['saved_pairs']
    assert capture['status'] == 'completed' and capture.get('error') is None
    signature = hashlib.sha256(json.dumps(expected_rows, sort_keys=True).encode()).hexdigest()
    assert audit['manifest_signature'] == signature
    assert {r['path'] for r in audit['files']} == {r['path'] for r in expected_rows}
    for row in audit['files']:
        p = batch/'grasp'/row['path']
        stat = p.stat()
        assert stat.st_size == row['bytes'] and stat.st_mtime_ns == row['local_mtime_ns'], str(p)
    assert [r['index'] for r in records] == list(range(len(records)))
    return ep, capture, records, audit


def independent_audit(batch, name, release_dir, records, tool):
    fit = load(batch/'nn_v5/episodes'/name/'nn_v5_stereo_fit.npz')
    points = fit['keypoints_camera_m_standard21'].astype(float)
    x = points[:,5]-points[:,2]
    x /= np.linalg.norm(x, axis=1, keepdims=True)
    y = points[:,[2,5]].mean(1)-points[:,0]
    y -= np.einsum('ij,ij->i',x,y)[:,None]*x
    y /= np.linalg.norm(y,axis=1,keepdims=True)
    geometric = np.stack((x,y,np.cross(x,y)),axis=-1)
    previous=None
    for i in range(len(geometric)):
        if i and (fit['zed_image_timestamp_ns'][i]-fit['zed_image_timestamp_ns'][i-1])*1e-9>.2:
            previous=None
        if previous is not None and previous[:,0]@geometric[i,:,0]<0:
            geometric[i,:,:2]*=-1
        previous=geometric[i]
    ids = np.asarray([r['index'] for r in records])
    times = np.asarray([r['zed']['image_timestamp_ns'] for r in records],np.int64)
    host = np.asarray([r['zed']['host_unix_ns'] for r in records],np.int64)
    result = []
    for stage in ('raw','smoothed'):
        stem = release_dir/('robot_nn_v5_'+stage)
        data = load(stem.with_suffix('.npz'))
        assert set(data) == set(LEGACY_FIELDS), 'Core NPZ field schema differs from previous release'
        for k,reference in [('frame_index',ids),('zed_image_timestamp_ns',times),('timestamp_unix_ns',host),('grasp_state',fit['grasp_state'])]:
            np.testing.assert_array_equal(data[k],reference)
        np.testing.assert_array_equal(data['pose_source_index'],ids)
        assert not data['gripper_pose_replaced'].any() and not data['pose_held_for_gripper_switch'].any()
        assert not data['pose_replaced_with_next_frame'].any() and data['valid'].all()
        np.testing.assert_array_equal(data['gripper_sdk_position'],850*(1-fit['grasp_state'].astype(np.int64)))
        if stage=='raw':
            np.testing.assert_array_equal(data['T_camera_gripper'][:,:3,3],fit['grasp_center_camera_m'])
            np.testing.assert_allclose(data['T_camera_gripper'][:,:3,:3],geometric,atol=1e-12,rtol=0)
            np.testing.assert_allclose(data['T_camera_gripper'][:,:3,3],points[:,[4,8]].mean(1),atol=6e-8,rtol=0)
        source=load(batch/'nn_v5/episodes'/name/('grasp_center_camera_nn_v5_'+stage+'.npz'))
        np.testing.assert_array_equal(data['T_camera_gripper'],source['T_reference_grasp_center'])
        target=data['T_base_flange']; base=data['T_base_zed']
        np.testing.assert_allclose(target@tool,base@data['T_camera_gripper'],atol=1e-12,rtol=0)
        # Independently transform a flange-local point through inverse tool,
        # grasp-camera and camera-base mappings for first/middle/last rows.
        for i in sorted(set([0,len(ids)//2,len(ids)-1])):
            local=np.asarray([.013,-.012,.007])
            pinch=tool[:3,:3].T@(local-tool[:3,3])
            camera=data['T_camera_gripper'][i,:3,:3]@pinch+data['T_camera_gripper'][i,:3,3]
            expected=base[:3,:3]@camera+base[:3,3]
            actual=target[i,:3,:3]@local+target[i,:3,3]
            np.testing.assert_allclose(actual,expected,atol=1e-12,rtol=0)
        for suffix in ('.csv','_xarm_mm_rad.csv'):
            with stem.with_name(stem.name+suffix).open() as stream: rows=list(csv.DictReader(stream))
            assert len(rows)==len(ids)
            np.testing.assert_array_equal([int(r['frame_index']) for r in rows],ids)
        assert len(json.loads(stem.with_suffix('.json').read_text())['frames'])==len(ids)
        result.append(dict(stage=stage,frames=len(ids),all_source_frames_retained=True,
            camera_pose_exactly_matches_saved_nn_v5=True,raw_midpoint_verified=stage=='raw',
            independent_geometry_and_transform_chain_verified=True,legacy_schema_exact=True,
            timestamps_and_gripper_preserved=True,
            max_flange_step_mm=float(np.nanmax(data['translation_step_mm'])),
            max_flange_rotation_step_deg=float(np.nanmax(data['rotation_step_deg']))))
    return dict(status='passed',episode=name,frames=len(ids),checked_utc=now(),variants=result,robot_commands_sent=False)


def export_episode(batch, number, name, expected_rows, base_camera, calibration, confirmation, fixed_tool, geometry):
    ep,capture,records,audit=source_identity(batch,name,expected_rows)
    serial=str(capture['cameras']['zed']['serial'])
    caldoc=yaml.safe_load(calibration.read_text())
    assert serial==str(caldoc['camera']['serial'])
    source_dir=batch/'nn_v5/episodes'/name
    trajectory_report=json.loads((source_dir/'trajectory_report.json').read_text())
    assert trajectory_report['raw_source_fit_sha256']==sha(source_dir/'nn_v5_stereo_fit.npz')
    centers=batch/'nn_v5_robot';release=batch/'replay_upload/nn_v5'
    destination=release/f'trajectory_{number:02d}_{name}'
    center_destination=centers/'episodes'/name
    signature_files=[source_dir/'nn_v5_stereo_fit.npz',source_dir/'trajectory_report.json',
        source_dir/'grasp_center_camera_nn_v5_raw.npz',source_dir/'grasp_center_camera_nn_v5_smoothed.npz',
        source_dir/'gripper_signals.csv',source_dir/'gripper_events.json',
        batch/'source_audits'/(name+'.json'),ep/'metadata.json',ep/'frames.jsonl',
        calibration,batch/'camera_calibration_confirmation.json',legacy.GEOMETRY,Path(__file__)]
    source_hashes={str(p.resolve()):sha(p) for p in signature_files}
    signature=hashlib.sha256(json.dumps(source_hashes,sort_keys=True).encode()).hexdigest()
    marker=destination/'export_complete.json'
    if marker.exists():
        saved=json.loads(marker.read_text())
        if saved['source_signature']==signature:
            for rel,value in saved['output_files'].items():
                assert sha(destination/rel)==value, f'Existing output modified: {destination/rel}'
            return saved,False
        raise ValueError('Existing completed export has different inputs: '+name)
    # Never publish half an episode. Staging directories are deterministic and
    # disposable: completed products are recognized only by export_complete.
    stage=release/'.staging'/name
    if stage.exists(): shutil.rmtree(stage)
    center_stage=stage/'centers';target=stage/'trajectory'
    local=center_stage/'episodes'/name
    local.mkdir(parents=True);target.mkdir()
    fit=load(source_dir/'nn_v5_stereo_fit.npz')
    for filename in ('gripper_signals.csv','gripper_events.json'):
        legacy.copy(source_dir/filename,local/filename)
    for label in ('raw','smoothed'):
        camera=load(source_dir/('grasp_center_camera_nn_v5_'+label+'.npz'))
        n=len(records)
        assert len(camera['frame_index'])==n and camera['pose_valid'].all() and camera['grasp_valid'].all()
        assert np.isin(fit['grasp_state'],[0,1]).all()
        for frame,transform in [('camera',camera['T_reference_grasp_center']),('base',base_camera@camera['T_reference_grasp_center'])]:
            transform=checked_transform(transform)
            data={k:v.copy() for k,v in camera.items()}
            meta=json.loads(str(data['metadata_json']))
            meta.update(coordinate_frame='zed_left_rectified_optical' if frame=='camera' else 'robot_base',
                camera_serial=serial,camera_extrinsics_applied=frame=='base',
                calibration_file=str(calibration),calibration_sha256=sha(calibration),
                calibration_validation_status=caldoc.get('validation',{}).get('status','insufficient_independent_poses'),
                calibration_reuse_assumption='User confirmed unchanged camera mounting; Oct22 extrinsics reused for this grasp batch',
                calibration_confirmation_source=confirmation,source_sha256=source_hashes,
                position_definition=POSITION,orientation_definition=ORIENTATION,
                target_is_grasp_center_not_flange=True,exporter_additional_smoothing=False)
            quat,rpy,unwrapped=encodings(transform,data['pose_valid'],data['time_s'])
            pair,distance,angle=pose_steps(transform,data['pose_valid'],data['time_s'])
            data.update(T_reference_grasp_center=transform,grasp_center_position_m=transform[:,:3,3].copy(),
                grasp_center_rotation_matrix=transform[:,:3,:3].copy(),quaternion_xyzw=quat,
                rpy_xyz_rad=rpy,rpy_xyz_unwrapped_rad=unwrapped,T_base_camera=base_camera,
                coordinate_frame=np.asarray(meta['coordinate_frame']),controlled_frame=np.asarray('grasp_center_not_flange'),
                step_valid=pair,translation_step_mm=distance,rotation_step_deg=angle,
                metadata_json=np.asarray(json.dumps(meta,ensure_ascii=False,allow_nan=False)))
            write_points(local/f'grasp_center_{frame}_nn_v5_{label}',data)
    np.savez_compressed(local/'stereo_position_provenance.npz',frame_index=fit['frame_index'],
        zed_image_timestamp_ns=fit['zed_image_timestamp_ns'],
        keypoints_camera_m_standard21=fit['keypoints_camera_m_standard21'],
        grasp_center_camera_m=fit['grasp_center_camera_m'],joint_source=fit['joint_source'],
        stereo_measurement_valid=fit['stereo_measurement_valid'],
        stereo_points_camera_m=fit['stereo_points_camera_m'],stereo_sigma_z_m=fit['stereo_sigma_z_m'],
        recorded_rgbd_depth_used=np.asarray(False))
    variants=[]
    for label in ('raw','smoothed'):
        variants.append(legacy.export_robot(center_stage,target,ep,records,label,fixed_tool,geometry))
        stem=target/f'robot_nn_v5_{label}'
        data=load(stem.with_suffix('.npz'));meta=json.loads(str(data['metadata_json']))
        meta.update(processing_script_sha256=sha(__file__),default_stage='raw',
            execution_note=f'Already base-frame flange targets. Explicitly load robot_nn_v5_{label}; do not repeat camera/tool transforms.',
            additional_smoothing=label=='smoothed',camera_serial=serial,
            source_sha256={str((center_destination/p.name).resolve()):sha(p) for p in (
                local/f'grasp_center_base_nn_v5_{label}.npz',
                local/f'grasp_center_camera_nn_v5_{label}.npz',local/'gripper_signals.csv')},
            source_position_count_scope='Input stereo support categories; all joints also constrained by sequence kinematics')
        data['metadata_json']=np.asarray(json.dumps(meta,ensure_ascii=False,allow_nan=False))
        np.savez_compressed(stem.with_suffix('.npz'),**data)
        doc=json.loads(stem.with_suffix('.json').read_text());doc['metadata']=meta
        write_json(stem.with_suffix('.json'),doc)
    check=independent_audit(batch,name,target,records,fixed_tool)
    write_json(target/'robot_export_independent_audit.json',check)
    for p in local.iterdir(): legacy.copy(p,target/'source_grasp_center'/p.name)
    for filename in ('metadata.json','frames.jsonl'):
        legacy.copy(ep/filename,target/'capture_metadata'/filename)
    legacy.copy(batch/'source_audits'/(name+'.json'),target/'provenance/source_audit.json')
    for filename in ('nn_v5_stereo_fit.npz','stereo_observations.npz','frame_quality.csv','fit_report.json'):
        if (source_dir/filename).exists(): legacy.copy(source_dir/filename,target/'model_outputs'/filename)
    for p,digest in source_hashes.items(): assert sha(p)==digest, 'Source changed while exporting: '+p
    output_files={p.relative_to(target).as_posix():sha(p) for p in target.rglob('*') if p.is_file()}
    result=dict(status='complete',number=number,episode=name,directory=destination.name,frames=len(records),
        source_signature=signature,source_sha256=source_hashes,output_files=output_files,
        variants=variants,independent_audit=check,completed_utc=now(),robot_commands_sent=False)
    write_json(target/'export_complete.json',result)
    if destination.exists():
        raise FileExistsError('Incomplete published directory requires inspection: '+name)
    center_destination.parent.mkdir(parents=True,exist_ok=True)
    if center_destination.exists():
        # A prior interruption can occur between the two atomic renames.
        # Reuse those centers only when all bytes match the regenerated stage.
        assert {p.name:sha(p) for p in center_destination.iterdir() if p.is_file()}=={
            p.name:sha(p) for p in local.iterdir() if p.is_file()}, 'Interrupted centers differ: '+name
        shutil.rmtree(local)
    else:
        local.replace(center_destination)
    target.replace(destination)
    shutil.rmtree(stage)
    return result,True


def publish(batch,names,completed,errors,total_frames):
    release=batch/'replay_upload/nn_v5';centers=batch/'nn_v5_robot'
    rows=sorted(completed.values(),key=lambda r:r['number'])
    status=dict(status='complete' if len(rows)==len(names) and not errors else 'running',
        requested_episodes=len(names),requested_frames=total_frames,
        completed_episodes=len(rows),completed_frames=sum(r['frames'] for r in rows),
        failed_episodes=len(errors),errors=errors,updated_utc=now(),robot_commands_sent=False)
    atomic_json(centers/'robot_export_status.json',status)
    report=dict(status,version='nn_v5',default_stage='raw',episodes=rows,
        position_definition=POSITION,orientation_definition=ORIENTATION,
        tool_mapping_mode='fixed_open_nominal_URDF',gripper_state='0=open,1=closed; SDK850=open,0=closed',
        no_switch_pose_lock=True,no_binary_tool_compensation=True)
    atomic_json(centers/'processing_report.json',report)
    atomic_json(release/'processing_report.json',report)
    files={p.relative_to(release).as_posix():dict(bytes=p.stat().st_size,sha256=sha(p))
           for p in release.rglob('*') if p.is_file() and '.staging' not in p.parts and p.name not in ('manifest.json','SHA256SUMS.txt')}
    atomic_json(release/'manifest.json',dict(schema_version=2,release='nn_v5',version='nn_v5',
        data_batch=batch.name,trajectory_count=len(rows),frames=sum(r['frames'] for r in rows),
        requested_trajectory_count=len(names),requested_frames=total_frames,
        status=status['status'],hand='left',coordinate_frame='robot_base',target_reference='xArm7 link_eef flange',
        default_stage='raw',source_fps=15,orientation_source='HumanEgo MidpointFrameBuilder',
        position_source=POSITION,tool_mapping_mode='fixed_open_nominal_URDF',gripper_changes_pose=False,
        trajectories=[{k:r[k] for k in ('number','episode','directory','frames')} for r in rows],files=files))
    paths=sorted(p for p in release.rglob('*') if p.is_file() and '.staging' not in p.parts and p.name!='SHA256SUMS.txt')
    (release/'SHA256SUMS.txt').write_text(''.join(f'{sha(p)}  {p.relative_to(release).as_posix()}\n' for p in paths))
    return status


def initialize_release(batch,calibration,confirmation):
    release=batch/'replay_upload/nn_v5'; release.mkdir(parents=True,exist_ok=True)
    for path,dst in [(calibration,'calibration/extrinsics_zed.yaml'),
        (batch/'camera_calibration_confirmation.json','calibration/user_confirmation.json'),
        (legacy.GEOMETRY,'calibration/tool_geometry_source.json'),
        (batch/'nn_v5/hand_calibration.json','calibration/hand_calibration.json')]:
        if path.exists(): legacy.copy(path,release/dst)
    for name in ('export_grasp_nn_v5_robot_batch.py','export_nn_v5_robot.py','export_nn_v1.py',
        'extract_oct22_n_v5.py','extract_oct22_n_v3_n_v4.py','make_continuous_gripper_trajectories.py',
        'prepare_oct19_robot_trajectories.py','package_oct22_n_v3_n_v4_replay.py','convert_wilor_to_robot_actions.py','hand_selection.py'):
        legacy.copy(ROOT/'scripts'/name,release/'processing_code/scripts'/name)
    legacy.copy(ROOT/'preprocess/AriaHandsTypes.py',release/'processing_code/preprocess/AriaHandsTypes.py')
    loader=legacy.LOADER.replace('smoothed=True','smoothed=False').replace(
        "raise ValueError('number must be 1 or 2')","raise ValueError('number is not present in this release')").replace(
        "row = manifest['trajectories'][number-1]","row = next((r for r in manifest['trajectories'] if r['number'] == number), None)\n    if row is None: raise ValueError('This trajectory is not exported yet')").replace(
        "not 1 <= number <= len(manifest['trajectories'])","not 1 <= number <= manifest.get('requested_trajectory_count', len(manifest['trajectories']))").replace(
        "parser.add_argument('--raw', action='store_true')","parser.add_argument('--raw', action='store_true', help='Raw nn_v5 fit is the default')\n    parser.add_argument('--smoothed', action='store_true')").replace(
        "parser.add_argument('--number', type=int, choices=[1,2])","parser.add_argument('--number', type=int)").replace(
        "for number in ([args.number] if args.number else [1,2]):","manifest = json.loads((ROOT/'manifest.json').read_text())\n    for number in ([args.number] if args.number else [r['number'] for r in manifest['trajectories']]):").replace(
        'smoothed=not args.raw','smoothed=args.smoothed').replace("'raw' if args.raw else 'smoothed'","'smoothed' if args.smoothed else 'raw'")
    (release/'read_trajectories.py').write_text(loader)
    (release/'README.md').write_text('''# nn_v5 全序列机器人法兰轨迹（增量发布）

每段通过源 SHA256 审计、完整双目拟合及相机轨迹导出后，单独校验并原子发布。
编号来自远程源清单的 episode 字典序，不随完成顺序变化。manifest.json 显示已完成和总量。

raw 对应已保存 nn_v5 双目/固定骨长/整段时序优化骨架，导出不再平滑。
smoothed 沿用相机轨迹的额外 100 ms 高斯 XYZ 和 SO(3) 平均；导出不重复平滑。
位置为两指尖中点；姿态为原 HumanEgo 腕部、拇指 MCP、食指 MCP 几何定义。
夹爪保留原始 0/1，0 开、1 关，SDK850 开、SDK0 关；不锁帧或复制开合前后位姿。

输出已是机器人 base 下 xArm link_eef 法兰：
T_base_flange = T_base_zed @ T_camera_grasp @ inverse(T_flange_pinch_open)。
沿用用户明确确认的 10 月 22 日相机外参（见 calibration/user_confirmation.json）。
所有帧采用固定打开状态名义 URDF 工具矩阵，约 162.14 mm，包含安装旋转；并非实测 TCP。
不要再次应用相机外参或工具补偿。普通 NPZ/CSV XYZ 米、RPY 弧度、四元数 xyzw；
*_xarm_mm_rad.csv XYZ 毫米，RPY 展开弧度。

只读检查：python read_trajectories.py；可选 --number 编号、--smoothed。
load_trajectory(number=1, smoothed=False) 默认 raw。缺少的编号表示尚未完成，禁止按目录顺序错配。
逐点双目支持/几何推断标签见 model_outputs 和 source_grasp_center；
legacy depth_anchor_count_raw 字段本版为接受的双目关节数，不表示 RGB-D 深度像素。
本导出仅离线生成和审计，不执行机器人、IK、碰撞检查或远程上传。
''')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-root',type=Path,default=ROOT/'our_data/policy_data')
    parser.add_argument('--watch',action='store_true')
    parser.add_argument('--poll-seconds',type=float,default=20)
    args=parser.parse_args();batch=args.data_root.resolve()
    centers=batch/'nn_v5_robot';centers.mkdir(parents=True,exist_ok=True)
    lock=(centers/'export.lock').open('w');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    confirmation=json.loads((batch/'camera_calibration_confirmation.json').read_text())
    assert confirmation['status']=='confirmed' and confirmation['camera_unchanged'] and confirmation['user_confirmed']
    calibration=Path(confirmation['calibration_path']);assert sha(calibration)==confirmation['calibration_sha256']
    base_camera=checked_transform(np.asarray(yaml.safe_load(calibration.read_text())['T_base_zed'],float))
    tools,geometry=load_geometry();tool=checked_transform(tools[0])
    legacy.VERSION='nn_v5';legacy.POSITION=POSITION
    remote=json.loads((batch/'remote_transfer_manifest.json').read_text())
    grouped={}
    for row in remote['files']:grouped.setdefault(Path(row['path']).parts[0],[]).append(row)
    names=sorted(n for n in grouped if n.startswith('episode_'))
    total_frames=sum(sum(Path(r['path']).parent.name=='frames' and r['path'].endswith('.npz') for r in grouped[n]) for n in names)
    initialize_release(batch,calibration,confirmation)
    completed={};errors={};last_progress=None
    while True:
        upstream=json.loads((batch/'batch_status.json').read_text())
        changed=False
        for number,name in enumerate(names,1):
            if name in completed or upstream['episodes'][name]['stage']!='completed':continue
            try:
                row,new=export_episode(batch,number,name,grouped[name],base_camera,calibration,confirmation,tool,geometry)
                completed[name]=row;errors.pop(name,None);changed=True
                print(json.dumps(dict(exported=name,number=number,frames=row['frames'],new=new),ensure_ascii=False),flush=True)
            except Exception as error:
                errors[name]=repr(error)
                traceback.print_exc()
        status=publish(batch,names,completed,errors,total_frames)
        progress=(status['completed_episodes'],status['completed_frames'],len(errors))
        if progress!=last_progress:
            print(json.dumps(status,ensure_ascii=False),flush=True);last_progress=progress
        if len(completed)==len(names):
            return 0
        if not args.watch:return 1 if errors else 0
        time.sleep(min(max(args.poll_seconds,1),60))


if __name__=='__main__':raise SystemExit(main())
