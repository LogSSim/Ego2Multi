#!/usr/bin/env python3
"""Export WiLoR poses at the mean of two independently backprojected tips.

Reads the independently checked offline experiment. No inference, additional
filtering, interpolation, base-frame calibration or hardware calls are made.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from export_midpoint_depth_trajectories import (
    load, plain, pose_encodings, sha256, validate_source, write_json,
)

ROOT = Path(__file__).resolve().parents[1]
VARIANTS = ('center_raw', 'center_xyz_smoothed', 'patch_raw', 'patch_xyz_smoothed')


def export_variant(path, source, output, method, stage):
    meta = json.loads(str(source['metadata_json']))
    name = f'{method}_{stage}'
    field = f'{method}_xyz_m' if stage == 'raw' else f'{method}_xyz_smoothed_m'
    xyz = source[field].copy()
    rotation = source['orientation_matrix'].copy()
    opened = source['gripper_open_fraction'].copy()
    closure = source['gripper_closure_fraction'].copy()
    time = source['time_s']
    pv = source[f'{method}_valid'].copy()
    rv = source['rotation_valid'].copy()
    av = source['aperture_valid'].copy()
    valid = pv & rv
    action_valid = valid & av
    transform, quat, rpy, unwrapped = pose_encodings(xyz, rotation, valid, time, float(meta['max_gap_s']))
    n = len(time)
    action7 = np.full((n, 7), np.nan)
    action10 = np.full((n, 10), np.nan)
    action7[action_valid] = np.c_[xyz[action_valid], unwrapped[action_valid], closure[action_valid]]
    action10[action_valid] = np.c_[xyz[action_valid], rotation[action_valid, :, :2].reshape(-1, 6), closure[action_valid]]
    reasons = []
    for i in range(n):
        values = []
        for finger in ('thumb', 'index'):
            if not bool(source[f'{method}_{finger}_valid'][i]):
                values.append(f'{finger}:{source[f"{method}_{finger}_status"][i]}')
        if not rv[i]:
            values.append('invalid_wilor_rotation')
        if not av[i]:
            values.append('invalid_wilor_aperture')
        reasons.append(';'.join(values))
    metadata = dict(
        schema_version=1, episode=path.parent.name, variant=name,
        source_file=str(path.relative_to(ROOT)), source_sha256=sha256(path),
        position_source_field=field,
        position_definition='Independently backproject Sapiens2 standard21 thumb[4] and index[8] pixels using each optical-Z; XYZ=(P_thumb+P_index)/2',
        sampling_policy=meta[f'{method}_policy'],
        rotation_source='WiLoR raw virtual gripper frame constructed from 3D hand joints',
        aperture_source='Unchanged WiLoR raw continuous opening from geometric pinch ratio',
        common_orientation_opening_file=meta['common_orientation_opening_file'],
        common_orientation_opening_sha256=meta['common_orientation_opening_sha256'],
        coordinates='ZED-left optical camera: X right, Y down, Z forward',
        translation_unit='m', angle_unit='rad', camera_name='zed_left', hand='right',
        transform_convention='T_camera_gripper maps gripper column vectors into camera coordinates',
        quaternion_order='xyzw; signs continuous within valid segments',
        rpy_convention='extrinsic xyz radians; R=Rz(yaw) @ Ry(pitch) @ Rx(roll)',
        gripper_open_fraction_convention='0=closed, 1=open; dataset-relative geometric proxy',
        gripper_closure_fraction_convention='1-open_fraction; 0=open, 1=closed',
        physical_gripper_range_calibrated=False, robot_base_calibrated=False,
        actual_robot_commands_sent=False,
        position_smoothing=('none' if stage == 'raw' else 'reuse saved offline Gaussian XYZ'),
        sigma_s=0. if stage == 'raw' else float(meta['sigma_s']),
        support_s=0. if stage == 'raw' else float(meta['support_s']), max_gap_s=float(meta['max_gap_s']),
        rotation_and_opening_filter='none; identical source R and opening in all variants',
        export_filtering_or_resampling=False,
        validity='valid=position_valid&rotation_valid; action_valid=valid&aperture_valid',
        missing_policy='No fallback or interpolation; invalid full poses/actions NaN; retain independent components and every frame',
        serialization='CSV blank and JSON null for NaN; JSON nanosecond timestamps decimal strings',
        action7_order=['x','y','z','roll_unwrapped','pitch_unwrapped','yaw_unwrapped','closure'],
        action10_order=['x','y','z','R00','R01','R10','R11','R20','R21','closure'],
        limitation='Each sampled depth may still belong to a background or occluding surface; numerical validity is not anatomical accuracy. No 3D ground truth.',
    )
    data = {k: source[k].copy() for k in ('frame_index', 'timestamp_unix_ns', 'zed_image_timestamp_ns', 'time_s', 'camera_matrix')}
    data.update(position_camera_m=xyz, rotation_matrix=rotation, T_camera_gripper=transform,
        quaternion_xyzw=quat, rpy_xyz_rad=rpy, rpy_xyz_unwrapped_rad=unwrapped,
        gripper_open_fraction=opened, gripper_closure_fraction=closure,
        position_valid=pv, rotation_valid=rv, aperture_valid=av, valid=valid, action_valid=action_valid,
        invalid_reason=np.asarray(reasons), action_camera_xyz_rpy_closure=action7,
        action_camera_10d_closure=action10, camera_name=np.asarray('zed_left'),
        hand=np.asarray('right'), robot_base_calibrated=np.asarray(False),
        metadata_json=np.asarray(json.dumps(metadata, ensure_ascii=False)))
    for finger in ('thumb', 'index'):
        for key in ('xyz_m', 'depth_m', 'valid', 'status'):
            data[f'raw_{finger}_{key}'] = source[f'{method}_{finger}_{key}'].copy()
        data[f'uv_{finger}_px'] = source[f'uv_{finger}_px'].copy()
    stem = output / name
    np.savez_compressed(stem.with_suffix('.npz'), **data)
    columns = ['frame_index','timestamp_unix_ns','zed_image_timestamp_ns','time_s',
        'position_valid','rotation_valid','aperture_valid','valid','action_valid','x_m','y_m','z_m',
        'qx','qy','qz','qw','roll_rad','pitch_rad','yaw_rad',
        'roll_unwrapped_rad','pitch_unwrapped_rad','yaw_unwrapped_rad',
        'gripper_open_fraction','gripper_closure_fraction','invalid_reason']
    records = []
    with stem.with_suffix('.csv').open('w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(columns)
        for i in range(n):
            row = plain([source['frame_index'][i], source['timestamp_unix_ns'][i], source['zed_image_timestamp_ns'][i],
                time[i], pv[i], rv[i], av[i], valid[i], action_valid[i], *xyz[i], *quat[i], *rpy[i],
                *unwrapped[i], opened[i], closure[i], reasons[i]])
            writer.writerow(row)
            record = dict(zip(columns, row))
            for key in ('timestamp_unix_ns','zed_image_timestamp_ns'):
                record[key] = str(int(source[key][i]))
            record['T_camera_gripper'] = plain(transform[i])
            record['action_camera_xyz_rpy_closure'] = plain(action7[i])
            record['action_camera_10d_closure'] = plain(action10[i])
            records.append(record)
    write_json(stem.with_suffix('.json'), dict(metadata=metadata, frames=records))
    return dict(variant=name, frames=n, valid_actions=int(action_valid.sum()),
        invalid_frame_indices=source['frame_index'][~action_valid],
        output_sha256={ext: sha256(stem.with_suffix(ext)) for ext in ('.npz','.csv','.json')})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input-root',type=Path,default=ROOT/'new_data/fingertip_3d_midpoint')
    parser.add_argument('--output-root',type=Path,default=ROOT/'new_data/fingertip_3d_midpoint_trajectories')
    args = parser.parse_args()
    qa = json.loads((args.input_root/'independent_qa.json').read_text())
    if qa['status'] != 'passed':
        raise ValueError('Independent source QA must pass')
    if args.input_root.resolve() == args.output_root.resolve():
        raise ValueError('Use separate output directory')
    episodes=[]
    paths=sorted(args.input_root.glob('episode_*/fingertip_3d_midpoint.npz'))
    if not paths:
        raise ValueError('No fingertip 3D midpoint inputs')
    for path in paths:
        check=next(ep for ep in qa['episodes'] if ep['episode']==path.parent.name)
        if sha256(path)!=check['output_sha256']:
            raise ValueError('Source changed since QA: '+str(path))
        source=load(path)
        validate_source(source)
        output=args.output_root/path.parent.name
        output.mkdir(parents=True,exist_ok=True)
        variants=[export_variant(path,source,output,method,stage)
            for method in ('center','patch') for stage in ('raw','xyz_smoothed')]
        if sha256(path)!=check['output_sha256']:
            raise ValueError('Source changed during export')
        episodes.append(dict(episode=path.parent.name,frames=len(source['frame_index']),variants=variants))
    totals={v:sum(next(r for r in ep['variants'] if r['variant']==v)['valid_actions'] for ep in episodes) for v in VARIANTS}
    summary=dict(episodes=episodes,unique_frames=sum(ep['frames'] for ep in episodes),
        valid_actions_by_variant=totals,robot_base_calibrated=False,actual_robot_commands_sent=False)
    write_json(args.output_root/'summary.json',summary)
    text='''# 两指分别反投影后求3D中点：轨迹点

每段四套NPZ/CSV/JSON：center_raw、center_xyz_smoothed、patch_raw、patch_xyz_smoothed。
center为每个指尖各取单像素深度，patch为每个指尖各取7×7质量筛选后的中位数深度。
每个指尖P=Z K^-1[u,v,1]，位置=(P_thumb+P_index)/2；没有在指间中点采深度。
两个指尖都数值有效才能输出位置，缺失保持NaN，无回退、填补或删帧。

姿态与连续开合保留WiLoR原值；xyz_smoothed仅复用离线XYZ高斯平滑σ100ms、前后300ms，
不跨缺失或超过200ms的时间间隔，使用未来帧。开口0闭合/1张开，closure方向相反，
该比例没有实际夹爪量程标定。

XYZ为ZED左目光学相机系，米；RPY为外旋xyz弧度；四元数xyzw。
T_camera_gripper把虚拟夹爪坐标变换到相机坐标。尚未提供机器人基座/TCP标定。
valid=position_valid&rotation_valid，action_valid再要求aperture_valid；
无效整个位姿、四元数/RPY及完整7D/10D动作保持NaN，各组件可独立保留。
7D=[x,y,z,roll_unwrapped,pitch_unwrapped,yaw_unwrapped,closure]；
10D=[x,y,z,R00,R01,R10,R11,R20,R21,closure]。
CSV缺失为空，JSON缺失null、纳秒时间戳为字符串。

深度在指尖边缘或遮挡处仍可能采到背景或物体表面；数值有效不代表骨架点准确。
当前对照没有3D真值，不能据轨迹更平滑或离融合位置更近声称更准确。
source summary记录每套有效数、缺失帧与文件哈希；independent_export_qa.json记录独立导出核验。

复现：python3 scripts/export_fingertip_3d_midpoint_trajectories.py
'''
    (args.output_root/'README.md').write_text(text)
    print(json.dumps(plain(dict(unique_frames=summary['unique_frames'], valid_actions_by_variant=totals)),ensure_ascii=False,indent=2))


if __name__=='__main__':
    main()
