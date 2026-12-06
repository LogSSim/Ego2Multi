#!/usr/bin/env python3
"""Export camera-frame multi-anchor translations with saved WiLoR orientation."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from export_midpoint_depth_trajectories import load, plain, pose_encodings, sha256, write_json

ROOT = Path(__file__).resolve().parents[1]


def export(path, source, output, stage):
    meta = json.loads(str(source['metadata_json']))
    field = 'multi_xyz_m' if stage == 'raw' else 'multi_xyz_smoothed_m'
    xyz = source[field].copy()
    r = source['orientation_matrix'].copy()
    opening = source['gripper_open_fraction'].copy()
    closure = source['gripper_closure_fraction'].copy()
    pv, rv, av = (source[k].copy() for k in ('multi_valid','rotation_valid','aperture_valid'))
    valid = pv & rv
    action_valid = valid & av
    n = len(pv)
    assert np.isfinite(xyz[pv]).all() and np.isnan(xyz[~pv]).all()
    assert np.isfinite(r[rv]).all()
    assert np.all((opening[av]>=0)&(opening[av]<=1))
    np.testing.assert_array_equal(closure,1-opening)
    transform,q,rpy,unwrapped=pose_encodings(xyz,r,valid,source['time_s'],float(meta['max_gap_s']))
    a7=np.full((n,7),np.nan)
    a10=np.full((n,10),np.nan)
    a7[action_valid]=np.c_[xyz[action_valid],unwrapped[action_valid],closure[action_valid]]
    a10[action_valid]=np.c_[xyz[action_valid],r[action_valid,:,:2].reshape(-1,6),closure[action_valid]]
    reasons=[]
    for i in range(n):
        row=[]
        if not pv[i]: row.append(str(source['multi_status'][i]))
        if not rv[i]: row.append('invalid_wilor_rotation')
        if not av[i]: row.append('invalid_wilor_aperture')
        reasons.append(';'.join(row))
    metadata=dict(schema_version=1,episode=path.parent.name,variant='multi_'+stage,
        source_file=str(path.relative_to(ROOT)),source_sha256=sha256(path),
        source_position_field=field,
        position_definition='Robust multi-palm-anchor depth translation applied to the mean of WiLoR thumb/index 3D tips',
        geometry_policy='One rigid translation for all model joints; original rotation, scale, shape and continuous opening retained',
        common_orientation_opening_file=meta['common_orientation_opening_file'],
        common_orientation_opening_sha256=meta['common_orientation_opening_sha256'],
        coordinates='ZED-left optical camera: X right, Y down, Z forward',translation_unit='m',angle_unit='rad',
        transform_convention='T_camera_gripper maps gripper column vectors into camera coordinates',
        quaternion_order='xyzw; continuous signs within valid segments',
        rpy_convention='extrinsic xyz; R=Rz(yaw) @ Ry(pitch) @ Rx(roll), radians',
        gripper_open_convention='0=closed, 1=open; dataset-relative continuous geometric proxy',
        gripper_closure_convention='1-open; 0=open, 1=closed; last action component',
        position_smoothing='none' if stage=='raw' else 'Reuse saved offline Gaussian XYZ; no second filtering',
        sigma_s=0. if stage=='raw' else float(meta['sigma_s']),
        support_s=0. if stage=='raw' else float(meta['support_s']),max_gap_s=float(meta['max_gap_s']),
        rotation_and_aperture_filtering=False,interpolation_or_fallback=False,
        validity='valid=position_valid&rotation_valid; action_valid=valid&aperture_valid; retain all source frames',
        invalid_policy='Entire invalid transforms/quaternions/RPY/actions are NaN; independent components retained',
        serialization='JSON NaN as null and nanosecond timestamps as decimal strings; CSV NaN blank',
        robot_base_calibrated=False,physical_gripper_range_calibrated=False,actual_robot_commands_sent=False,
        limitation='Anchor consensus measures numerical support, not hand identity or accuracy; visible-surface depths differ from skeletal joint centers and consistent background samples remain possible',
        action7_order=['x','y','z','roll_unwrapped','pitch_unwrapped','yaw_unwrapped','closure'],
        action10_order=['x','y','z','R00','R01','R10','R11','R20','R21','closure'])
    data={k:source[k].copy() for k in ('frame_index','timestamp_unix_ns','zed_image_timestamp_ns','time_s','camera_matrix')}
    data.update(position_camera_m=xyz,rotation_matrix=r,T_camera_gripper=transform,
        quaternion_xyzw=q,rpy_xyz_rad=rpy,rpy_xyz_unwrapped_rad=unwrapped,
        gripper_open_fraction=opening,gripper_closure_fraction=closure,
        position_valid=pv,rotation_valid=rv,aperture_valid=av,valid=valid,action_valid=action_valid,
        invalid_reason=np.asarray(reasons),action_camera_xyz_rpy_closure=a7,action_camera_10d_closure=a10,
        camera_name=np.asarray('zed_left'),hand=np.asarray('right'),robot_base_calibrated=np.asarray(False),
        metadata_json=np.asarray(json.dumps(metadata,ensure_ascii=False)))
    for k in ('multi_status','multi_translation_m','multi_inlier_count','multi_mcp_inlier_count',
        'multi_support_score','anchor_inlier','anchor_residual_m','anchor_depth_valid',
        'anchor_joint_ids_sapiens','anchor_joint_ids_wilor'):
        if k in source: data['raw_'+k]=source[k].copy()
    stem=output/('multi_'+stage)
    np.savez_compressed(stem.with_suffix('.npz'),**data)
    columns=['frame_index','timestamp_unix_ns','zed_image_timestamp_ns','time_s',
        'position_valid','rotation_valid','aperture_valid','valid','action_valid','x_m','y_m','z_m',
        'qx','qy','qz','qw','roll_rad','pitch_rad','yaw_rad',
        'roll_unwrapped_rad','pitch_unwrapped_rad','yaw_unwrapped_rad',
        'gripper_open_fraction','gripper_closure_fraction','invalid_reason']
    rows=[]
    with stem.with_suffix('.csv').open('w',newline='') as f:
        writer=csv.writer(f);writer.writerow(columns)
        for i in range(n):
            row=plain([source['frame_index'][i],source['timestamp_unix_ns'][i],source['zed_image_timestamp_ns'][i],
                source['time_s'][i],pv[i],rv[i],av[i],valid[i],action_valid[i],*xyz[i],*q[i],*rpy[i],
                *unwrapped[i],opening[i],closure[i],reasons[i]])
            writer.writerow(row)
            record=dict(zip(columns,row))
            for k in ('timestamp_unix_ns','zed_image_timestamp_ns'): record[k]=str(int(source[k][i]))
            record['T_camera_gripper']=plain(transform[i])
            record['action_camera_xyz_rpy_closure']=plain(a7[i])
            record['action_camera_10d_closure']=plain(a10[i])
            rows.append(record)
    write_json(stem.with_suffix('.json'),dict(metadata=metadata,frames=rows))
    return dict(variant=stem.name,frames=n,valid_actions=int(action_valid.sum()),
        invalid_frame_indices=source['frame_index'][~action_valid],
        output_sha256={ext:sha256(stem.with_suffix(ext)) for ext in ('.npz','.csv','.json')})


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input-root',type=Path,default=ROOT/'new_data/palm_anchor_fusion')
    parser.add_argument('--output-root',type=Path,default=ROOT/'new_data/palm_anchor_trajectories')
    args=parser.parse_args()
    qa=json.loads((args.input_root/'independent_qa.json').read_text())
    assert qa['status']=='passed'
    assert args.input_root.resolve()!=args.output_root.resolve()
    episodes=[]
    for path in sorted(args.input_root.glob('episode_*/palm_anchor_fusion.npz')):
        check=next(ep for ep in qa['episodes'] if ep['episode']==path.parent.name)
        assert sha256(path)==check['output_sha256']
        source=load(path)
        assert str(source['camera_name'])=='zed_left' and not bool(source['robot_base_calibrated'])
        output=args.output_root/path.parent.name;output.mkdir(parents=True,exist_ok=True)
        variants=[export(path,source,output,stage) for stage in ('raw','xyz_smoothed')]
        assert sha256(path)==check['output_sha256']
        episodes.append(dict(episode=path.parent.name,frames=len(source['frame_index']),variants=variants))
    assert episodes
    summary=dict(episodes=episodes,unique_frames=sum(ep['frames'] for ep in episodes),
        valid_actions_by_variant={name:sum(next(r for r in ep['variants'] if r['variant']==name)['valid_actions'] for ep in episodes)
            for name in ('multi_raw','multi_xyz_smoothed')},
        robot_base_calibrated=False,actual_robot_commands_sent=False)
    write_json(args.output_root/'summary.json',summary)
    (args.output_root/'README.md').write_text('''# 掌部多点深度＋WiLoR相对几何：轨迹点

每段multi_raw、multi_xyz_smoothed两套NPZ/CSV/JSON，共三段六套。
位置为多点掌部深度估计的共同平移＋WiLoR两个指尖的3D中点，
模型关节索引映射和深度/一致性筛选策略详见palm_anchor_fusion的README。
R、形状、尺度和连续夹爪开合保留原WiLoR值。
xyz_smoothed仅位置用σ100ms、前后300ms的离线高斯窗口，不跨缺失/>200ms间隔。

XYZ为ZED左目光学相机系（X右/Y下/Z前），米；RPY外旋xyz弧度；四元数xyzw。
T_camera_gripper变换虚拟夹爪坐标到相机系，尚未进行机器人基座/TCP标定。
开口0闭合/1张开，closure反向，比例尚未标定真实夹爪量程。
valid为位置与朝向有效，action_valid还要求开合有效；保留所有帧，
无效整个位姿/完整动作NaN，CSV空值、JSON null，纳秒时间戳JSON字符串。
7D=[x,y,z,roll_unwrapped,pitch_unwrapped,yaw_unwrapped,closure]；
10D=[x,y,z,R00,R01,R10,R11,R20,R21,closure]。

掌部一致性只描述深度与模型平移的数值支持，不能保证采到手部；
表面深度与骨架中心不同，遮挡时也可能共同采到背景。没有3D真值。
复现：python3 scripts/export_palm_anchor_trajectories.py
''')
    print(json.dumps(plain(dict(unique_frames=summary['unique_frames'],valid_actions_by_variant=summary['valid_actions_by_variant'])),indent=2))


if __name__=='__main__': main()
