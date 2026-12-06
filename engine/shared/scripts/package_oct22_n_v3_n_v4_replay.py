#!/usr/bin/env python3
"""Export Oct22 n_v3/n_v4 in the previous flange replay file format."""
from __future__ import annotations

import csv
from datetime import datetime, timezone
import json
from pathlib import Path
import shutil
import zipfile

import numpy as np

from prepare_oct19_robot_trajectories import (
    checked_transform, encodings, load_geometry, plain, pose_steps, sha, write_json,
)

REPO = Path(__file__).resolve().parents[1]
BATCH = REPO / 'our_data/20261022'
WORK = BATCH / 'replay_upload'
EPISODES = (
    'episode_20261022_114108_396046_9dc3d2',
    'episode_20261022_114120_292045_c032b4',
)
ROBOT_COLUMNS = [
    'frame_index', 'zed_image_timestamp_ns', 'time_s', 'valid', 'grasp_valid',
    'grasp_state', 'gripper_open_fraction', 'gripper_closure_fraction',
    'gripper_sdk_position', 'position_source', 'invalid_reason', 'gripper_switch',
    'pose_held_for_gripper_switch', 'pose_hold_source_index',
    'pose_replaced_with_next_frame', 'pose_source_side',
    'x_m', 'y_m', 'z_m', 'qx', 'qy', 'qz', 'qw',
    'roll_rad', 'pitch_rad', 'yaw_rad', 'roll_unwrapped_rad',
    'pitch_unwrapped_rad', 'yaw_unwrapped_rad', 'translation_step_mm', 'rotation_step_deg',
]
XARM_COLUMNS = [
    'frame_index', 'time_s', 'valid', 'x_mm', 'y_mm', 'z_mm',
    'roll_rad', 'pitch_rad', 'yaw_rad', 'grasp_state', 'gripper_sdk_position',
]


def load(path):
    with np.load(path, allow_pickle=False) as z:
        return {key: z[key].copy() for key in z.files}


def copy(source, target):
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, target)


def export_variant(version, stage, episode, target, fixed_tool, geometry):
    source_dir = BATCH / version / 'episodes' / episode
    base_path = source_dir / f'grasp_center_base_{version}_{stage}.npz'
    camera_path = source_dir / f'grasp_center_camera_{version}_{stage}.npz'
    base, camera = load(base_path), load(camera_path)
    source_digests = {str(p): sha(p) for p in (base_path, camera_path, source_dir/'gripper_signals.csv')}
    signals = list(csv.DictReader((source_dir/'gripper_signals.csv').open()))
    records_path = BATCH / 'policy_data' / episode / 'frames.jsonl'
    records = [json.loads(line) for line in records_path.read_text().splitlines() if line.strip()]
    ids, time = base['frame_index'], base['time_s']
    n = len(ids)
    assert len(signals) == len(records) == n
    np.testing.assert_array_equal(ids, [int(r['frame_index']) for r in signals])
    np.testing.assert_array_equal(ids, [r['index'] for r in records])
    for src in (camera, base):
        np.testing.assert_array_equal(src['pose_source_index'], np.arange(n))
        assert not src['gripper_pose_replaced'].any()
        np.testing.assert_array_equal(src['zed_image_timestamp_ns'], [int(r['zed_image_timestamp_ns']) for r in signals])
        np.testing.assert_array_equal(src['zed_image_timestamp_ns'], [r['zed']['image_timestamp_ns'] for r in records])
    assert np.all(np.diff(time) > 0)
    grasp = np.asarray([int(r['grasp_state']) for r in signals], np.int64)
    grasp_valid = np.asarray([r['grasp_valid'] == 'True' for r in signals], bool)
    pose_valid = base['pose_valid'].astype(bool)
    valid = pose_valid & grasp_valid
    assert valid.all() and np.isin(grasp, [0, 1]).all()
    tool = np.broadcast_to(fixed_tool, (n, 4, 4)).copy()
    center = checked_transform(base['T_reference_grasp_center'])
    base_camera = checked_transform(base['T_base_camera'])
    camera_pose = checked_transform(camera['T_reference_grasp_center'])
    np.testing.assert_allclose(base_camera @ camera_pose, center, atol=1e-12, rtol=0)
    flange = checked_transform(center @ np.linalg.inv(fixed_tool))
    np.testing.assert_allclose(flange @ fixed_tool, center, atol=1e-12, rtol=0)
    np.testing.assert_allclose(flange[:, :3, 3], center[:, :3, 3] -
                               np.einsum('nij,j->ni', flange[:, :3, :3], fixed_tool[:3, 3]), atol=1e-12, rtol=0)
    quat, rpy, unwrap = encodings(flange, valid, time)
    pair, distance, angle = pose_steps(flange, valid, time)
    pinch_pair, pinch_distance, pinch_angle = pose_steps(center, pose_valid, time)
    switches = np.r_[False, grasp[1:] != grasp[:-1]]
    command = 850 * (1 - grasp)
    np.testing.assert_array_equal(command, [int(r['gripper_sdk_position']) for r in signals])
    source_meta = json.loads(str(base['metadata_json']))
    metadata = dict(
        schema_version=1, episode=episode, variant=f'robot_{version}_{stage}',
        trajectory_version=version, stage=stage, coordinate_frame='robot_base',
        target_reference='xArm7 link_eef flange', operation_hand='left',
        mapping='T_base_flange = T_base_grasp_center @ inverse(T_flange_pinch_open)',
        tool_mapping_mode='fixed_open_nominal_URDF', fixed_tool_state='open',
        fixed_tool_length_m=float(fixed_tool[2, 3]), tool_calibration_measured=False,
        physical_gripper_asset_sha256=geometry['gripper_geometry']['asset_sha256'],
        physical_gripper_geometry_sha256=sha(REPO/'our_data/robot_act_20261014/conversion_report.json'),
        gripper_changes_pose=False, switch_pose_replacement=False,
        binary_state_tool_compensation=False, pose_source_side='current',
        translation_unit='m', angle_unit='rad', quaternion_order='xyzw',
        rpy_convention='scipy lowercase xyz / extrinsic fixed-axis XYZ',
        action7_order='base_flange_xyz_m, unwrapped_rpy_xyz_rad, binary_grasp',
        action10_order='base_flange_xyz_m, R[:, :2].reshape(6) row-major, binary_grasp',
        gripper_convention='0=open,1=closed; SDK850open,0closed',
        source_sha256=source_digests, source_raw_frames_sha256=sha(records_path),
        camera_extrinsics_sha256=source_meta['calibration_sha256'],
        calibration_validation_status=source_meta['calibration_validation_status'],
        source_grasp_center_metadata=source_meta,
        source_position_count_scope='Raw origins before smoothing; position_source_weights track smoothing contributions',
        processing_script_sha256=sha(__file__), additional_smoothing=False,
        old_replay_version_selector_supported=False,
        execution_note='Already robot-base flange targets. Do not apply camera extrinsics or tool compensation again. Read n_v3/n_v4 explicitly; old n_v2/v6 adapters have different semantics.',
        limitation='Fixed open reference is nominal URDF geometry, not measured TCP/contact; physical contact center can change during closure.',
        raw_warning='n_v3 episode 02 raw frame 14 has a 108.460 mm grasp-center jump from fallback to depth; default loader uses smoothed.',
        offline_only=True, new_ik=False, collision_checked=False, robot_commands_sent=False,
    )
    data = {k: base[k].copy() for k in ('frame_index', 'timestamp_unix_ns', 'zed_image_timestamp_ns', 'time_s', 'camera_matrix')}
    data.update(
        zed_host_timestamp_unix_ns=np.asarray([r['zed']['host_unix_ns'] for r in records], np.int64),
        grasp_state=grasp, grasp_valid=grasp_valid, position_source=base['position_source_raw'],
        position_source_raw=base['position_source_raw'], position_source_weight_classes=base['position_source_weight_classes'],
        position_source_weights=base['position_source_weights'], depth_anchor_count_raw=base['depth_anchor_count_raw'],
        invalid_reason=np.full(n, '', dtype='<U1'), gripper_switch=switches,
        pose_held_for_gripper_switch=np.zeros(n, bool), pose_hold_source_index=np.arange(n, dtype=np.int64),
        pose_replaced_with_next_frame=np.zeros(n, bool), gripper_pose_replaced=np.zeros(n, bool),
        pose_source_side=np.full(n, 'current', dtype='<U7'), pose_source_index=np.arange(n, dtype=np.int64),
        source_pose_valid=pose_valid, source_action_valid=valid, valid=valid,
        T_camera_gripper=camera_pose, T_base_zed=base_camera, T_base_virtual_hand=center,
        T_base_flange=flange, T_flange_pinch=tool, T_flange_pinch_open=fixed_tool,
        position_base_m=flange[:, :3, 3], rotation_base_matrix=flange[:, :3, :3],
        quaternion_xyzw=quat, rpy_xyz_rad=rpy, rpy_xyz_unwrapped_rad=unwrap,
        gripper_sdk_position=command, gripper_closure_fraction=grasp.astype(float),
        gripper_open_fraction=(1-grasp).astype(float),
        action_base_xyz_rpy_closure=np.c_[flange[:, :3, 3], unwrap, grasp],
        action_base_10d_closure=np.c_[flange[:, :3, 3], flange[:, :3, :2].reshape(n, 6), grasp],
        step_valid=pair, translation_step_mm=distance, rotation_step_deg=angle,
        pinch_step_valid=pinch_pair, pinch_translation_step_mm=pinch_distance, pinch_rotation_step_deg=pinch_angle,
        camera_name=np.asarray('zed_left'), hand=np.asarray('left'), robot_base_calibrated=np.asarray(True),
        tool_mapping_mode=np.asarray('fixed_open_nominal_URDF'),
        metadata_json=np.asarray(json.dumps(metadata, ensure_ascii=False, allow_nan=False)),
    )
    stem = target/f'robot_{version}_{stage}'
    np.savez_compressed(stem.with_suffix('.npz'), **data)
    rows = []
    with stem.with_suffix('.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=ROBOT_COLUMNS)
        writer.writeheader()
        for i in range(n):
            row = {key: plain(data[key][i]) for key in ROBOT_COLUMNS if key in data}
            row.update(zip(('x_m', 'y_m', 'z_m'), plain(data['position_base_m'][i])))
            row.update(zip(('qx', 'qy', 'qz', 'qw'), plain(quat[i])))
            row.update(zip(('roll_rad', 'pitch_rad', 'yaw_rad'), plain(rpy[i])))
            row.update(zip(('roll_unwrapped_rad', 'pitch_unwrapped_rad', 'yaw_unwrapped_rad'), plain(unwrap[i])))
            writer.writerow(row)
            row['zed_image_timestamp_ns'] = str(int(base['zed_image_timestamp_ns'][i]))
            row.update(T_base_flange=plain(flange[i]), T_base_virtual_hand=plain(center[i]),
                       T_flange_pinch=plain(tool[i]), quaternion_xyzw=plain(quat[i]),
                       rpy_xyz_unwrapped_rad=plain(unwrap[i]))
            rows.append(row)
    write_json(stem.with_suffix('.json'), dict(metadata=metadata, frames=rows))
    with stem.with_name(stem.name+'_xarm_mm_rad.csv').open('w', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(XARM_COLUMNS)
        for i in range(n):
            writer.writerow([int(ids[i]), float(time[i]), bool(valid[i]),
                             *list(flange[i, :3, 3]*1000), *list(unwrap[i]), int(grasp[i]), int(command[i])])
    events = [dict(frame_index=int(ids[i]), source_frame_index=int(ids[i]), time_s=float(time[i]),
                   from_state=int(grasp[i-1]), to_state=int(grasp[i])) for i in np.flatnonzero(switches)]
    summary = dict(episode=episode, version=version, stage=stage, frames=n, valid_frames=int(valid.sum()),
                   switch_frames=[x['frame_index'] for x in events], events=events,
                   max_flange_step_mm=float(np.nanmax(distance)), max_flange_rotation_step_deg=float(np.nanmax(angle)),
                   max_grasp_center_step_mm=float(np.nanmax(pinch_distance)),
                   flange_step_gt50mm=int(np.sum(distance > 50)), flange_angle_gt30deg=int(np.sum(angle > 30)),
                   pose_replaced_frames=0, fixed_tool_transform=True,
                   transform_roundtrip_verified=True, source_files_unchanged=True)
    write_json(stem.with_name(stem.name+'_summary.json'), summary)
    for path, digest in source_digests.items():
        assert sha(path) == digest
    return summary


LOADER = '''#!/usr/bin/env python3
"""Read-only legacy-field loader. This file sends no robot commands."""
from pathlib import Path
import argparse, hashlib, json
import numpy as np

ROOT = Path(__file__).resolve().parent

def load_trajectory(number=1, smoothed=True):
    manifest = json.loads((ROOT/'manifest.json').read_text())
    if type(number) is not int or not 1 <= number <= len(manifest['trajectories']):
        raise ValueError('number must be 1 or 2')
    stage = 'smoothed' if smoothed else 'raw'
    row = manifest['trajectories'][number-1]
    path = ROOT/row['directory']/('robot_'+manifest['version']+'_'+stage+'.npz')
    if hashlib.sha256(path.read_bytes()).hexdigest() != manifest['files'][path.relative_to(ROOT).as_posix()]['sha256']:
        raise ValueError('trajectory SHA-256 mismatch')
    with np.load(path, allow_pickle=False) as z:
        data = {k: z[k].copy() for k in z.files}
    if not data['valid'].all() or not np.isfinite(data['T_base_flange']).all():
        raise ValueError('invalid flange pose')
    if not np.isin(data['grasp_state'], [0,1]).all() or not (np.diff(data['time_s']) > 0).all():
        raise ValueError('invalid gripper or timestamp')
    np.testing.assert_allclose(data['T_base_flange'] @ data['T_flange_pinch'], data['T_base_virtual_hand'], atol=1e-10, rtol=0)
    np.testing.assert_array_equal(data['T_flange_pinch'], np.broadcast_to(data['T_flange_pinch_open'], data['T_flange_pinch'].shape))
    if data['pose_held_for_gripper_switch'].any() or data['pose_replaced_with_next_frame'].any():
        raise ValueError('unexpected pose replacement')
    return data

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--raw', action='store_true')
    parser.add_argument('--number', type=int, choices=[1,2])
    args = parser.parse_args()
    for number in ([args.number] if args.number else [1,2]):
        d = load_trajectory(number, smoothed=not args.raw)
        print(json.dumps(dict(number=number, frames=len(d['frame_index']), valid=int(d['valid'].sum()),
            version=json.loads(str(d['metadata_json']))['trajectory_version'],
            stage='raw' if args.raw else 'smoothed', xyz_unit='m', rpy_unit='rad',
            gripper='0=open,1=closed; SDK850=open,SDK0=closed', fixed_open_tool=True, robot_commands_sent=False)))
'''


def package(version, fixed_tool, geometry):
    out = WORK/version
    if out.exists():
        raise FileExistsError(f'Refusing to replace existing package: {out}')
    out.mkdir(parents=True)
    source_report = json.loads((BATCH/version/'processing_report.json').read_text())
    summaries, rows = [], []
    for number, episode in enumerate(EPISODES, 1):
        target = out/f'trajectory_{number:02d}_{episode}'
        target.mkdir()
        for stage in ('raw', 'smoothed'):
            summary = export_variant(version, stage, episode, target, fixed_tool, geometry)
            summaries.append(summary)
            for frame in ('camera', 'base'):
                for suffix in ('.npz', '.csv', '.json'):
                    name = f'grasp_center_{frame}_{version}_{stage}{suffix}'
                    copy(BATCH/version/'episodes'/episode/name, target/'source_grasp_center'/name)
        for name in ('gripper_signals.csv', 'gripper_events.json', 'raw_position_provenance.npz', 'summary.json'):
            copy(BATCH/version/'episodes'/episode/name, target/'source_grasp_center'/name)
        rows.append(dict(number=number, episode=episode, directory=target.name,
                         frames=summary['frames'], valid_frames=summary['valid_frames'],
                         switch_frames=summary['switch_frames'],
                         smoothed_flange_step_max_mm=summary['max_flange_step_mm'],
                         smoothed_flange_rotation_max_deg=summary['max_flange_rotation_step_deg']))
    copy(BATCH/version/'calibration/extrinsics_zed.yaml', out/'calibration/extrinsics_zed.yaml')
    copy(REPO/'our_data/robot_act_20261014/conversion_report.json', out/'calibration/tool_geometry_source.json')
    copy(BATCH/version/'processing_report.json', out/'source_processing_report.json')
    copy(BATCH/'replay_diagnosis/n_v3_n_v4_validation.json', out/'source_validation.json')
    for path in (Path(__file__), REPO/'scripts/extract_oct22_n_v3_n_v4.py', REPO/'scripts/prepare_oct19_robot_trajectories.py'):
        copy(path, out/'processing_code'/path.name)
    (out/'read_trajectories.py').write_text(LOADER)
    report = dict(status='complete', version=version, episode_count=2, unique_frames=216,
                  created_utc=datetime.now(timezone.utc).isoformat(), fixed_tool_transform=plain(fixed_tool),
                  tool_mapping_mode='fixed_open_nominal_URDF', source_report=source_report,
                  old_robot_file_fields_preserved=True, old_replay_version_selector_supported=False,
                  robot_commands_sent=False, variants=summaries)
    write_json(out/'processing_report.json', report)
    (out/'README.md').write_text(f'''# 20261022 {version} 机器人法兰轨迹

包含两段轨迹（106/110帧）。沿用之前 trajectory_01_* / trajectory_02_* 目录、robot_版本_raw/smoothed 文件命名及 robot NPZ/CSV/JSON 核心字段。
默认读取 smoothed；raw 仅供对照，n_v3 第二段第14帧的原始抓取中心有108.460mm跳变，来自模型回退切回深度支持。

机器人目标：base坐标下xArm7 link_eef法兰；NPZ/普通CSV的XYZ为米，RPY为弧度，四元数xyzw。*_xarm_mm_rad.csv 的XYZ为毫米、RPY仍为弧度，使用展开RPY以避免2pi换支。
夹爪0=开、1=关；SDK850=开、0=关。时间戳保持原采集值，JSON纳秒时间戳为字符串。

转换为 T_base_flange = T_base_grasp_center @ inverse(T_flange_pinch_open)。所有帧固定使用旧URDF的打开参考工具矩阵（162.140204435mm，含原安装旋转）；这是名义工具几何，并非新增实测TCP。
开合信号独立，不锁定、不复制前/后一帧位姿，也不按0/1切换工具长度。真实闭爪时接触中心仍可能因机械结构变化。
已经转换成法兰目标，执行端不要再次叠加相机外参或工具补偿。source_grasp_center/ 保存原抓取中心、来源和夹爪事件，不能当作法兰指令。

n_v3沿用旧深度融合：掌部4个候选锚点（腕、拇指MCP、食指MCP、中指MCP）支持WiLoR全局位置，必要时指尖深度/纯模型回退。n_v4位置全部用纯WiLoR两指尖3D中点。姿态均沿用WiLoR V5姿态，保留既有raw和smoothed，不新增平滑。
深度支持意味着定位使用深度，手部相对几何及姿态仍来自模型。逐帧来源见NPZ position_source_raw / position_source_weights。

只读校验：python read_trajectories.py（默认两段smoothed）；python read_trajectories.py --raw --number 1。
load_trajectory(number=1, smoothed=True) 返回之前相同核心数组：T_base_flange、position_base_m、rpy_xyz_unwrapped_rad、grasp_state、gripper_sdk_position等。
旧远程版本选择器仅支持到n_v2，不能使用旧v6/n_v2适配器解释本数据；需要显式读取本包robot_{version}_smoothed.npz或*_xarm_mm_rad.csv。文件字段兼容不代表旧版本枚举已接入。

本包仅离线转换与文件验证，没有连接机器人、执行运动、进行碰撞或IK验证。相机外参沿用20261022标定，标定记录的独立验证状态为insufficient_independent_poses。
''')
    files = {p.relative_to(out).as_posix(): dict(bytes=p.stat().st_size, sha256=sha(p))
             for p in sorted(out.rglob('*')) if p.is_file()}
    write_json(out/'manifest.json', dict(schema_version=2, release=version, version=version,
        data_batch='20261022', trajectory_count=2, frames=216, hand='left', coordinate_frame='robot_base',
        target_reference='xArm7 link_eef flange', default_stage='smoothed', source_fps=15,
        tool_mapping_mode='fixed_open_nominal_URDF', gripper_changes_pose=False,
        old_replay_version_selector_supported=False, trajectories=rows, files=files))
    paths = [p for p in sorted(out.rglob('*')) if p.is_file()]
    (out/'SHA256SUMS.txt').write_text(''.join(f'{sha(p)}  {p.relative_to(out).as_posix()}\n' for p in paths))
    archive = WORK/f'{version}.zip'
    if archive.exists():
        raise FileExistsError(archive)
    with zipfile.ZipFile(archive, 'w', compression=zipfile.ZIP_DEFLATED) as z:
        for path in sorted(out.rglob('*')):
            if path.is_file():
                z.write(path, version+'/'+path.relative_to(out).as_posix())
        assert z.testzip() is None
    return dict(version=version, directory=str(out), archive=str(archive), archive_sha256=sha(archive),
                archive_bytes=archive.stat().st_size, trajectories=rows)


def main():
    tools, geometry = load_geometry()
    fixed_tool = checked_transform(tools[0])
    for version in ('n_v3', 'n_v4'):
        print(json.dumps(package(version, fixed_tool, geometry), ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
