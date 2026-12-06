#!/usr/bin/env python3
"""Package n_v5 HumanEgo attitude using the established flange replay schema."""
from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
import shutil
import subprocess
import sys
import zipfile

import numpy as np
from scipy.spatial.transform import Rotation

from package_oct22_n_v3_n_v4_replay import (
    BATCH, EPISODES, LOADER, REPO, WORK, copy, export_variant, load,
)
from prepare_oct19_robot_trajectories import checked_transform, load_geometry, plain, sha, write_json

VERSION = 'n_v5'


def validate_variant(target, episode, stage, source_version):
    path = target / f'robot_{VERSION}_{stage}.npz'
    data = load(path)
    old = load(WORK / source_version / target.name / f'robot_{source_version}_{stage}.npz')
    center = load(BATCH / VERSION / 'episodes' / episode / f'grasp_center_base_{VERSION}_{stage}.npz')
    # The established exporter is reused for its field encoding and fixed tool
    # mapping, then its generic metadata is specialized to this new version.
    meta = json.loads(str(data['metadata_json']))
    meta.update(
        execution_note='Already robot-base flange targets. Do not apply camera extrinsics or tool compensation again. Explicitly load robot_n_v5_raw/smoothed; no robot motion occurs in this package.',
        processing_script_sha256=sha(__file__),
        tool_export_core_script_sha256=sha(REPO / 'scripts/package_oct22_n_v3_n_v4_replay.py'),
        position_source_version=source_version,
        orientation_source='Exact HumanEgo MidpointFrameBuilder MCP/wrist geometry',
        old_replay_version_selector_supported=False)
    data['metadata_json'] = np.asarray(json.dumps(meta, ensure_ascii=False, allow_nan=False))
    np.savez_compressed(path, **data)
    json_path = path.with_suffix('.json')
    doc = json.loads(json_path.read_text())
    doc['metadata'] = meta
    write_json(json_path, doc)
    for key in ('frame_index', 'zed_image_timestamp_ns', 'time_s', 'grasp_state',
                'grasp_valid', 'gripper_sdk_position', 'gripper_open_fraction',
                'gripper_closure_fraction', 'position_source', 'position_source_weights',
                'pose_source_index', 'pose_held_for_gripper_switch',
                'pose_replaced_with_next_frame', 'T_flange_pinch'):
        np.testing.assert_array_equal(data[key], old[key])
    np.testing.assert_array_equal(data['T_base_virtual_hand'][:, :3, 3], old['T_base_virtual_hand'][:, :3, 3])
    np.testing.assert_array_equal(data['T_base_virtual_hand'], center['T_reference_grasp_center'])
    assert data['valid'].all()
    checked_transform(data['T_base_flange'])
    np.testing.assert_allclose(data['T_base_flange'] @ data['T_flange_pinch'], data['T_base_virtual_hand'],
                               atol=1e-12, rtol=0)
    np.testing.assert_allclose(Rotation.from_quat(data['quaternion_xyzw']).as_matrix(),
                               data['rotation_base_matrix'], atol=1e-12, rtol=0)
    np.testing.assert_allclose(Rotation.from_euler('xyz', data['rpy_xyz_unwrapped_rad']).as_matrix(),
                               data['rotation_base_matrix'], atol=1e-12, rtol=0)
    delta_mm = np.linalg.norm(data['position_base_m'] - old['position_base_m'], axis=1) * 1000
    delta_deg = np.rad2deg(Rotation.from_matrix(old['rotation_base_matrix'].transpose(0, 2, 1) @
                                               data['rotation_base_matrix']).magnitude())
    return dict(episode=episode, stage=stage, valid_frames=int(data['valid'].sum()),
                timestamps_and_binary_signals_exactly_preserved=True,
                grasp_center_xyz_exactly_preserved=True,
                flange_tool_roundtrip_verified=True,
                quaternion_and_unwrapped_rpy_roundtrip_verified=True,
                flange_change_due_to_orientation_max_mm=float(delta_mm.max()),
                flange_orientation_change_max_deg=float(delta_deg.max()))


def main():
    out = WORK / VERSION
    archive = WORK / f'{VERSION}.zip'
    if out.exists() or archive.exists():
        raise FileExistsError(f'Refusing to overwrite existing package/archive: {out}')
    report = json.loads((BATCH / VERSION / 'processing_report.json').read_text())
    source_version = report['position_source_version']
    source_paths = [p for version in (source_version, VERSION) for p in (BATCH / version).rglob('*') if p.is_file()]
    source_hashes = {str(p): sha(p) for p in source_paths}
    out.mkdir(parents=True)
    tools, geometry = load_geometry()
    fixed_tool = checked_transform(tools[0])
    summaries, validations, rows = [], [], []
    for number, episode in enumerate(EPISODES, 1):
        target = out / f'trajectory_{number:02d}_{episode}'
        target.mkdir()
        for stage in ('raw', 'smoothed'):
            summaries.append(export_variant(VERSION, stage, episode, target, fixed_tool, geometry))
            validations.append(validate_variant(target, episode, stage, source_version))
        for path in sorted((BATCH / VERSION / 'episodes' / episode).iterdir()):
            if path.is_file():
                copy(path, target / 'source_grasp_center' / path.name)
        rows.append(dict(number=number, episode=episode, directory=target.name,
            frames=summaries[-1]['frames'], valid_frames=summaries[-1]['valid_frames'],
            switch_frames=summaries[-1]['switch_frames'],
            smoothed_flange_step_max_mm=summaries[-1]['max_flange_step_mm'],
            smoothed_flange_rotation_max_deg=summaries[-1]['max_flange_rotation_step_deg']))
    copy(BATCH / VERSION / 'calibration/extrinsics_zed.yaml', out / 'calibration/extrinsics_zed.yaml')
    copy(REPO / 'our_data/robot_act_20261014/conversion_report.json', out / 'calibration/tool_geometry_source.json')
    copy(BATCH / VERSION / 'processing_report.json', out / 'source_processing_report.json')
    for path in (Path(__file__), REPO / 'scripts/extract_oct22_n_v5.py',
                 REPO / 'scripts/extract_oct22_n_v3_n_v4.py', REPO / 'scripts/package_oct22_n_v3_n_v4_replay.py',
                 REPO / 'scripts/prepare_oct19_robot_trajectories.py',
                 REPO / 'scripts/make_continuous_gripper_trajectories.py',
                 REPO / 'preprocess/AriaHandsTypes.py'):
        copy(path, out / 'processing_code' / path.name)
    (out / 'read_trajectories.py').write_text(LOADER)
    for path, digest in source_hashes.items():
        assert sha(path) == digest, f'Existing source modified: {path}'
    validation = dict(status='passed', version=VERSION, source_files_unchanged=True,
        source_position_version=source_version, total_frames=216, variants=validations,
        hardware_connections=0, robot_commands_sent=False)
    write_json(out / 'source_validation.json', validation)
    package_report = dict(status='complete', version=VERSION, episode_count=2, unique_frames=216,
        created_utc=datetime.now(timezone.utc).isoformat(), fixed_tool_transform=plain(fixed_tool),
        tool_mapping_mode='fixed_open_nominal_URDF', source_report=report,
        old_robot_file_fields_preserved=True, old_replay_version_selector_supported=False,
        robot_commands_sent=False, variants=summaries)
    write_json(out / 'processing_report.json', package_report)
    (out / 'README.md').write_text(f'''# 20261022 n_v5 HumanEgo 姿态机器人轨迹

两段106/110帧；保留既有 trajectory_01_* / trajectory_02_* 和 robot_n_v5_{{raw,smoothed}}.npz/csv/json 格式。
默认 smoothed。抓取中心XYZ逐位复制 {source_version} 对应阶段，开合0开/1关（SDK850开/0关）完全不变。
姿态改为 HumanEgo 原始 MidpointFrameBuilder：X=拇指MCP→食指MCP，Y=腕部→两MCP中点正交化，Z=X×Y。
不再用MANO IP/DIP旋转中点，也不另加MANO中立手基准；原点仍是两指尖中点。
raw为原始几何姿态；smoothed为一次100ms高斯SO(3)平均（±300ms），位置沿用已有对应阶段结果。

输出为机器人base下xArm7 link_eef法兰：T_base_flange=T_base_grasp_center@inverse(T_flange_pinch_open)。
所有帧使用相同名义open工具变换，长度约162.140204435mm；不按开闭切换工具补偿，不复制/锁定切换帧姿态。
姿态变化会同时改变法兰XYZ，这是保持抓取中心不变的工具偏移补偿；不是抓取中心位置又被修改。
NPZ/普通CSV的XYZ为米，RPY为extrinsic xyz弧度，四元数xyzw。*_xarm_mm_rad.csv XYZ为毫米、RPY为展开弧度。
已经转成法兰目标，不得再叠加相机外参或工具补偿。source_grasp_center是几何中点，不是法兰指令。

只读检查：python read_trajectories.py；python read_trajectories.py --raw。
load_trajectory(number=1,smoothed=True) 返回 T_base_flange、position_base_m、rpy_xyz_unwrapped_rad、grasp_state 等原有字段。
原始n_v3第二段第14帧108.460mm中点跳变保留在raw，默认应先查看smoothed。
旧远程版本选择器不含n_v5，需显式读本包文件；相机外参和名义URDF工具几何沿用原版本，未新增TCP实测。
本包仅离线生成校验，未连接机器人、执行运动、运行IK或碰撞验证。
''')
    files = {p.relative_to(out).as_posix(): dict(bytes=p.stat().st_size, sha256=sha(p))
             for p in sorted(out.rglob('*')) if p.is_file()}
    write_json(out / 'manifest.json', dict(schema_version=2, release=VERSION, version=VERSION,
        data_batch='20261022', trajectory_count=2, frames=216, hand='left', coordinate_frame='robot_base',
        target_reference='xArm7 link_eef flange', default_stage='smoothed', source_fps=15,
        position_source_version=source_version, orientation_source='HumanEgo MidpointFrameBuilder',
        tool_mapping_mode='fixed_open_nominal_URDF', gripper_changes_pose=False,
        old_replay_version_selector_supported=False, trajectories=rows, files=files))
    paths = sorted(p for p in out.rglob('*') if p.is_file())
    (out / 'SHA256SUMS.txt').write_text(''.join(f'{sha(p)}  {p.relative_to(out)}\n' for p in paths))
    for stage_flag in ([], ['--raw']):
        subprocess.run([sys.executable, str(out / 'read_trajectories.py'), *stage_flag], check=True)
    subprocess.run(['sha256sum', '-c', '--quiet', 'SHA256SUMS.txt'], cwd=out, check=True)
    with zipfile.ZipFile(archive, 'w', compression=zipfile.ZIP_DEFLATED) as z:
        for path in sorted(out.rglob('*')):
            if path.is_file():
                z.write(path, VERSION + '/' + path.relative_to(out).as_posix())
        assert z.testzip() is None
    receipt = dict(status='complete', directory=str(out), archive=str(archive),
        archive_sha256=sha(archive), archive_bytes=archive.stat().st_size,
        trajectories=rows, validation=validation, remote_uploaded=False)
    write_json(WORK / 'n_v5_package_validation.json', receipt)
    print(json.dumps(receipt, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
