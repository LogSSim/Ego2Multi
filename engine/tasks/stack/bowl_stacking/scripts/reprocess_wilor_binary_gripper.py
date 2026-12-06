#!/usr/bin/env python3
"""Reuse saved HumanEgo binary grasp for V2/V3/V4, preserving every pose array."""
from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
VERSIONS = (2, 3, 4)
STAGES = ('raw', 'smoothed')
ACTIONS = ('action_camera_xyz_rpy_closure', 'action_camera_10d_closure')
GRASP_FIELDS = ('grasp_state_raw', 'grasp_state_smoothed_pass1', 'grasp_state',
                'grasp_state_binary', 'grasp_valid')
RULE = ('thumb/index fingertip distance / wrist-to-middle-MCP palm length < 1.0 '
        'means closed; palm length <= .01 m falls back to tip distance < .105 m')
FILTER = ('Original WiLoRHands._smooth_grasp_detection twice: 5-frame '
          'uniform_filter1d reflect, >.5, suppress runs of length <=5 with '
          'the original edge behavior; reuse saved final labels, do not rerun')


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def relative(path):
    return Path(path).resolve().relative_to(ROOT).as_posix()


def load(path):
    with np.load(path, allow_pickle=False) as data:
        return {key: data[key].copy() for key in data.files}


def dump(path, payload):
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2,
                               allow_nan=False) + '\n', encoding='utf-8')


def transitions(state, frame_index, time):
    changes = np.flatnonzero((state[1:] != state[:-1]) & (state[1:] >= 0)
                            & (state[:-1] >= 0)) + 1
    return [dict(frame_index=int(frame_index[i]), time_s=float(time[i]),
                 from_grasp=int(state[i - 1]), to_grasp=int(state[i])) for i in changes]


def update_metadata(old, version, stage, hashes):
    meta = copy.deepcopy(old)
    for key in list(meta):
        if key.startswith('opening_reference_'):
            meta.pop(key)
    meta.update(
        schema_version=5, version=f'v{version}_humanego_binary_gripper',
        variant=f'wilor_v{version}_{stage}_binary', pose_version=version,
        source_pose_variant=f'wilor_v{version}_{stage}', source_sha256=hashes,
        gripper_mode='binary',
        aperture_definition='Saved original HumanEgo/WiLoR final grasp_state, not an aperture estimate',
        opening_mapping='gripper_open_fraction = 1 - saved grasp_state; only 0 or 1 when valid',
        opening_convention='Binary open=1/closed=0; closure=grasp_state=1 closed/0 open; invalid float NaN or JSON null',
        grasp_convention='1=closed,0=open,-1=invalid',
        grasp_rule=RULE, grasp_filter=FILTER,
        grasp_source_field='sapiens2_depth_fused_actions.npz:grasp_state',
        grasp_raw_diagnostics='grasp_state_raw and grasp_state_smoothed_pass1 are upstream binary diagnostics, not the active control sequence',
        gripper_stage_policy='Both raw and smoothed pose stages use the same original final HumanEgo binary sequence; no extra gripper filter',
        gripper_filter='none added; saved original HumanEgo binary debouncing retained',
        gripper_switch_policy='Change only the action last column and open/closure fields; never change position or orientation at a grasp switch',
        aperture_physical_units=False,
        orientation_aperture_policy='Corresponding-stage saved XYZ, orientation and all pose diagnostics are byte-identical; only binary gripper fields and action last columns replaced',
        temporal_filter='Pose filtering is inherited unchanged from the corresponding saved stage; no new filtering of pose or binary grasp',
        raw_definition=f'Saved V{version} {stage} pose unchanged, with original final HumanEgo binary grasp labels',
        action_7d_order=['x_m', 'y_m', 'z_m', 'roll_unwrapped_rad',
                         'pitch_unwrapped_rad', 'yaw_unwrapped_rad', 'grasp_binary'],
        action_10d_order=['x_m', 'y_m', 'z_m', 'R00', 'R01', 'R10', 'R11',
                          'R20', 'R21', 'grasp_binary'],
        validity='Original pose/action masks retained; binary source must be valid wherever original aperture_valid is true',
        robot_base_calibrated=False, actual_robot_commands_sent=False)
    return meta


def process_variant(data_root, output_root, version, episode, stage, binary):
    source = data_root / f'wilor_four_anchor_v{version}' / episode / f'wilor_v{version}_{stage}'
    paths = [source.with_suffix(s) for s in ('.npz', '.csv', '.json')]
    binary_path = data_root / episode / 'sapiens2_depth_fused_actions.npz'
    paths += [binary_path, ROOT / 'scripts/convert_wilor_to_robot_actions.py',
              ROOT / 'preprocess/WiLoRHands.py']
    hashes = {relative(p): sha(p) for p in paths}
    baseline = load(source.with_suffix('.npz'))
    for key in ('frame_index', 'timestamp_unix_ns', 'zed_image_timestamp_ns', 'time_s'):
        np.testing.assert_array_equal(baseline[key], binary[key])
    n = len(baseline['frame_index'])
    binary_valid = binary['grasp_valid'].astype(bool) & np.isin(binary['grasp_state'], [0, 1])
    # Do not silently turn an invalid binary source into a valid action or drop a frame.
    assert np.all(~baseline['aperture_valid'] | binary_valid), 'Invalid binary source under original valid aperture'
    grasp_valid = baseline['aperture_valid'].astype(bool) & binary_valid
    final = np.where(grasp_valid, binary['grasp_state'], -1).astype(np.int8)
    raw = np.where(grasp_valid & np.isin(binary['grasp_state_raw'], [0, 1]),
                   binary['grasp_state_raw'], -1).astype(np.int8)
    pass1 = np.where(grasp_valid & np.isin(binary['grasp_state_smoothed_pass1'], [0, 1]),
                     binary['grasp_state_smoothed_pass1'], -1).astype(np.int8)
    closure = np.where(grasp_valid, final, np.nan).astype(baseline['gripper_closure_fraction'].dtype)
    opened = np.where(grasp_valid, 1 - final, np.nan).astype(baseline['gripper_open_fraction'].dtype)
    data = {key: value.copy() for key, value in baseline.items()}
    data.update(gripper_open_fraction=opened, gripper_closure_fraction=closure,
                grasp_state_raw=raw, grasp_state_smoothed_pass1=pass1,
                grasp_state=final, grasp_state_binary=final.copy(), grasp_valid=grasp_valid)
    valid = baseline['action_valid']
    for key in ACTIONS:
        data[key][:, -1] = np.where(valid, closure, np.nan)
        assert data[key][:, :-1].tobytes() == baseline[key][:, :-1].tobytes()
    metadata = update_metadata(json.loads(str(baseline['metadata_json'])), version, stage, hashes)
    data['metadata_json'] = np.asarray(json.dumps(metadata, ensure_ascii=False, allow_nan=False))
    changed = {'gripper_open_fraction', 'gripper_closure_fraction', 'metadata_json', *ACTIONS}
    preserved = sorted(set(baseline) - changed)
    for key in preserved:
        assert data[key].dtype == baseline[key].dtype and data[key].tobytes() == baseline[key].tobytes(), key
    out = output_root / f'v{version}' / episode
    out.mkdir(parents=True, exist_ok=True)
    target = out / source.name
    np.savez_compressed(target.with_suffix('.npz'), **data)

    # Preserve pose values and timestamp text exactly as exported by each version.
    with source.with_suffix('.csv').open(newline='', encoding='utf-8') as handle:
        reader = csv.DictReader(handle)
        columns = list(reader.fieldnames)
        rows = list(reader)
    assert len(rows) == n
    for key in GRASP_FIELDS:
        if key not in columns:
            columns.append(key)
    payload = json.loads(source.with_suffix('.json').read_text(encoding='utf-8'))
    assert len(payload['frames']) == n
    payload['metadata'] = metadata
    for i, (row, record) in enumerate(zip(rows, payload['frames'])):
        assert int(row['frame_index']) == int(record['frame_index']) == int(data['frame_index'][i])
        for key, value in (('gripper_open_fraction', opened), ('gripper_closure_fraction', closure)):
            row[key] = str(int(value[i])) if np.isfinite(value[i]) else ''
            record[key] = int(value[i]) if np.isfinite(value[i]) else None
        for key in GRASP_FIELDS:
            value = bool(data[key][i]) if key == 'grasp_valid' else int(data[key][i])
            row[key] = str(value)
            record[key] = value
        for key in ACTIONS:
            record[key][-1] = int(closure[i]) if valid[i] else None
    with target.with_suffix('.csv').open('w', newline='', encoding='utf-8') as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)
    dump(target.with_suffix('.json'), payload)
    assert hashes == {relative(p): sha(p) for p in paths}, 'Input changed during conversion'
    return dict(version=version, episode=episode, stage=stage, frames=n,
                valid_actions=int(valid.sum()), closed_frames=int((final == 1).sum()),
                open_frames=int((final == 0).sum()), binary_unique_values=np.unique(final).tolist(),
                transitions=transitions(final, data['frame_index'], data['time_s']),
                xyz_orientation_pose_byte_identical=True, preserved_npz_fields=preserved,
                source_sha256=hashes,
                output_sha256={target.with_suffix(s).relative_to(output_root).as_posix(): sha(target.with_suffix(s))
                               for s in ('.npz', '.csv', '.json')})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-root', type=Path, default=ROOT / 'new_data')
    parser.add_argument('--output-root', type=Path, default=ROOT / 'new_data/wilor_binary_gripper_v2_v3_v4')
    args = parser.parse_args()
    if args.output_root.exists():
        parser.error('Output already exists; choose a new directory to preserve the reviewed data')
    episodes = sorted(p.parent.name for p in args.data_root.glob('episode_*/sapiens2_depth_fused_actions.npz')
                      if all((args.data_root / f'wilor_four_anchor_v{v}' / p.parent.name
                              / f'wilor_v{v}_raw.npz').exists() for v in VERSIONS))
    assert episodes, 'No matching V2/V3/V4 episodes'
    all_paths = [args.data_root / ep / 'sapiens2_depth_fused_actions.npz' for ep in episodes]
    all_paths += [args.data_root / f'wilor_four_anchor_v{v}' / ep / f'wilor_v{v}_{s}{suffix}'
                  for v in VERSIONS for ep in episodes for s in STAGES for suffix in ('.npz', '.csv', '.json')]
    before = {relative(p): sha(p) for p in all_paths}
    args.output_root.mkdir(parents=True, exist_ok=False)
    reports = []
    for ep in episodes:
        binary = load(args.data_root / ep / 'sapiens2_depth_fused_actions.npz')
        for version in VERSIONS:
            for stage in STAGES:
                reports.append(process_variant(args.data_root, args.output_root, version, ep, stage, binary))
    after = {relative(p): sha(p) for p in all_paths}
    assert before == after
    dump(args.output_root / 'source_preservation.json', dict(status='passed',
         files=len(before), before_sha256=before, after_sha256=after))
    summary = dict(status='processed', gripper_mode='HumanEgo original binary grasp',
                   grasp_convention='1=closed,0=open,-1=invalid',
                   opening_convention='gripper_open_fraction=1-grasp; action last dimension=grasp',
                   pose_versions=list(VERSIONS), stages=list(STAGES),
                   episodes=episodes, variants=len(reports), trajectory_files=len(reports) * 3,
                   unique_source_frames=sum(len(load(args.data_root / ep / 'sapiens2_depth_fused_actions.npz')['frame_index']) for ep in episodes),
                   rule=RULE, filter=FILTER, reports=reports,
                   robot_base_calibrated=False, actual_robot_commands_sent=False)
    dump(args.output_root / 'summary.json', summary)
    (args.output_root / 'README.md').write_text('''# V2 / V3 / V4：HumanEgo二值夹爪

本目录为当前二值夹爪处理版。三个版本各3段，每段raw/smoothed，共18套、54个NPZ/CSV/JSON。
轨迹：v2/episode_*/wilor_v2_{raw,smoothed}.{npz,csv,json}；v3和v4同理。

控制用grasp_state或grasp_state_binary：1闭合、0张开，-1无效。
gripper_closure_fraction等于grasp；gripper_open_fraction等于1-grasp，0闭/1开。
7D/10D动作末列为grasp，只有0/1；文件名closure保留兼容。
grasp_state_raw/pass1仅是原HumanEgo判定和第一次防抖的诊断；控制均使用最终grasp_state。

直接复用各episode保存的sapiens2_depth_fused_actions.npz中的grasp_state；它与原WiLoR
robot actions的二值序列一致。规则为指尖距离/腕到中指MCP掌长<1闭；掌长<=.01m时
回退指尖距离<.105m。原WiLoR两次5帧均值阈值+短状态抑制已包含在保存的最终标签。
不阈值处理后来归一化的连续开合，不新增开合滤波。raw/smoothed指姿态位置是否平滑，
二者共用最终二值开合序列；当前3段原始/一次/最终标签恰好完全相同。

XYZ、姿态、四元数、RPY、全部T、各位置/旋转诊断和时间戳逐字节保留各对应旧版本。
只替换开合字段和动作末列。开合切换不改变轨迹中心、姿态或原有平滑策略。
V2/V3 XYZ为两指末节四端点的3D均值；V4 XYZ为拇指IP和食指DIP的3D中点。
V2姿态为原掌部坐标系，V3/V4姿态为两关节全局旋转的SO(3)中点。

XYZ为ZED左光学相机系，米；四元数xyzw，RPY外旋xyz弧度。
7D=[XYZ,unwrapped RPY,grasp]；10D=[XYZ,R00,R01,R10,R11,R20,R21,grasp]。
使用action_valid，无效浮点NaN/CSV空白/JSON null；整数grasp=-1。
相机到机器人基座和TCP标定仍需沿用真实标定；本次仅生成文件，不发送机器人控制。

旧连续数据为转换输入和历史核验来源，不复制旧视频到本目录，避免其连续开合显示与当前数据混淆。
summary.json列出转换帧、闭合区间和输入/输出SHA；source_preservation.json证明原始输入未修改。
''', encoding='utf-8')
    print(json.dumps({k: v for k, v in summary.items() if k != 'reports'}, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
