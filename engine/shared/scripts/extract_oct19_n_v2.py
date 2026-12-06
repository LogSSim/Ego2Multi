#!/usr/bin/env python3
"""n_v2: reuse the next post-switch pose, preserving all saved inference."""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation
import yaml

from extract_wilor_four_anchor_v6 import POSE_FIELDS, angles, held_pose, steps
from prepare_oct19_robot_trajectories import capture_inventory, encodings, map_sparse, plain, pose_steps, sha, write_json

ROOT = Path(__file__).resolve().parents[1]
BATCH = ROOT / 'our_data/20261019'
STAGES = ('raw', 'smoothed')


def load(path):
    with np.load(path, allow_pickle=False) as z:
        return {k: z[k].copy() for k in z.files}


def choose_indices(v5, v6, closing_only=False):
    """Never cross missing frames, a gap, an invalid pose or another change."""
    n = len(v5['time_s'])
    index = v6['pose_hold_source_index'].copy()
    replaced = np.zeros(n, bool)
    eligible = np.zeros(n, bool)
    for i in np.flatnonzero(v6['gripper_switch']):
        if closing_only and v5['grasp_state'][i] != 1:
            continue
        if i+1 >= n:
            continue
        eligible[i] = bool(v5['action_valid'][i] and v5['action_valid'][i+1]
            and v5['grasp_state'][i] == v5['grasp_state'][i+1]
            and v5['frame_index'][i+1] == v5['frame_index'][i]+1
            and 0 < v5['time_s'][i+1]-v5['time_s'][i] <= .2)
        if eligible[i]:
            index[i] = i+1
            replaced[i] = True
    return index, replaced


def self_check():
    v5 = dict(time_s=np.array([0.,.05,.1,.15,.2,.25,.6,.65,.7]),
        frame_index=np.arange(9), grasp_state=np.array([0,1,1,0,0,1,1,0,1]),
        action_valid=np.array([1,1,1,1,0,1,1,1,1],bool))
    old = dict(gripper_switch=np.array([0,1,0,1,0,1,0,1,1],bool),
        pose_hold_source_index=np.array([0,0,2,2,4,4,6,6,6],np.int32))
    indices, mask = choose_indices(v5,old)
    np.testing.assert_array_equal(np.flatnonzero(mask),[1])
    assert indices[1]==2 and indices[3]==2 and indices[5]==4 and indices[7]==6 and indices[8]==6
    return dict(status='passed',valid_next_same_state=True,invalid_next_skipped=True,
                long_gap_skipped=True,next_state_change_skipped=True,last_frame_skipped=True)


def write_arrays(stem, data, kind):
    np.savez_compressed(stem.with_suffix('.npz'),**data)
    n = len(data['frame_index'])
    fields = ['frame_index','zed_image_timestamp_ns','time_s','valid','action_valid','grasp_valid',
        'grasp_state','gripper_open_fraction','gripper_closure_fraction','gripper_sdk_position',
        'position_source','invalid_reason','gripper_switch','pose_held_for_gripper_switch',
        'pose_hold_source_index','pose_replaced_with_next_frame','pose_source_side']
    fields = [k for k in fields if k in data]
    vectors = [('position_camera_m' if kind=='camera' else 'position_base_m',['x_m','y_m','z_m']),
        ('quaternion_xyzw',['qx','qy','qz','qw']),('rpy_xyz_rad',['roll_rad','pitch_rad','yaw_rad']),
        ('rpy_xyz_unwrapped_rad',['roll_unwrapped_rad','pitch_unwrapped_rad','yaw_unwrapped_rad'])]
    fields += [name for _,names in vectors for name in names]
    diagnostic = ['translation_step_m','rotation_step_deg'] if kind=='camera' else ['translation_step_mm','rotation_step_deg']
    fields += diagnostic
    rows = []
    with stem.with_suffix('.csv').open('w',newline='') as f:
        writer = csv.DictWriter(f,fieldnames=fields)
        writer.writeheader()
        for i in range(n):
            row = {k:plain(data[k][i]) for k in fields if k in data}
            for key,names in vectors:
                row.update(zip(names,plain(data[key][i])))
            writer.writerow(row)
            row['zed_image_timestamp_ns'] = str(int(data['zed_image_timestamp_ns'][i]))
            for key in ('T_camera_gripper','T_base_flange','T_base_virtual_hand','T_flange_pinch',
                        'action_camera_xyz_rpy_closure','action_base_xyz_rpy_closure'):
                if key in data:row[key] = plain(data[key][i])
            rows.append(row)
    write_json(stem.with_suffix('.json'),dict(metadata=json.loads(str(data['metadata_json'])),frames=rows))
    if kind=='robot':
        with stem.with_name(stem.name+'_xarm_mm_rad.csv').open('w',newline='') as f:
            writer = csv.writer(f)
            writer.writerow(['frame_index','time_s','valid','x_mm','y_mm','z_mm','roll_rad','pitch_rad','yaw_rad','grasp_state','gripper_sdk_position'])
            for i in range(n):
                vals = [int(data['frame_index'][i]),float(data['time_s'][i]),bool(data['valid'][i]),
                    *(data['position_base_m'][i]*1000),*data['rpy_xyz_unwrapped_rad'][i],
                    int(data['grasp_state'][i]),data['gripper_sdk_position'][i]]
                writer.writerow([plain(x) for x in vals])


def camera_variant(v5, old, index, replaced, stage, source_paths, closing_only):
    d = held_pose(v5,index)
    d.update(gripper_switch=old['gripper_switch'].copy(),
        pose_held_for_gripper_switch=old['gripper_switch'] & (index!=np.arange(len(index))),
        pose_hold_source_index=index.copy(),pose_replaced_with_next_frame=replaced.copy(),
        pose_source_side=np.where(replaced,'next',np.where(index<np.arange(len(index)),'previous','current')))
    d.update(position_change_from_v5_m=np.linalg.norm(d['position_camera_m']-v5['position_camera_m'],axis=1),
        orientation_change_from_v5_deg=angles(v5['rotation_matrix'],d['rotation_matrix'],d['rotation_valid']),
        position_change_from_v6_m=np.linalg.norm(d['position_camera_m']-old['position_camera_m'],axis=1),
        orientation_change_from_v6_deg=angles(old['rotation_matrix'],d['rotation_matrix'],d['rotation_valid']))
    md = json.loads(str(old['metadata_json']))
    for key in ('hold_policy','hold_validity','hold_stage_policy','restoration_note','v5_source_variant',
                'relative_transform_definition','raw_diagnostic_definition','position_definition','orientation_definition',
                'raw_definition','version','variant','source_sha256','pose_version','schema_version'):
        md.pop(key,None)
    md.update(schema_version=8,pose_version='n_v2',base_pose_version=5,version='n_v2_next_post_switch_pose',
        variant=f'wilor_n_v2_{stage}',source_variant=f'wilor_v5_{stage}',gripper_mode='binary',
        source_sha256={str(p.resolve().relative_to(ROOT)):sha(p) for p in source_paths},
        position_definition='V5 fingertip midpoint XYZ; switch frame takes next eligible same-state XYZ',
        orientation_definition='V5 distal-link midpoint orientation; switch frame takes next eligible same-state full rotation',
        hold_policy='0->1 uses next closed frame pose; 1->0 uses next open frame pose' if not closing_only else
            'Only 0->1 takes next closed frame pose; 1->0 preserves original V6 rule',
        hold_duration_frames=1,hold_side='next',closing_only=closing_only,offline_future_frames_used=True,
        future_frame_usage='One-frame offline look-ahead at eligible switches; smoothed stage also inherits V5 bidirectional filtering',
        hold_validity='Current and immediately next action valid; contiguous original frames, same current/next binary state, 0<dt<=0.2s; otherwise retain original V6 pose',
        hold_stage_policy='Apply separately to saved raw and smoothed V5 stages; no extra filter or inference',
        raw_definition='Saved V5 raw geometry with n_v2 switch replacement; original debounced binary controls retained',
        position_smoothing='No new n_v2 filter; inherited V5 stage',
        temporal_filter='No new filter; offline one-frame look-ahead at eligible switch frames',
        translation_filter='Inherited V5 stage; no new filter',rotation_filter='Inherited V5 stage; no new filter',
        representation_policy='Copy indexed source XYZ/R/T/quaternion/RPY bytewise; keep current-frame binary command/timestamp',
        relative_transform_definition='inverse(first valid n_v2 camera pose) @ current n_v2 camera pose',
        raw_diagnostic_definition='Raw diagnostics refer to n_v2 raw including next-frame switch replacement',
        restoration_note='Next frame is unchanged and shares the switch pose; preceding-to-switch step can increase',
        pose_source_index_definition='Index into matching-stage V5 reference; next at replaced switches; old V6 index elsewhere',
        switch_definition='Final debounced binary signal edge, not a measured fully-closed physical event')
    d['metadata_json'] = np.asarray(json.dumps(md,ensure_ascii=False))
    return d


def attach_raw(d, raw):
    for key,rawkey in [('raw_position_camera_m','position_camera_m'),('T_camera_gripper_raw','T_camera_gripper'),
        ('quaternion_raw_xyzw','quaternion_xyzw'),('rpy_raw_xyz_rad','rpy_xyz_rad'),
        ('rpy_raw_xyz_unwrapped_rad','rpy_xyz_unwrapped_rad'),('translation_step_raw_m','translation_step_m'),
        ('translation_speed_raw_m_s','translation_speed_m_s'),('rotation_step_raw_deg','rotation_step_deg'),
        ('angular_speed_raw_deg_s','angular_speed_deg_s')]:
        d[key] = raw[rawkey].copy()
    d['smoothing_translation_change_m'] = np.linalg.norm(d['position_camera_m']-raw['position_camera_m'],axis=1)
    d['smoothing_rotation_change_deg'] = angles(raw['rotation_matrix'],d['rotation_matrix'],d['rotation_valid'])


def robot_variant(camera, old, source_path, tools):
    d = {k:v.copy() for k,v in old.items()}
    valid,pv,g = camera['action_valid'],camera['valid'],camera['grasp_state']
    time = camera['time_s']
    expected_pinch,expected_flange,expected_tool = map_sparse(camera['T_camera_gripper'],old['T_base_zed'],tools,pv,valid,g)
    # Reuse the already-calibrated corresponding target, including its encodings.
    # This preserves unaffected rows bytewise across BLAS/Python runtime versions.
    changed = np.flatnonzero(camera['pose_replaced_with_next_frame'])
    for key in ('T_base_virtual_hand','T_base_flange','T_flange_pinch','position_base_m','rotation_base_matrix',
                'quaternion_xyzw','rpy_xyz_rad','rpy_xyz_unwrapped_rad'):
        d[key][changed] = old[key][changed+1]
    pinch,flange,tool = d['T_base_virtual_hand'],d['T_base_flange'],d['T_flange_pinch']
    np.testing.assert_allclose(pinch,expected_pinch,atol=2e-12,rtol=0,equal_nan=True)
    np.testing.assert_allclose(flange,expected_flange,atol=2e-12,rtol=0,equal_nan=True)
    np.testing.assert_allclose(tool,expected_tool,atol=2e-12,rtol=0,equal_nan=True)
    quat,rpy,unwrap = d['quaternion_xyzw'],d['rpy_xyz_rad'],d['rpy_xyz_unwrapped_rad']
    pair,distance,angle = pose_steps(flange,valid,time)
    pp,pd,pa = pose_steps(pinch,pv,time)
    for k in ('gripper_switch','pose_held_for_gripper_switch','pose_hold_source_index',
              'pose_replaced_with_next_frame','pose_source_side'):
        d[k] = camera[k].copy()
    d.update(T_camera_gripper=camera['T_camera_gripper'].copy(),T_base_virtual_hand=pinch,T_base_flange=flange,
        T_flange_pinch=tool,position_base_m=flange[:,:3,3].copy(),rotation_base_matrix=flange[:,:3,:3].copy(),
        quaternion_xyzw=quat,rpy_xyz_rad=rpy,rpy_xyz_unwrapped_rad=unwrap,
        step_valid=pair,translation_step_mm=distance,rotation_step_deg=angle,
        pinch_step_valid=pp,pinch_translation_step_mm=pd,pinch_rotation_step_deg=pa)
    d['action_base_xyz_rpy_closure'] = np.full((len(g),7),np.nan)
    d['action_base_10d_closure'] = np.full((len(g),10),np.nan)
    d['action_base_xyz_rpy_closure'][valid] = np.c_[flange[valid,:3,3],unwrap[valid],g[valid]]
    d['action_base_10d_closure'][valid] = np.c_[flange[valid,:3,3],flange[valid,:3,:2].reshape(-1,6),g[valid]]
    md = json.loads(str(old['metadata_json']))
    for k in ('source_v6_npz','source_v6_sha256','source_v6_metadata','v6_hold_semantics'):
        md.pop(k,None)
    md.update(variant=source_path.stem.replace('wilor_','robot_'),input_pose_version='n_v2',
        source_n_v2_npz=str(source_path.resolve()),source_n_v2_sha256=sha(source_path),
        source_n_v2_metadata=json.loads(str(camera['metadata_json'])),
        converter=str(Path(__file__).resolve()),converter_sha256=sha(__file__),
        switch_semantics='Pinch target takes next post-switch same-state pose. Tool uses CURRENT binary command. The following same-state frame has identical flange pose.',
        additional_smoothing=False)
    d['metadata_json'] = np.asarray(json.dumps(md,ensure_ascii=False,allow_nan=False))
    return d


def maximum(values):
    a = np.asarray(values,float)
    return float(np.nanmax(a)) if np.isfinite(a).any() else None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-root',type=Path,default=BATCH)
    parser.add_argument('--source-manifest',type=Path,help='Audited manifest; default DATA_ROOT/source_manifest.json')
    parser.add_argument('--calibration',type=Path,help='Must match the V6 robot conversion calibration')
    parser.add_argument('--closing-only',action='store_true')
    args = parser.parse_args()
    synthetic = self_check()
    batch = args.data_root.resolve()
    inventory, manifest_path = capture_inventory(batch,args.source_manifest)
    output = batch/'n_v2'
    if output.exists():raise FileExistsError(output)
    geometry_path = batch/'robot_trajectories/conversion_report.json'
    geo = json.loads(geometry_path.read_text())
    assert geo['status']=='complete' and geo['episode_count']==len(inventory)
    assert geo['total_unique_frames']==sum(inventory.values())
    cal = Path(args.calibration or geo.get('camera_extrinsics') or
        batch/'calibration/derived/zed_20261019_23poses/extrinsics_zed.yaml').resolve()
    assert sha(cal)==geo['extrinsics_sha256'], 'Calibration differs from V6 robot conversion'
    calibration = yaml.safe_load(cal.read_text())
    tools = np.array([geo['T_flange_pinch_open'],geo['T_flange_pinch_closed']])
    paths = sorted((batch/'processed_v6/v5_reference').glob('episode_*/wilor_v5_raw.npz'))
    assert {p.parent.name for p in paths}==set(inventory)
    assert len(paths)==len(inventory)
    output.mkdir()
    all_reports, provenance = [],{str(path):sha(path) for path in (manifest_path,cal)}
    for p in paths:
        episode = p.parent.name
        v5_paths = [p.with_name(f'wilor_v5_{s}.npz') for s in STAGES]
        old_paths = [batch/'processed_v6/trajectories'/episode/f'wilor_v6_{s}.npz' for s in STAGES]
        robot_paths = [batch/'robot_trajectories'/episode/f'robot_v6_{s}.npz' for s in STAGES]
        for path in [*v5_paths,*old_paths,*robot_paths,geometry_path]:provenance[str(path)]=sha(path)
        v5 = dict(zip(STAGES,map(load,v5_paths)))
        old = dict(zip(STAGES,map(load,old_paths)))
        assert all(len(d['frame_index'])==inventory[episode] for d in [*v5.values(),*old.values()])
        indices,replaced = choose_indices(v5['raw'],old['raw'],args.closing_only)
        derived = {}
        for stage in STAGES:
            other,mask = choose_indices(v5[stage],old[stage],args.closing_only)
            np.testing.assert_array_equal(indices,other)
            np.testing.assert_array_equal(replaced,mask)
            derived[stage] = camera_variant(v5[stage],old[stage],indices,replaced,stage,[*v5_paths,*old_paths],args.closing_only)
        for stage,robot_path in zip(STAGES,robot_paths):
            camera = derived[stage]
            attach_raw(camera,derived['raw'])
            cp = output/'camera_trajectories'/episode
            rp = output/'robot_trajectories'/episode
            cp.mkdir(parents=True,exist_ok=True);rp.mkdir(parents=True,exist_ok=True)
            stem = cp/f'wilor_n_v2_{stage}'
            write_arrays(stem,camera,'camera')
            old_robot = load(robot_path)
            robot = robot_variant(camera,old_robot,stem.with_suffix('.npz'),tools)
            robot_stem = rp/f'robot_n_v2_{stage}'
            write_arrays(robot_stem,robot,'robot')
            # Core invariant: current controls/time/geometry/masks unchanged; only eligible pose rows can differ.
            for key in ('frame_index','time_s','zed_image_timestamp_ns','grasp_state','grasp_valid','action_valid','source_keypoints_camera_m'):
                np.testing.assert_array_equal(camera[key],old[stage][key])
            for key in POSE_FIELDS:
                np.testing.assert_array_equal(camera[key][~replaced],old[stage][key][~replaced])
                np.testing.assert_array_equal(camera[key][replaced],v5[stage][key][indices[replaced]])
            np.testing.assert_array_equal(robot['T_base_flange'][~replaced],old_robot['T_base_flange'][~replaced])
            np.testing.assert_array_equal(robot['gripper_sdk_position'],old_robot['gripper_sdk_position'])
            valid = robot['valid']
            np.testing.assert_allclose(robot['T_base_flange'][valid]@robot['T_flange_pinch'][valid],robot['T_base_virtual_hand'][valid],atol=2e-12,rtol=0)
            assert np.isnan(robot['T_base_flange'][~valid]).all()
            events = []
            for i in np.flatnonzero(replaced):
                np.testing.assert_array_equal(camera['T_camera_gripper'][i],camera['T_camera_gripper'][i+1])
                np.testing.assert_array_equal(robot['T_base_flange'][i],robot['T_base_flange'][i+1])
                events.append(dict(frame_index=int(camera['frame_index'][i]),from_grasp=int(camera['grasp_state'][i-1]),
                    to_grasp=int(camera['grasp_state'][i]),source_frame_index=int(camera['frame_index'][indices[i]]),
                    source_time_s=float(camera['time_s'][indices[i]]),switch_time_s=float(camera['time_s'][i]),
                    v6_flange_step_mm=float(old_robot['translation_step_mm'][i]),
                    n_v2_flange_step_mm=float(robot['translation_step_mm'][i]),
                    v6_flange_step_after_mm=float(old_robot['translation_step_mm'][i+1]),
                    n_v2_flange_step_after_mm=float(robot['translation_step_mm'][i+1]),
                    position_difference_from_v6_mm=float(np.linalg.norm(robot['position_base_m'][i]-old_robot['position_base_m'][i])*1000),
                    orientation_difference_from_v6_deg=float(Rotation.from_matrix(old_robot['rotation_base_matrix'][i].T@robot['rotation_base_matrix'][i]).magnitude()*180/np.pi)))
            summary = dict(episode=episode,stage=stage,frames=len(indices),valid_frames=int(valid.sum()),
                switch_frames=int(old[stage]['gripper_switch'].sum()),next_pose_frames=int(replaced.sum()),events=events,
                max_flange_step_mm=maximum(robot['translation_step_mm']),max_flange_rotation_step_deg=maximum(robot['rotation_step_deg']),
                max_v6_flange_step_mm=maximum(old_robot['translation_step_mm']),max_v6_flange_rotation_step_deg=maximum(old_robot['rotation_step_deg']),
                flange_steps_gt50mm=int(np.sum(robot['step_valid']&(robot['translation_step_mm']>50))),
                flange_rotations_gt30deg=int(np.sum(robot['step_valid']&(robot['rotation_step_deg']>30))),
                nonreplaced_core_poses_unchanged=True,all_controls_and_timestamps_unchanged=True,
                source_npz_sha256={str(path.relative_to(batch)):sha(path) for path in [*v5_paths,*old_paths,robot_path]},
                output_npz_sha256=dict(camera=sha(stem.with_suffix('.npz')),robot=sha(robot_stem.with_suffix('.npz'))))
            write_json(rp/f'robot_n_v2_{stage}_summary.json',summary)
            all_reports.append(summary)
        print(episode, 'done',flush=True)
    assert provenance=={p:sha(p) for p in provenance}
    report = dict(status='complete',version='n_v2',created_utc=datetime.now(timezone.utc).isoformat(),
        data_root=str(batch),source_manifest=str(manifest_path),source_manifest_sha256=sha(manifest_path),
        camera_extrinsics=str(cal),extrinsics_sha256=sha(cal),
        closing_only=args.closing_only,episode_count=len(inventory),total_frames=sum(r['frames'] for r in all_reports if r['stage']=='raw'),
        switch_frames=sum(r['switch_frames'] for r in all_reports if r['stage']=='raw'),
        replaced_switch_frames=sum(r['next_pose_frames'] for r in all_reports if r['stage']=='raw'),
        valid_frames=sum(r['valid_frames'] for r in all_reports if r['stage']=='raw'),
        independent_source_preservation=True,synthetic_boundary_checks=synthetic,source_hashes=provenance,episodes=all_reports)
    assert report['total_frames']==sum(inventory.values())
    write_json(output/'processing_report.json',report)
    shutil_cal = output/'calibration'
    shutil_cal.mkdir()
    (shutil_cal/cal.name).write_bytes(cal.read_bytes())
    rule = '仅0→1改为下一帧闭合位姿，1→0保留原V6' if args.closing_only else '0→1改为下一帧闭合位姿，1→0改为下一帧打开位姿'
    (output/'README.md').write_text(f'''# n_v2：切换帧取切换后的位姿

共{report['episode_count']}段、{report['total_frames']}帧，{report['valid_frames']}个有效动作，替换{report['replaced_switch_frames']}个切换帧。规则：{rule}。
例如闭合信号在第25帧由0变1：旧V6取第24帧位姿，n_v2取第26帧位姿。只替换第25帧完整XYZ和旋转；第26帧沿用原轨迹，所以第25/26帧目标相同。
“闭合后”指二值信号切换后的下一采集帧，不是检测手指完全闭合的时刻；夹爪命令和时间戳都保留在第25帧。
下一帧须为连续、有效、同开合状态，时间差≤0.2秒，否则保留原V6位姿并标明来源。本批共{report['switch_frames']}次切换，{report['replaced_switch_frames']}次按本版本规则替换。

camera_trajectories下是相机光学系指尖中点，robot_trajectories下是robot base的xArm7 link_eef法兰绝对目标。两者各有raw/smoothed的NPZ/CSV/JSON。
XYZ米、RPY弧度、四元数xyzw；另有_xarm_mm_rad.csv，其XYZ为毫米、姿态仍弧度。夹爪0开1关，SDK850开0关。展开RPY可超出±π，不能截断或作为轴角。
pose_hold_source_index指向同阶段V5参考；pose_replaced_with_next_frame标记本版本替换帧，pose_source_side明确next/previous/current。
原始无效帧保留NaN和掩码，禁止将无效行当作零位姿。

继承相同Sapiens2深度融合、WiLoR姿态、V5原始/平滑阶段和HumanEgo二值去抖，未重跑模型或新增滤波。
只变更切换帧；取下一帧会把部分变化提前到切换处，不保证最大跳变更小。指标与事件对照见processing_report.json。
法兰仍采用当前开合状态的工具补偿：T_base_flange=T_base_zed@T_camera_gripper@inverse(T_flange_pinch(grasp))，不能再次叠加外参或工具长度。
沿用ZED {calibration['camera']['serial']} 的选定外参和URDF工具几何；外参文件为{cal}。外参独立验证姿态{calibration['validation_error']['count']}个（{calibration['validation_status']}）；无IK/碰撞或真机验证。
本脚本不连接硬件，不发送运动。旧replay的历史V6读取schema不能直接加载本版本。
''')
    print(json.dumps({k:report[k] for k in ('status','episode_count','total_frames','valid_frames','replaced_switch_frames')},indent=2))


if __name__=='__main__':
    main()
