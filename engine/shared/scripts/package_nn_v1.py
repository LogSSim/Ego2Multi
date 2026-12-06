#!/usr/bin/env python3
"""Add audited model outputs/videos to nn_v1 and build one complete release ZIP."""
from __future__ import annotations

import json
from pathlib import Path
import shutil
import subprocess
import sys
import zipfile
from fractions import Fraction

import numpy as np

from prepare_oct19_robot_trajectories import sha, write_json
from visualize_wilor_thumb_index import validate_video

REPO = Path(__file__).resolve().parents[1]
BATCH = REPO / 'our_data/20261023'
VERSION = 'nn_v1'
OUT = BATCH / 'replay_upload' / VERSION
PREVIEW = BATCH / 'replay_preview_nn_v1'
FFMPEG = str(REPO / 'preours/.env/bin/ffmpeg')


def copy(source, target):
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, target)
    assert sha(source) == sha(target)


def main():
    archive = OUT.with_suffix('.zip')
    if archive.exists():
        raise FileExistsError(archive)
    manifest = json.loads((OUT / 'manifest.json').read_text())
    render = json.loads((PREVIEW / 'manifest.json').read_text())
    assert manifest['version'] == VERSION
    rows = manifest['trajectories']
    assert len(rows) == 2
    total = sum(r['frames'] for r in rows)
    assert total == render['total_frames'] == 286
    transfer = json.loads((BATCH / 'transfer_verification.json').read_text())
    assert transfer['status'] == 'passed' and transfer['local_files'] == 290
    video_checks = []
    for row, rendered in zip(rows, render['episodes']):
        number, episode, n = row['number'], row['episode'], row['frames']
        assert rendered['episode'] == episode and rendered['frames'] == n
        cache = BATCH / 'work_v6/episodes' / episode
        destination = OUT / row['directory']
        for stage in ('raw', 'smoothed'):
            path = destination / f'robot_{VERSION}_{stage}.npz'
            with np.load(path, allow_pickle=False) as z:
                assert len(z['frame_index']) == n and z['valid'].all()
                assert not z['pose_held_for_gripper_switch'].any()
                assert not z['pose_replaced_with_next_frame'].any()
                np.testing.assert_array_equal(z['pose_source_index'], np.arange(n))
        for name in ('hand_pose_wilor_official.npz', 'hand_pose_wilor_official_summary.json',
                     'hand_pose_sapiens2.npz', 'hand_pose_sapiens2_summary.json',
                     'sapiens2_depth_fused_actions.npz', 'sapiens2_depth_fused_actions.json',
                     'sapiens2_depth_fused_actions.csv'):
            copy(cache / name, destination / 'model_outputs' / name)
        for name in ('metadata.json', 'frames.jsonl'):
            copy(BATCH / 'raw/policy_data' / episode / name,
                 destination / 'capture_metadata' / name)
        hand_target = OUT / 'videos/hand' / f'episode_{number:02d}_hand_wilor.mp4'
        copy(cache / 'hand_pose_wilor_official_zed_left.mp4', hand_target)
        info = validate_video(hand_target, n, FFMPEG)
        probe = subprocess.run([str(Path(FFMPEG).with_name('ffprobe')), '-v', 'error',
            '-select_streams', 'v:0', '-show_entries', 'stream=r_frame_rate,avg_frame_rate',
            '-of', 'json', str(hand_target)], text=True, capture_output=True, check=True)
        timing = json.loads(probe.stdout)['streams'][0]
        assert Fraction(timing['avg_frame_rate']) == Fraction(timing['r_frame_rate']) == 15
        video_checks.append(dict(episode=episode, frames=n, hand_video=info, timing=timing,
                                 skeleton_video=rendered['mp4_validation']))
        copy(PREVIEW / rendered['mp4'], OUT / 'videos/skeleton' / rendered['mp4'])
        copy(PREVIEW / rendered['poster'], OUT / 'videos/posters' / rendered['poster'])
    copy(PREVIEW / 'all_skeletons.mp4', OUT / 'videos/all_skeletons.mp4')
    copy(PREVIEW / 'poster.jpg', OUT / 'videos/poster.jpg')
    for p in PREVIEW.glob('ep*_frame_*.jpg'):
        copy(p, OUT / 'videos/posters' / p.name)
    copy(PREVIEW / 'manifest.json', OUT / 'videos/render_manifest.json')
    for name in ('source_manifest.json', 'source_audit.json', 'remote_source_manifest.json',
                 'transfer_verification.json', 'processing_status.json'):
        copy(BATCH / name, OUT / 'provenance' / name)
    for name in (
        'export_nn_v1.py', 'package_nn_v1.py', 'upload_nn_v1.py', 'visualize_nn_v1.py',
        'process_our_data_models.py', 'stage_our_data_episodes.py', 'audit_policy_data_source.py',
        'check_our_data_transfer.py', 'estimate_hand_pose_wilor_official.py',
        'estimate_hand_pose_sapiens2.py', 'convert_wilor_to_robot_actions.py',
        'fuse_external_hand_2d_depth.py', 'extract_oct22_n_v5.py',
        'extract_oct22_n_v3_n_v4.py', 'package_oct22_n_v3_n_v4_replay.py',
        'prepare_oct19_robot_trajectories.py', 'make_continuous_gripper_trajectories.py',
        'visualize_oct19_replay_skeletons.py', 'visualize_oct22_n_v2.py',
        'visualize_wilor_thumb_index.py',
    ):
        copy(REPO / 'scripts' / name, OUT / 'processing_code/scripts' / name)
    copy(REPO / 'preprocess/AriaHandsTypes.py',
         OUT / 'processing_code/preprocess/AriaHandsTypes.py')
    provenance = dict(
        camera_serial='19518649', intrinsics_source='Each capture metadata/NPZ camera_matrix',
        calibration_source='20261022/zed_20261022_113447_416957/extrinsics_zed.yaml',
        calibration_sha256=sha(OUT / 'calibration/extrinsics_zed.yaml'),
        reused_previous_batch_extrinsics=True,
        camera_pose_assumption='ZED camera position and orientation unchanged since Oct22 calibration',
        camera_pose_confirmed_for_this_batch=False,
        independent_extrinsic_validation_status='insufficient_independent_poses',
        tool_mapping='Fixed nominal open URDF tool, approximately 162.140204435 mm; includes mount rotation',
        robot_commands_sent=False)
    write_json(OUT / 'calibration/provenance.json', provenance)
    write_json(OUT / 'video_validation.json', dict(status='passed', unique_frames=total,
        full_local_decode=True, episodes=video_checks,
        combined=render['combined_mp4_validation'], remote_decoded=False))
    readme = (OUT / 'README.md').read_text().replace('视频和最终ZIP由发布步骤补入。', '')
    (OUT / 'README.md').write_text(readme)
    with (OUT / 'README.md').open('a') as f:
        f.write('''

整段可视化：videos/all_skeletons.mp4；videos/skeleton/ 为两条独立四联骨架视频，
videos/hand/ 为 WiLoR 手部叠加视频。四联图包括原 RGB、放大 RGB、Sapiens2 2D 和融合骨架/HumanEgo 姿态轴。
品红为 raw 中点，白色为 smoothed 中点/姿态轴，均来自本包保存轨迹，没有可视化额外平滑。
model_outputs/ 保留 Sapiens2/WiLoR 骨架和原深度融合结果；capture_metadata/ 保存逐帧映射和内参。
provenance/ 保存原始源文件的 SHA-256 清单、源审计和远程传输一致性记录。
处理代码位于 processing_code/，模型权重和原始 RGB/深度帧不包含在此结果包中。
沿用 10 月 22 日外参，假设本次相机位置/朝向未移动；同序列号和内参一致不证明外参有效。
第一段 raw 有 4 次法兰帧间位移超过 50mm，最大 70.83mm；第二段最大 25.12mm。
默认 smoothed 两段最大步长为 13.59/12.68mm，最大转角为 5.59/4.29°。
''')
    manifest.update(videos=dict(combined='videos/all_skeletons.mp4',
        skeleton_directory='videos/skeleton', hand_directory='videos/hand', full_local_decode=True),
        source_transfer_verified=True, camera_calibration_provenance='calibration/provenance.json')
    manifest['files'] = {p.relative_to(OUT).as_posix(): dict(bytes=p.stat().st_size, sha256=sha(p))
        for p in sorted(OUT.rglob('*')) if p.is_file() and p.name not in ('manifest.json', 'SHA256SUMS.txt')}
    write_json(OUT / 'manifest.json', manifest)
    paths = sorted(p for p in OUT.rglob('*') if p.is_file() and p.name != 'SHA256SUMS.txt')
    (OUT / 'SHA256SUMS.txt').write_text(''.join(f'{sha(p)}  {p.relative_to(OUT)}\n' for p in paths))
    for flags in ([], ['--raw']):
        subprocess.run([sys.executable, str(OUT / 'read_trajectories.py'), *flags], check=True)
    subprocess.run(['sha256sum', '-c', '--quiet', 'SHA256SUMS.txt'], cwd=OUT, check=True)
    with zipfile.ZipFile(archive, 'w', compression=zipfile.ZIP_DEFLATED) as z:
        for path in sorted(OUT.rglob('*')):
            if path.is_file():
                z.write(path, VERSION + '/' + path.relative_to(OUT).as_posix())
        assert z.testzip() is None
    digest = sha(archive)
    archive.with_suffix('.zip.sha256').write_text(f'{digest}  {archive.name}\n')
    report = dict(status='complete', archive=str(archive), archive_sha256=digest,
                  archive_bytes=archive.stat().st_size, files=len(paths)+1, frames=total,
                  local_video_full_decode=True, remote_uploaded=False)
    write_json(BATCH / 'replay_upload/nn_v1_package_validation.json', report)
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
