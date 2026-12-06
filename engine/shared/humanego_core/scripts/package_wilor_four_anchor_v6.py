#!/usr/bin/env python3
"""Package V6 only after numerical, visual, preservation and replay QA pass."""
from __future__ import annotations

import hashlib
import io
import json
from pathlib import Path
import zipfile

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'new_data/wilor_four_anchor_v6'
NAME = 'HumanEgo_wilor_four_anchor_depth_fuse_v6_20260929'


def sha(value):
    return hashlib.sha256(value).hexdigest()


def assert_hash(path, expected):
    assert sha(Path(path).read_bytes()) == expected, str(path)


def main():
    qa = json.loads((DATA / 'independent_qa.json').read_text())
    visual = json.loads((DATA / 'visual_review.json').read_text())
    manifest = json.loads((DATA / 'preview/manifest.json').read_text())
    cases = json.loads((DATA / 'preview/cases.json').read_text())
    replay = json.loads((DATA / 'reproducibility.json').read_text())
    preservation = json.loads((DATA / 'source_preservation.json').read_text())
    summary = json.loads((DATA / 'summary.json').read_text())
    assert qa['status'] == visual['status'] == replay['status'] == preservation['status'] == 'passed'
    assert qa['unique_frames'] == summary['unique_frames'] == manifest['total_frames'] == 362
    assert qa['variants'] == summary['trajectory_variants'] == 6
    assert summary['trajectory_files'] == 18 and summary['unique_switch_events'] == 6
    assert summary['hold_duration_frames'] == 1 and summary['gripper_mode'] == 'binary'
    assert replay['generated_files'] == len(replay['files']) == 28
    assert replay['source_input_files'] == len(replay['source_inputs']) == 24
    assert replay['npz_files'] == 9
    for item in replay['files']:
        assert item['file_bytes_equal'] is True
        if item['path'].endswith('.npz'):
            assert item['all_array_values_and_dtype_bitwise_equal'] is True
        assert_hash(DATA / item['path'], item['sha256'])
    for rel, digest in {**replay['scripts'], **replay['source_inputs']}.items():
        assert_hash(ROOT / rel, digest)
    assert preservation['before_sha256'] == preservation['after_sha256'] == replay['source_inputs']
    episodes = sorted(p.parent for p in DATA.glob('episode_*/comparison.npz'))
    assert len(episodes) == 3
    assert [row['frames'] for row in qa['episodes']] == [102, 126, 134]
    for ep in episodes:
        check = next(row for row in qa['episodes'] if row['episode'] == ep.name)
        for rel, digest in check['source_sha256'].items():
            assert_hash(ROOT / rel, digest)
        for rel, digest in check['output_sha256'].items():
            assert_hash(ep / rel, digest)
        video = next(row for row in manifest['episodes'] if row['episode'] == ep.name)
        assert_hash(ep / 'comparison.npz', video['source_sha256'])
        assert video['frames'] == check['frames']
        for field in ('validation', 'webm_validation'):
            assert int(video[field]['nb_read_frames']) == check['frames']
    for field in ('combined_validation', 'combined_webm_validation'):
        assert int(manifest[field]['nb_read_frames']) == 362
    assert len(cases) == 18
    for case in cases:
        assert_hash(DATA / 'preview' / case['image'], case['image_sha256'])
        assert_hash(DATA / 'preview' / case['detail'], case['detail_sha256'])
    assert_hash(DATA / 'preview/manifest.json', visual['manifest_sha256'])
    assert_hash(DATA / 'preview/cases.json', visual['cases_sha256'])
    assert len(visual['video_sha256']) == 8
    for filename, digest in visual['video_sha256'].items():
        assert_hash(DATA / 'preview' / filename, digest)
    for directory in (DATA, DATA / 'preview'):
        assert_hash(directory / 'switch_rejoin_metrics.json', visual['switch_rejoin_metrics_sha256'])
    # The visual checker writes hashes for every reviewed artifact. Bind them
    # again when creating the archive so changed previews cannot reuse old QA.
    assert len(visual['reviewed_cases']) == 18
    for case in visual['reviewed_cases']:
        assert_hash(DATA / 'preview' / case['detail'], case['image_sha256'])
        assert_hash(DATA / case['episode'] / 'comparison.npz', case['source_sha256'])
    panel = visual['four_panel_case']
    assert_hash(DATA / 'preview' / panel['image'], panel['sha256'])
    for field in ('scientific_plot', 'switch_rejoin_plot'):
        plot = visual[field]
        assert_hash(ROOT / plot['image'], plot['sha256'])

    files = {}

    def add(path):
        assert path.is_file() and not path.is_symlink(), str(path)
        files[path.relative_to(ROOT).as_posix()] = path.read_bytes()

    for path in sorted(DATA.rglob('*')):
        if path.is_file() and path.name not in ('concat.txt', 'concat_webm.txt'):
            add(path)
    for rel, digest in preservation['before_sha256'].items():
        path = ROOT / rel
        assert_hash(path, digest)
        add(path)
    for filename in ('extract_wilor_four_anchor_v6.py', 'check_wilor_four_anchor_v6.py',
                     'replay_wilor_four_anchor_v6.py', 'visualize_wilor_four_anchor_v6.py',
                     'plot_wilor_four_anchor_v6.py', 'package_wilor_four_anchor_v6.py',
                     'serve_hand_comparison.py', 'activate_wilor_v6_remote.py',
                     'upload_verified_hand_release.py', 'make_continuous_gripper_trajectories.py',
                     'visualize_wilor_four_anchor_v2.py', 'visualize_wilor_four_anchor_v3.py',
                     'visualize_wilor_thumb_index.py', 'visualize_continuous_gripper.py'):
        add(ROOT / 'scripts' / filename)
    for rel in ('cfg/preprocess/base/VisualKpts.yaml', 'LICENSE'):
        add(ROOT / rel)
    files['requirements.txt'] = b'numpy\nscipy\nopencv-python\nPyYAML\nmatplotlib\n'
    files['README.md'] = '''# WiLoR 四锚点深度融合 V6：二值开合切换单帧保持位姿

V6以保存的V5 raw/smoothed各自输出为输入。仅在最终HumanEgo二值夹爪指令
0→1或1→0的切换帧，复制上一输出帧的XYZ及完整姿态；指令仍使用当前0/1。
下一非切换帧恢复对应V5 stage原位姿。无新增平滑，无模型推理或深度重采样。
其余核心位姿帧、二值标签、时间戳、有效掩码、源骨架/MANO及融合诊断保留V5。
hold仅适用于相邻完整位姿有效且0<dt≤200ms，不跨无效帧或长时间间隔。
当前三段各2事件，共6事件；raw/smoothed两套分别保持，切换帧位移和转角为0。

V5 XYZ为WiLoR右手拇指尖与食指尖3D平均，加原Sapiens2＋ZED深度四掌部锚点
融合平移。V5姿态为两指末节IP/DIP的全局旋转最短SO(3)中点与固定夹爪基变换。
V5 raw未新增XYZ平滑；V5 smoothed已有sigma100ms、±300ms高斯XYZ平滑，
以及对应保存的姿态平滑。V6在这些stage输出之后执行hold，防止滤波破坏保持帧。

轨迹在new_data/wilor_four_anchor_v6/episode_*/wilor_v6_{raw,smoothed}.{npz,csv,json}。
三段102/126/134帧，共362帧、6套轨迹、18文件。保留全部帧，使用action_valid。
夹爪grasp_state、closure与动作末列：1闭合/0张开；open_fraction=1-grasp。
XYZ单位米，ZED左光学相机系X右/Y下/Z前；四元数xyzw，RPY外旋xyz弧度。
7D=[XYZ,unwrapped RPY,grasp]；10D=[XYZ,R00,R01,R10,R11,R20,R21,grasp]。
纳秒时间戳NPZ/CSV为整数，JSON为字符串；无效数值NaN/空白/null。

pose_held_for_gripper_switch标明保持帧，gripper_switch标明二值切换，
pose_hold_source_index是对应V5数组索引。源骨架诊断始终对应当前源帧，并未保持。
T_first_gripper、7D/10D动作、步长/速度、V6 raw参考及平滑变化已更新。
source_v5_*为历史V5跨版本诊断；position_change_from_v5_m与
orientation_change_from_v5_deg描述实际V6改动。

preview/index.html比较V5/V6 raw/smoothed，提供三段/合并视频、慢放、逐帧、
6事件的前一帧/切换帧/恢复帧图片，以及轨迹/恢复步长图和数值事件报告。
每个method使用独立位置与旋转；虚拟夹爪几何尺寸仅作显示。
独立numeric QA、visual QA、source preservation和隔离重放均已通过。
隔离重放只使用包内24份V5/frame输入及提取/helper，28生成文件逐字节相同，
9个NPZ全部数组dtype、shape、字节相同。包内SHA256SUMS覆盖所有其他成员。

复现：python3 scripts/extract_wilor_four_anchor_v6.py --output-root new_data/v6_reproduced
隔离核对：python3 scripts/replay_wilor_four_anchor_v6.py
数字核对：python3 scripts/check_wilor_four_anchor_v6.py
预览：python3 scripts/serve_hand_comparison.py --port 8891 --directory new_data/wilor_four_anchor_v6/preview

包含处理/核对/上传脚本与最小保存输入，不含原RGB/depth帧、模型权重和环境。
重提轨迹不需要模型；重渲染需恢复原frames中图像并安装FFmpeg及FFprobe。
单帧保持只保证切换采样帧位姿不变，下一帧恢复V5的步长可能更大；不能证明
整个物理开合过程更平滑，也不保证真机执行期间一直保持。保留未标定基座/TCP
的相机位姿；本次没有发送机器人动作。
'''.encode('utf-8')
    for ep in episodes:
        check = next(row for row in qa['episodes'] if row['episode'] == ep.name)
        assert set(check['source_sha256']).issubset(files), 'Missing QA input from package'
    files['SHA256SUMS.txt'] = ''.join(f'{sha(value)}  {rel}\n' for rel, value in sorted(files.items())).encode()
    output = ROOT / 'new_data/exports' / (NAME + '.zip')
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        raise FileExistsError(output)
    temp = output.with_suffix('.zip.part')
    with zipfile.ZipFile(temp, 'w', zipfile.ZIP_DEFLATED, compresslevel=6) as z:
        for rel, value in sorted(files.items()):
            z.writestr(NAME + '/' + rel, value)
    with zipfile.ZipFile(temp) as z:
        assert z.testzip() is None
        assert len(z.namelist()) == len(files)
        for rel, value in files.items():
            assert sha(z.read(NAME + '/' + rel)) == sha(value), rel
        valid_counts = {}
        frame_counts = {}
        for ep in episodes:
            for stage in ('raw', 'smoothed'):
                rel = f'new_data/wilor_four_anchor_v6/{ep.name}/wilor_v6_{stage}.npz'
                with np.load(io.BytesIO(z.read(NAME + '/' + rel)), allow_pickle=False) as d:
                    for key in d.files:
                        d[key]
                    key = f'{ep.name}/{stage}'
                    valid_counts[key] = int(d['action_valid'].sum())
                    frame_counts[key] = len(d['frame_index'])
        assert sum(frame_counts.values()) == sum(valid_counts.values()) == 724
    temp.rename(output)
    report = dict(status='verified', archive=str(output), archive_sha256=sha(output.read_bytes()),
                  archive_bytes=output.stat().st_size, members=len(files), unique_frames=362,
                  v6_trajectory_variants=6, v6_trajectory_files=18,
                  valid_actions=valid_counts, frame_counts=frame_counts,
                  crc_passed=True, all_member_hashes_passed=True, npz_readback_passed=True)
    output.with_suffix('.verification.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
