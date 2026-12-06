#!/usr/bin/env python3
"""Package verified V5 fingertip trajectories and current binary V4 references."""
from pathlib import Path
import hashlib
import io
import json
import zipfile

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'new_data/wilor_four_anchor_v5'
NAME = 'HumanEgo_wilor_four_anchor_depth_fuse_v5_20260929'


def sha(value):
    return hashlib.sha256(value).hexdigest()


def main():
    qa = json.loads((DATA / 'independent_qa.json').read_text())
    visual = json.loads((DATA / 'visual_review.json').read_text())
    manifest = json.loads((DATA / 'preview/manifest.json').read_text())
    replay = json.loads((DATA / 'reproducibility.json').read_text())
    preservation = json.loads((DATA / 'source_preservation.json').read_text())
    assert qa['status'] == visual['status'] == 'passed'
    assert replay['status'] == preservation['status'] == 'passed'
    assert replay['generated_files'] == len(replay['files']) == 29
    for item in replay['files']:
        assert item['file_bytes_equal'] is True
        if item['path'].endswith('.npz'):
            assert item['all_array_values_and_dtype_bitwise_equal'] is True
        assert sha((DATA / item['path']).read_bytes()) == item['sha256']
    for rel, digest in {**replay['scripts'], **replay['source_inputs']}.items():
        assert sha((ROOT / rel).read_bytes()) == digest, rel
    assert preservation['before_sha256'] == preservation['after_sha256']
    assert manifest['total_frames'] == 362
    episodes = sorted(p.parent for p in DATA.glob('episode_*/center_comparison.npz'))
    assert len(episodes) == 3
    for ep in episodes:
        check = next(row for row in qa['episodes'] if row['episode'] == ep.name)
        for rel, digest in check['source_sha256'].items():
            assert sha((ROOT / rel).read_bytes()) == digest, rel
        for rel, digest in check['output_sha256'].items():
            assert sha((ep / rel).read_bytes()) == digest, rel
        video = next(row for row in manifest['episodes'] if row['episode'] == ep.name)
        assert sha((ep / 'center_comparison.npz').read_bytes()) == video['source_sha256']
        for field in ('validation', 'webm_validation'):
            assert int(video[field]['nb_read_frames']) == check['frames']
    for field in ('combined_validation', 'combined_webm_validation'):
        assert int(manifest[field]['nb_read_frames']) == 362
    assert sha((DATA / 'preview/manifest.json').read_bytes()) == visual['manifest_sha256']
    assert sha((DATA / 'preview/cases.json').read_bytes()) == visual['cases_sha256']
    for case in visual['reviewed_cases']:
        assert sha((DATA / 'preview' / case['detail']).read_bytes()) == case['image_sha256']
    panel = visual['four_panel_case']
    assert sha((DATA / 'preview' / panel['image']).read_bytes()) == panel['sha256']
    plot = visual['scientific_plot']
    assert sha((ROOT / plot['image']).read_bytes()) == plot['sha256']

    files = {}

    def add(path):
        assert path.is_file() and not path.is_symlink(), str(path)
        files[path.relative_to(ROOT).as_posix()] = path.read_bytes()

    for path in sorted(DATA.rglob('*')):
        if path.is_file() and path.name not in ('concat.txt', 'concat_webm.txt'):
            add(path)
    for ep in episodes:
        for filename in ('wilor_v4_raw.npz', 'wilor_v4_raw.csv', 'wilor_v4_raw.json',
                         'wilor_v4_smoothed.npz', 'wilor_v4_smoothed.csv', 'wilor_v4_smoothed.json'):
            add(ROOT / 'new_data/wilor_binary_gripper_v2_v3_v4/v4' / ep.name / filename)
        for filename in ('hand_pose_wilor_official.npz', 'sapiens2_depth_fused_actions.npz',
                         'metadata.json', 'frames.jsonl'):
            add(ROOT / 'new_data' / ep.name / filename)
    add(ROOT / 'new_data/wilor_four_anchor_v4/orientation_basis.json')
    for rel, digest in preservation['before_sha256'].items():
        path = (ROOT / rel).resolve()
        assert path.is_relative_to(ROOT)
        assert sha(path.read_bytes()) == digest, rel
        add(path)
    for filename in ('extract_wilor_four_anchor_v5.py', 'check_wilor_four_anchor_v5.py',
                     'visualize_wilor_four_anchor_v5.py', 'plot_wilor_four_anchor_v5.py',
                     'package_wilor_four_anchor_v5.py', 'serve_hand_comparison.py',
                     'activate_wilor_v5_remote.py',
                     'make_continuous_gripper_trajectories.py',
                     'visualize_wilor_four_anchor_v2.py', 'visualize_wilor_four_anchor_v3.py',
                     'visualize_wilor_thumb_index.py', 'visualize_continuous_gripper.py'):
        add(ROOT / 'scripts' / filename)
    for filename in ('estimate_hand_pose_wilor.py', 'estimate_hand_pose_wilor_official.py'):
        add(ROOT / 'scripts' / filename)
    for rel in ('cfg/preprocess/base/VisualKpts.yaml', 'LICENSE'):
        add(ROOT / rel)
    files['requirements.txt'] = b'numpy\nscipy\nopencv-python\nPyYAML\nmatplotlib\n'
    files['README.md'] = '''# WiLoR 四锚点深度融合 V5：两指尖中点位姿

V5 XYZ=(WiLoR MPS21右手拇指尖0+食指尖1)/2+原保存的最终depth-fuse平移。
标准21点对应4和8。位置保留模型相对几何，整体平移沿用Sapiens2二维点/ZED深度
四掌部锚点融合结果（355帧palm_depth、7帧可信tip_depth）；不重采指尖深度。
V4参考是当前二值版，其XYZ为拇指IP7与食指DIP10的中点。

MANO指尖是网格位置点，没有独立旋转参数。本版指尖坐标系继承各自末节IP/DIP
相机系全局旋转，再求最短SO(3)旋转中点，使用原固定中立夹爪基变换。
因此V5姿态与V4相同；对应stage的R、四元数、RPY和旋转诊断逐字节保留。
夹爪沿用原HumanEgo二值：grasp_state=1闭合/0张开，动作末列同grasp；
gripper_open_fraction=1-grasp，gripper_closure_fraction=grasp。两个stage开合时刻相同。

raw XYZ不新增滤波；smoothed XYZ从V5 raw独立计算sigma100ms、前后300ms
归一化高斯平滑，不跨无效样本或>200ms间隔，不重新平滑姿态或二值开合。
全部T、相对T、7D/10D动作、位置步长/速度均按V5中心更新。

轨迹：new_data/wilor_four_anchor_v5/episode_*/wilor_v5_{raw,smoothed}.{npz,csv,json}。
三段102/126/134帧，共362帧、6套、18文件。center_comparison.npz为V4/V5对照。
当前二值V4参考在new_data/wilor_binary_gripper_v2_v3_v4/v4/。
XYZ单位米，ZED左光学相机系X右/Y下/Z前；四元数xyzw，RPY外旋xyz弧度。
7D=[XYZ,unwrapped RPY,grasp]；10D=[XYZ,R00,R01,R10,R11,R20,R21,grasp]。
使用action_valid，纳秒时间戳NPZ/CSV整数、JSON字符串；无效NaN/空白/null。

preview/index.html提供同一RGB裁剪下的V4/V5原始和平滑对比、分段、慢放及逐帧。
包含处理代码、独立QA、隔离复现报告和保存的模型/融合结果，不含原RGB/depth帧、
模型权重和Python环境。只重提轨迹不需要模型；重渲染需恢复原frames/并安装FFmpeg
与FFprobe，向可视化脚本指定--ffmpeg /usr/bin/ffmpeg。

复现：python3 scripts/extract_wilor_four_anchor_v5.py --output-root new_data/v5_reproduced
预览：python3 scripts/serve_hand_comparison.py --port 8890 --directory new_data/wilor_four_anchor_v5/preview

指尖中点与末节旋转仅是虚拟夹爪位姿代理，尚非接触点/TCP标定。无3D真值，
中心偏移和外观不能证明准确度提升；本次未发送机器人动作。
'''.encode()
    # Every recorded extraction/QA source must also be included for replay.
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
        for ep in episodes:
            for stage in ('raw', 'smoothed'):
                rel = f'new_data/wilor_four_anchor_v5/{ep.name}/wilor_v5_{stage}.npz'
                with np.load(io.BytesIO(z.read(NAME + '/' + rel)), allow_pickle=False) as d:
                    for key in d.files:
                        d[key]
                    valid_counts[f'{ep.name}/{stage}'] = int(d['action_valid'].sum())
    temp.rename(output)
    report = dict(status='verified', archive=str(output), archive_sha256=sha(output.read_bytes()),
                  archive_bytes=output.stat().st_size, members=len(files),
                  v5_trajectory_variants=6, valid_actions=valid_counts,
                  crc_passed=True, all_member_hashes_passed=True, npz_readback_passed=True)
    output.with_suffix('.verification.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
