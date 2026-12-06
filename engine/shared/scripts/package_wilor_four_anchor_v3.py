#!/usr/bin/env python3
"""Package verified V3 joint-rotation trajectories and their V2 references."""
from pathlib import Path
import hashlib
import io
import json
import zipfile

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'new_data/wilor_four_anchor_v3'
NAME = 'HumanEgo_wilor_four_anchor_depth_fuse_v3_20260929'


def sha(value):
    return hashlib.sha256(value).hexdigest()


def main():
    qa = json.loads((DATA / 'independent_qa.json').read_text())
    visual = json.loads((DATA / 'visual_review.json').read_text())
    manifest = json.loads((DATA / 'preview/manifest.json').read_text())
    assert qa['status'] == visual['status'] == 'passed'
    assert manifest['total_frames'] == 362
    episodes = sorted(p.parent for p in DATA.glob('episode_*/orientation_comparison.npz'))
    assert len(episodes) == 3
    for ep in episodes:
        check = next(row for row in qa['episodes'] if row['episode'] == ep.name)
        for rel, digest in check['source_sha256'].items():
            assert sha((ROOT / rel).read_bytes()) == digest, rel
        for rel, digest in check['output_sha256'].items():
            assert sha((ep / rel).read_bytes()) == digest, rel
        video = next(row for row in manifest['episodes'] if row['episode'] == ep.name)
        assert sha((ep / 'orientation_comparison.npz').read_bytes()) == video['source_sha256']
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
        for variant in ('wilor_v2_raw', 'wilor_v2_smoothed'):
            for ext in ('.npz', '.csv', '.json'):
                add(ROOT / 'new_data/wilor_four_anchor_v2' / ep.name / (variant + ext))
        for filename in ('center_comparison.npz', 'summary.json'):
            add(ROOT / 'new_data/wilor_four_anchor_v2' / ep.name / filename)
        for filename in ('hand_pose_wilor_official.npz', 'sapiens2_depth_fused_actions.npz',
                         'metadata.json', 'frames.jsonl'):
            add(ROOT / 'new_data' / ep.name / filename)
    add(ROOT / 'new_data/wilor_four_anchor_v2/README.md')
    add(ROOT / 'scripts/wilor_v3_orientation_basis.json')
    for filename in ('extract_wilor_four_anchor_v3.py', 'check_wilor_four_anchor_v3.py',
                     'visualize_wilor_four_anchor_v3.py', 'plot_wilor_four_anchor_v3.py',
                     'package_wilor_four_anchor_v3.py', 'serve_hand_comparison.py',
                     'make_continuous_gripper_trajectories.py',
                     'visualize_wilor_four_anchor_v2.py', 'visualize_wilor_thumb_index.py',
                     'visualize_continuous_gripper.py', 'estimate_hand_pose_wilor.py',
                     'estimate_hand_pose_wilor_official.py'):
        add(ROOT / 'scripts' / filename)
    for rel in ('preprocess/AriaHandsTypes.py', 'preprocess/__init__.py',
                'cfg/preprocess/base/VisualKpts.yaml', 'LICENSE'):
        add(ROOT / rel)
    files['requirements.txt'] = b'numpy\nscipy\nopencv-python\nPyYAML\nmatplotlib\n'
    files['README.md'] = '''# WiLoR 四锚点融合 V3：两末节关节姿态的中间旋转

V3各stage的位置、连续开合及时间戳与对应V2完全一致，只改变姿态。
位置仍是拇指尖/IP、食指尖/DIP四点均值加旧四锚点融合的最终平移。
姿态来自保存的WiLoR MANO旋转参数，使用右手槽1。
拇指IP的相机系旋转为G@H12@H13@H14；食指DIP为G@H0@H1@H2。
H是15个非腕关节的局部旋转，G为腕部全局旋转。
两个局部旋转先沿各自父关节链换算到共同相机系，再求SO(3)最短弧中点。
不对欧拉角求算术平均，不逐帧对齐回V2，也不按开合状态切换坐标轴。

MANO规范坐标轴和原虚拟夹爪坐标轴不同，因此使用一个固定的中性姿态基变换。
该基变换来自beta=0、零关节旋转的右手MANO腕/拇MCP/食MCP位置，
采用V2同样的X=拇MCP指向食MCP、Y=腕指向两MCP中点后正交化、Z=X叉Y。
两关节旋转使用同一个固定右乘变换；中性手姿态应与V2坐标轴约定一致。
具体数值、参考点、来源哈希和诊断见V3目录内orientation_basis.json、README和比较NPZ。
这只统一坐标轴约定，没有完成真实夹爪TCP或接触垫标定。

## 轨迹点

new_data/wilor_four_anchor_v3/episode_*/wilor_v3_raw.{npz,csv,json}
new_data/wilor_four_anchor_v3/episode_*/wilor_v3_smoothed.{npz,csv,json}
new_data/wilor_four_anchor_v3/episode_*/orientation_comparison.npz
new_data/wilor_four_anchor_v2/episode_*/ 为对应V2参考。
三段102/126/134帧，共362源帧，每段原始和平滑两套。
V3平滑姿态由V3 raw重新进行sigma=100ms、前后300ms离线Gaussian SO(3)平滑，
不跨无效或超过200ms的时间缺口；位置及开合直接保留对应V2版本。
两个关节姿态差接近180度时中间旋转不稳定，具体阈值和处理见数据README。

NPZ字段：position_camera_m、rotation_matrix、quaternion_xyzw、T_camera_gripper、
gripper_open_fraction、gripper_closure_fraction、action_valid。
CSV中XYZ为x_m/y_m/z_m，四元数为qx/qy/qz/qw，RPY为roll_rad/pitch_rad/yaw_rad。
open=0闭合、1张开；closure=1-open。位置单位米，RPY弧度。
所有数据是ZED左目光学相机系（X右/Y下/Z前），不是机器人基座系。
7D=[XYZ,unwrapped RPY,closure]，10D=[XYZ,R00,R01,R10,R11,R20,R21,closure]。
纳秒时间戳NPZ/CSV为整数，JSON为字符串；无效值分别NaN/空字段/null。

## 核验及预览

independent_qa.json记录独立FK、旋转中点、编码、平滑、时间戳及文件哈希核验。
visual_review.json和preview/manifest.json记录代表帧与视频完整解码核验。
preview/index.html提供V2/V3原始和平滑对比，支持分段、慢放和逐帧。
包中有已处理数据、V2参考、保存的MANO预测和处理代码；不含原RGB/depth帧、
模型权重、模型模板或Python环境。重渲染RGB需要原episode_*/frames/。
使用保存的固定基变换重提取无需运行WiLoR模型或读取MANO模板。

从解压包根可重提取到新的结果目录（不覆盖本包数据）：

```bash
python3 scripts/extract_wilor_four_anchor_v3.py --basis-json new_data/wilor_four_anchor_v3/orientation_basis.json --output-root new_data/wilor_four_anchor_v3_reproduced
```

```bash
python3 -m pip install -r requirements.txt
sha256sum -c SHA256SUMS.txt
python3 scripts/serve_hand_comparison.py --port 8888 --directory new_data/wilor_four_anchor_v3/preview
```

提取、核验参数见对应脚本--help。未发送机器人动作。
手指弯曲会改变V3姿态；没有3D姿态真值，平滑程度和投影外观不能证明更准确。
'''.encode()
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
        for ep in episodes:
            for stage in ('raw', 'smoothed'):
                rel = f'new_data/wilor_four_anchor_v3/{ep.name}/wilor_v3_{stage}.npz'
                with np.load(io.BytesIO(z.read(NAME + '/' + rel)), allow_pickle=False) as d:
                    for key in d.files:
                        d[key]
    temp.rename(output)
    report = dict(status='verified', archive=str(output), archive_sha256=sha(output.read_bytes()),
                  archive_bytes=output.stat().st_size, members=len(files),
                  v3_trajectory_variants=6, crc_passed=True, all_member_hashes_passed=True,
                  npz_readback_passed=True)
    output.with_suffix('.verification.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
