#!/usr/bin/env python3
"""Package verified V4 joint-midpoint trajectories and V3 references."""
from pathlib import Path
import hashlib
import io
import json
import zipfile

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'new_data/wilor_four_anchor_v4'
NAME = 'HumanEgo_wilor_four_anchor_depth_fuse_v4_20260929'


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
    assert replay['outputs_bitwise_identical'] is True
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
        for filename in ('wilor_v3_raw.npz', 'wilor_v3_raw.csv', 'wilor_v3_raw.json',
                         'wilor_v3_smoothed.npz', 'wilor_v3_smoothed.csv', 'wilor_v3_smoothed.json',
                         'orientation_comparison.npz', 'summary.json'):
            add(ROOT / 'new_data/wilor_four_anchor_v3' / ep.name / filename)
        for filename in ('hand_pose_wilor_official.npz', 'sapiens2_depth_fused_actions.npz',
                         'metadata.json', 'frames.jsonl'):
            add(ROOT / 'new_data' / ep.name / filename)
    for filename in ('README.md', 'orientation_basis.json', 'fk_audit.json'):
        add(ROOT / 'new_data/wilor_four_anchor_v3' / filename)
    for rel, digest in preservation['before_sha256'].items():
        path = (ROOT / rel).resolve()
        assert path.is_relative_to(ROOT)
        assert sha(path.read_bytes()) == digest, rel
        add(path)
    for filename in ('extract_wilor_four_anchor_v4.py', 'check_wilor_four_anchor_v4.py',
                     'visualize_wilor_four_anchor_v4.py', 'plot_wilor_four_anchor_v4.py',
                     'package_wilor_four_anchor_v4.py', 'serve_hand_comparison.py',
                     'make_continuous_gripper_trajectories.py',
                     'visualize_wilor_four_anchor_v2.py', 'visualize_wilor_four_anchor_v3.py',
                     'visualize_wilor_thumb_index.py', 'visualize_continuous_gripper.py'):
        add(ROOT / 'scripts' / filename)
    for filename in ('estimate_hand_pose_wilor.py', 'estimate_hand_pose_wilor_official.py'):
        add(ROOT / 'scripts' / filename)
    for rel in ('cfg/preprocess/base/VisualKpts.yaml', 'LICENSE'):
        add(ROOT / rel)
    files['requirements.txt'] = b'numpy\nscipy\nopencv-python\nPyYAML\nmatplotlib\n'
    files['README.md'] = '''# WiLoR 四锚点深度融合 V4：IP/DIP关节中心

V4将XYZ改为拇指IP和食指DIP两关节的3D中点，姿态和连续开合逐字节沿用对应V3版本。
WiLoR MPS21右手槽1中，拇指IP索引7、食指DIP索引10；标准21点编号为3和7。
新中心=(WiLoR关节点7 + WiLoR关节点10)/2 + 保存的四锚点融合最终translation_offset_m。
不是在两点2D中点上重新读取深度；关节几何来自WiLoR，统一平移沿用既有
Sapiens2二维点/ZED深度的四掌部锚点融合结果，包括355帧palm_depth和7帧可信tip_depth分支。
相同帧下，V3中心=mean(thumb_tip,thumb_IP,index_tip,index_DIP)+同一平移。

V4姿态来自V3：WiLoR MANO拇指IP/食指DIP沿父关节链转为相机系旋转，
求最短SO(3)旋转路径的中点，使用同一个固定中立手部基变换对应虚拟夹爪坐标轴。
没有重新平均欧拉角，没有重复旋转/开合平滑，没有按0/1开合切换中心。
V4 raw XYZ不加时序平滑；smoothed XYZ从V4 raw独立计算sigma100ms、
前后300ms离线高斯窗口，不跨无效或超过200ms间隔。
对应V3 raw/smoothed的R、四元数、RPY、连续open/closure分别直接保留。
所有完整变换、相对变换、7D/10D动作、平移步长与速度按V4位置更新。

## 处理后的轨迹点

new_data/wilor_four_anchor_v4/episode_*/wilor_v4_raw.{npz,csv,json}
new_data/wilor_four_anchor_v4/episode_*/wilor_v4_smoothed.{npz,csv,json}
new_data/wilor_four_anchor_v4/episode_*/center_comparison.npz
new_data/wilor_four_anchor_v3/episode_*/ 为对应V3参考。
三段分别102/126/134帧，共362源帧，三段各原始/平滑两套，共六套。
NPZ字段：position_camera_m、rotation_matrix、quaternion_xyzw、T_camera_gripper、
gripper_open_fraction、gripper_closure_fraction、action_valid。
CSV中XYZ为x_m/y_m/z_m，四元数为qx/qy/qz/qw；open=0闭合/1张开，closure=1-open。
XYZ是ZED左目光学相机系（X右/Y下/Z前），单位米；四元数xyzw，RPY外旋xyz、弧度。
7D=[XYZ,unwrapped RPY,closure]，10D=[XYZ,R00,R01,R10,R11,R20,R21,closure]。
使用action_valid。纳秒时间戳NPZ/CSV为整数、JSON为字符串；无效值NaN/空字段/null。

## 核验与预览

独立QA检查关节点映射、融合平移、XYZ平滑、逐字节姿态/开合保留、变换与全部导出。
preview/index.html显示V3/V4原始及平滑对比；可分段、慢放及逐帧查看。
包包含V4成果、V3参考、保存的WiLoR/深度融合输出及代码，不含原RGB/depth帧、
模型权重或Python环境。重提取不需要运行模型；重新渲染需要补回原episode_*/frames/。
重新渲染还需安装FFmpeg及FFprobe，并向可视化脚本指定--ffmpeg /usr/bin/ffmpeg，
包中不含原preours/.env/bin/ffmpeg运行环境。

```bash
python3 -m pip install -r requirements.txt
sha256sum -c SHA256SUMS.txt
python3 scripts/extract_wilor_four_anchor_v4.py --output-root new_data/wilor_four_anchor_v4_reproduced
python3 scripts/serve_hand_comparison.py --port 8889 --directory new_data/wilor_four_anchor_v4/preview
```

IP/DIP骨架中点是实验性的几何中心，不是可见指腹接触点或已标定的夹爪TCP。
位置偏移随手指弯曲而改变；无3D真值，轨迹平滑和投影外观不能证明准确度提升。
相机到机器人基座、TCP及实际夹爪量程仍需标定，本次未发送机器人动作。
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
                rel = f'new_data/wilor_four_anchor_v4/{ep.name}/wilor_v4_{stage}.npz'
                with np.load(io.BytesIO(z.read(NAME + '/' + rel)), allow_pickle=False) as d:
                    for key in d.files:
                        d[key]
                    valid_counts[f'{ep.name}/{stage}'] = int(d['action_valid'].sum())
    temp.rename(output)
    report = dict(status='verified', archive=str(output), archive_sha256=sha(output.read_bytes()),
                  archive_bytes=output.stat().st_size, members=len(files),
                  v4_trajectory_variants=6, valid_actions=valid_counts,
                  crc_passed=True, all_member_hashes_passed=True, npz_readback_passed=True)
    output.with_suffix('.verification.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
