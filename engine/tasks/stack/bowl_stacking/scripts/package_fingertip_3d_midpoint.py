#!/usr/bin/env python3
"""Package only the current fingertip 3D midpoint experiment and its inputs."""
from __future__ import annotations

import hashlib
import io
import json
from pathlib import Path
import zipfile

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
NAME = 'HumanEgo_fingertip_3d_midpoint_20260929'
DATA = ROOT / 'new_data/fingertip_3d_midpoint'
TRAJECTORIES = ROOT / 'new_data/fingertip_3d_midpoint_trajectories'
VARIANTS = ('center_raw','center_xyz_smoothed','patch_raw','patch_xyz_smoothed')


def sha(value):
    return hashlib.sha256(value).hexdigest()


def main():
    qa = json.loads((DATA/'independent_qa.json').read_text())
    packet_qa = json.loads((TRAJECTORIES/'independent_export_qa.json').read_text())
    manifest = json.loads((DATA/'preview/manifest.json').read_text())
    assert qa['status'] == packet_qa['status'] == 'passed'
    for ep in qa['episodes']:
        digest = sha((DATA/ep['episode']/'fingertip_3d_midpoint.npz').read_bytes())
        assert digest == ep['output_sha256']
        video = next(row for row in manifest['episodes'] if row['episode'] == ep['episode'])
        assert digest == video['source_sha256']
    files = {}
    for directory in (DATA, TRAJECTORIES):
        for p in sorted(directory.rglob('*')):
            if p.is_file() and p.name not in ('concat.txt','concat_webm.txt'):
                assert not p.is_symlink()
                files[p.relative_to(ROOT).as_posix()] = p.read_bytes()
    scripts = [
        'extract_fingertip_3d_midpoint.py','check_fingertip_3d_midpoint.py',
        'visualize_fingertip_3d_midpoint.py','export_fingertip_3d_midpoint_trajectories.py',
        'plot_fingertip_3d_midpoint.py','check_fingertip_3d_midpoint_trajectories.py',
        'package_fingertip_3d_midpoint.py','export_midpoint_depth_trajectories.py',
        'extract_sapiens2_3d_trajectories.py','make_continuous_gripper_trajectories.py',
        'visualize_continuous_gripper.py','visualize_wilor_thumb_index.py','serve_hand_comparison.py',
    ]
    for name in scripts:
        p = ROOT/'scripts'/name
        files[p.relative_to(ROOT).as_posix()] = p.read_bytes()
    for rel in ('cfg/preprocess/base/VisualKpts.yaml','LICENSE'):
        p = ROOT/rel
        if p.exists(): files[rel] = p.read_bytes()
    for ep in qa['episodes']:
        episode = ep['episode']
        for name in ('hand_pose_sapiens2.npz','sapiens2_depth_fused_actions.npz',
                     'wilor_robot_actions.npz','metadata.json','frames.jsonl'):
            p = ROOT/'new_data'/episode/name
            files[p.relative_to(ROOT).as_posix()] = p.read_bytes()
        p = ROOT/'new_data/model_gripper_comparison'/episode/'wilor_raw.npz'
        files[p.relative_to(ROOT).as_posix()] = p.read_bytes()
    files['requirements.txt'] = b'numpy\nscipy\nopencv-python\nPyYAML\nmatplotlib\n'
    files['README.md'] = '''# 两个指尖各自反投影，再平均3D：实验包

本次位置计算：Sapiens2-1B标准21点thumb[4]/index[8]各自的2D像素，
在每个指尖处取对齐的ZED光学深度，P_i=Z_i K^-1[u_i,v_i,1]，
位置=(P_thumb+P_index)/2。没有在两指间隙的2D中点采深度。
两个指尖深度均有效才输出位置；无效保留缺失，不回退至模型、插值或填充。

## 轨迹和可视化

- new_data/fingertip_3d_midpoint/：原位置对照、两指采样数据、完整来源SHA和独立核验。
- new_data/fingertip_3d_midpoint/preview/index.html：三列原始对比、慢放/逐帧/片段选择和代表RGB-depth帧。
- new_data/fingertip_3d_midpoint_trajectories/episode_*/：12套完整轨迹，NPZ/CSV/JSON。

每段center_raw与center_xyz_smoothed使用每tip单像素深度；patch_raw和patch_xyz_smoothed
使用每tip完整7×7有效邻域的中位数。xyz_smoothed只改变位置，沿用保存的
离线高斯σ100ms、前后300ms、不跨缺失或>200ms采样间隔。姿态和连续开合
在全部方案中保持原WiLoR值；视频只显示原始位置。

XYZ为ZED左目光学相机系，米；RPY外旋xyz弧度，四元数xyzw。
开口比例0闭合/1张开，closure反向；尚未标定真实夹爪量程。
T_camera_gripper为相机系虚拟末端位姿，没有机器人基座/TCP标定。
请检查position_valid/rotation_valid/aperture_valid/action_valid和invalid_reason。
数值有效不能保证指尖深度来自手指，遮挡、边缘和背景污染仍需观察；没有3D真值。

## 运行

包中保留HumanEgo相对目录布局；不包含原frames/、权重或Python环境。
已有轨迹和视频可直接看。重做提取、原深度独立核验和RGB渲染须补回原frames/。

```bash
python3 -m pip install -r requirements.txt
sha256sum -c SHA256SUMS.txt
python3 scripts/export_fingertip_3d_midpoint_trajectories.py
python3 scripts/serve_hand_comparison.py --port 8885 --directory new_data/fingertip_3d_midpoint/preview
```

打开http://127.0.0.1:8885/；FFmpeg和ffprobe需另安装，重渲染用
python3 scripts/visualize_fingertip_3d_midpoint.py --ffmpeg /path/to/ffmpeg。
export_midpoint_depth_trajectories.py仅作为通用旋转编码/文件辅助函数依赖；
新导出入口为export_fingertip_3d_midpoint_trajectories.py。
'''.encode()
    sums = ''.join(f'{sha(value)}  {rel}\n' for rel,value in sorted(files.items()))
    files['SHA256SUMS.txt'] = sums.encode()
    folder = ROOT/'new_data/exports'
    folder.mkdir(parents=True,exist_ok=True)
    output = folder/(NAME+'.zip')
    if output.exists():
        raise FileExistsError('Preserve existing package: '+str(output))
    temporary = output.with_suffix('.zip.part')
    with zipfile.ZipFile(temporary,'w',zipfile.ZIP_DEFLATED,compresslevel=6) as z:
        for rel,value in sorted(files.items()): z.writestr(NAME+'/'+rel,value)
    with zipfile.ZipFile(temporary) as z:
        assert z.testzip() is None
        assert len(z.namelist()) == len(files)
        for rel,value in files.items(): assert sha(z.read(NAME+'/'+rel)) == sha(value)
        for ep in qa['episodes']:
            for variant in VARIANTS:
                rel=f'new_data/fingertip_3d_midpoint_trajectories/{ep["episode"]}/{variant}.npz'
                with np.load(io.BytesIO(z.read(NAME+'/'+rel)),allow_pickle=False) as packet:
                    assert len(packet['frame_index']) == ep['frames']
                    for key in packet.files: packet[key]
    temporary.rename(output)
    report=dict(archive=str(output),archive_bytes=output.stat().st_size,
        archive_sha256=sha(output.read_bytes()),members=len(files),trajectory_variants=12,
        crc_passed=True,all_member_sha256_passed=True,npz_readback_passed=True,
        source_qa_video_sha_agree=True)
    output.with_suffix('.verification.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2))


if __name__=='__main__':
    main()
