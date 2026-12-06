#!/usr/bin/env python3
"""Package only the current multi-palm-anchor fusion experiment and its inputs."""
from __future__ import annotations

import hashlib
import io
import json
from pathlib import Path
import zipfile

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
NAME = 'HumanEgo_palm_anchor_fusion_20260929'
DATA = ROOT / 'new_data/palm_anchor_fusion'
TRAJECTORIES = ROOT / 'new_data/palm_anchor_trajectories'
VARIANTS = ('multi_raw','multi_xyz_smoothed')


def sha(value):
    return hashlib.sha256(value).hexdigest()


def main():
    qa = json.loads((DATA/'independent_qa.json').read_text())
    packet_qa = json.loads((TRAJECTORIES/'independent_export_qa.json').read_text())
    manifest = json.loads((DATA/'preview/manifest.json').read_text())
    review = json.loads((DATA/'depth_surface_review.json').read_text())
    assert qa['status'] == packet_qa['status'] == 'passed'
    assert review['reviewed_frames'] == len(review['frames']) == 11
    for frame in review['frames']:
        assert sha((DATA/frame['episode']/'palm_anchor_fusion.npz').read_bytes()) == frame['source_output_sha256']
        assert sha((DATA/frame['image']).read_bytes()) == frame['image_sha256']
    assert packet_qa['outputs'] == len(qa['episodes']) * len(VARIANTS) == 6
    for sequence in packet_qa['sequences']:
        path = TRAJECTORIES/sequence['episode']/(sequence['variant']+'.npz')
        assert sequence['variant'] in VARIANTS
        assert sha(path.read_bytes()) == sequence['output_sha256']
    for ep in qa['episodes']:
        digest = sha((DATA/ep['episode']/'palm_anchor_fusion.npz').read_bytes())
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
        'extract_palm_anchor_fusion.py','check_palm_anchor_fusion.py',
        'visualize_palm_anchor_fusion.py','export_palm_anchor_trajectories.py',
        'check_palm_anchor_trajectories.py','plot_palm_anchor_fusion.py',
        'review_palm_anchor_fusion.py',
        'package_palm_anchor_fusion.py','export_midpoint_depth_trajectories.py',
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
                     'wilor_robot_actions.npz','hand_pose_wilor_official.npz','metadata.json','frames.jsonl'):
            p = ROOT/'new_data'/episode/name
            files[p.relative_to(ROOT).as_posix()] = p.read_bytes()
        p = ROOT/'new_data/model_gripper_comparison'/episode/'wilor_raw.npz'
        files[p.relative_to(ROOT).as_posix()] = p.read_bytes()
    files['requirements.txt'] = b'numpy\nscipy\nopencv-python\nPyYAML\nmatplotlib\n'
    files['README.md'] = '# 掌部多点深度＋WiLoR相对指尖几何：实验包\n\n使用Sapiens2手腕与五个指根2D坐标，在每个锚点取对齐的ZED光学深度并反投影。\n每个锚点计算观测3D减去对应WiLoR骨架关节的平移；剔除不一致的平移，\n用通过一致性筛选的掌部点估计共同平移，应用于WiLoR两个指尖的3D中点。\n只修正整只手的平移，R、手型、尺度和连续开合保留原WiLoR值。\nSapiens2标准21与WiLoR MPS21关节顺序不同，精确映射和筛选阈值见数据README。\n\n## 文件\n\n- new_data/palm_anchor_fusion/：新方案与原融合对照、各锚点观测和一致性诊断、独立QA、表面审查、视频。\n- new_data/palm_anchor_fusion/preview/index.html：原融合／新多点raw／新多点仅XYZ平滑，慢放、逐帧与分段选择。\n- new_data/palm_anchor_trajectories/episode_*/：三段各multi_raw、multi_xyz_smoothed两套，共六套NPZ/CSV/JSON。\n- scripts/：提取、独立核验、可视化、导出与打包代码。\n\nXYZ为ZED左目光学相机系（X右/Y下/Z前），米。RPY为外旋xyz弧度，四元数xyzw。\nT_camera_gripper变换虚拟夹爪坐标到相机系，尚无机器人基座/TCP变换。\n连续开口0闭合/1张开，closure反向；没有实际夹爪量程标定。\n无效帧保留NaN和有效掩码，不回退、插值或前向填补。\nXYZ平滑沿用σ100ms、前后300ms、不跨无效帧或>200ms间隔的离线高斯窗口；\nR和开合不平滑。视频明确区分raw与XYZ-smoothed。\n\n多点一致性描述数值支持，不代表真实手部身份或物理精度。\n深度来自可见表面，WiLoR点是骨架关节，存在厚度偏差；共同背景或物体采样仍可能通过一致性。\n没有3D真值，不能仅凭连续帧更多、贴图更好或离原融合近声称更准确。\n\n## 运行\n\n包保留HumanEgo相对布局，包含已推理的Sapiens2/WiLoR输入和小型元数据；\n不包含原frames/、权重或Python环境。已有轨迹和视频可直接使用。\n重新提取、核验原深度或重渲染RGB需补回原采集frames/。\n\n```bash\npython3 -m pip install -r requirements.txt\nsha256sum -c SHA256SUMS.txt\npython3 scripts/export_palm_anchor_trajectories.py\npython3 scripts/check_palm_anchor_trajectories.py\npython3 scripts/serve_hand_comparison.py --port 8886 --directory new_data/palm_anchor_fusion/preview\n```\n\n打开http://127.0.0.1:8886/；重渲染视频需另外安装FFmpeg/ffprobe，显式指定本机路径：\npython3 scripts/visualize_palm_anchor_fusion.py --ffmpeg /path/to/ffmpeg。\nexport_midpoint_depth_trajectories.py仅用作通用旋转编码与文件辅助函数的依赖；\n本次导出入口是export_palm_anchor_trajectories.py。\n'.encode()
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
                rel=f'new_data/palm_anchor_trajectories/{ep["episode"]}/{variant}.npz'
                with np.load(io.BytesIO(z.read(NAME+'/'+rel)),allow_pickle=False) as packet:
                    assert len(packet['frame_index']) == ep['frames']
                    for key in packet.files: packet[key]
    temporary.rename(output)
    report=dict(archive=str(output),archive_bytes=output.stat().st_size,
        archive_sha256=sha(output.read_bytes()),members=len(files),trajectory_variants=6,
        crc_passed=True,all_member_sha256_passed=True,npz_readback_passed=True,
        source_qa_video_sha_agree=True)
    output.with_suffix('.verification.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2))


if __name__=='__main__':
    main()
