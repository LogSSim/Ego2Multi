#!/usr/bin/env python3
"""Package the selected depth-fuse v2 center experiment with v1 references."""
from pathlib import Path
import hashlib
import io
import json
import zipfile

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
NAME = 'HumanEgo_wilor_four_anchor_depth_fuse_v2_20260929'
DATA = ROOT/'new_data/wilor_four_anchor_v2'
VARIANTS = ('wilor_v2_raw', 'wilor_v2_smoothed')


def sha(value):
    return hashlib.sha256(value).hexdigest()


def main():
    qa = json.loads((DATA/'independent_qa.json').read_text())
    manifest = json.loads((DATA/'preview/manifest.json').read_text())
    visual_review = json.loads((DATA/'visual_review.json').read_text())
    assert qa['status'] == 'passed'
    assert visual_review['status'] == 'passed'
    for case in visual_review['cases']:
        assert sha((DATA/case['image']).read_bytes()) == case['image_sha256']
    assert manifest['total_frames'] == 362
    for field in ('combined_validation','combined_webm_validation'):
        assert int(manifest[field]['nb_read_frames']) == 362
    episodes = sorted(p.parent for p in DATA.glob('episode_*/center_comparison.npz'))
    assert len(episodes) == 3
    for ep in episodes:
        check = next(row for row in qa['episodes'] if row['episode']==ep.name)
        for rel, digest in check['source_sha256'].items():
            assert sha((ROOT/rel).read_bytes()) == digest
        for rel, digest in check['output_sha256'].items():
            assert sha((ep/rel).read_bytes()) == digest
        video = next(row for row in manifest['episodes'] if row['episode']==ep.name)
        assert sha((ep/'center_comparison.npz').read_bytes()) == video['source_sha256']
        for field in ('validation','webm_validation'):
            assert int(video[field]['nb_read_frames']) == check['frames']
    files = {}
    for p in sorted(DATA.rglob('*')):
        if p.is_file() and p.name not in ('concat.txt', 'concat_webm.txt'):
            assert not p.is_symlink()
            files[p.relative_to(ROOT).as_posix()] = p.read_bytes()
    for ep in episodes:
        for variant in ('wilor_raw','wilor_smoothed'):
            for ext in ('.npz','.csv','.json'):
                p = ROOT/'new_data/model_gripper_comparison'/ep.name/(variant+ext)
                files[p.relative_to(ROOT).as_posix()] = p.read_bytes()
        for name in ('hand_pose_wilor_official.npz','sapiens2_depth_fused_actions.npz',
                     'hand_pose_sapiens2.npz','wilor_robot_actions.npz','metadata.json','frames.jsonl'):
            p = ROOT/'new_data'/ep.name/name
            files[p.relative_to(ROOT).as_posix()] = p.read_bytes()
    scripts = ('extract_wilor_four_anchor_v2.py','check_wilor_four_anchor_v2.py',
               'visualize_wilor_four_anchor_v2.py','plot_wilor_four_anchor_v2.py',
               'package_wilor_four_anchor_v2.py','serve_hand_comparison.py',
               'make_model_gripper_comparison.py','make_continuous_gripper_trajectories.py',
               'visualize_continuous_gripper.py','visualize_wilor_thumb_index.py',
               'fuse_external_hand_2d_depth.py','fuse_wilor_zed_depth_actions.py',
               'estimate_hand_pose_wilor.py','estimate_hand_pose_wilor_official.py',
               'convert_wilor_to_robot_actions.py')
    for name in scripts:
        p = ROOT/'scripts'/name
        files[p.relative_to(ROOT).as_posix()] = p.read_bytes()
    for rel in ('preprocess/AriaHandsTypes.py','preprocess/__init__.py','cfg/preprocess/base/VisualKpts.yaml','LICENSE'):
        files[rel] = (ROOT/rel).read_bytes()
    files['requirements.txt'] = b'numpy\nscipy\nopencv-python\nPyYAML\nmatplotlib\n'
    files['README.md'] = '''# 四锚点深度融合v2：末节指腹中心对照

沿用已选择的旧四掌部锚点深度融合最终平移（355帧palm_depth、7帧tip_depth）。
v1中心是WiLoR拇指尖与食指尖平均＋最终平移。
v2中心是WiLoR拇指尖/拇指IP/食指尖/食指DIP四点平均＋同一最终平移；
即先取两个手指末节线段中点，再平均。WiLoR MPS21索引为[0,7,1,10]。
它是末节骨架中心的近似，不是可见指腹表面或已标定的夹爪厚度补偿。
该偏移随手指姿态变化；真实机械夹爪接触面/TCP仍需定义与标定。

## 数据

new_data/wilor_four_anchor_v2/episode_*/wilor_v2_raw.{npz,csv,json}
new_data/wilor_four_anchor_v2/episode_*/wilor_v2_smoothed.{npz,csv,json}
new_data/wilor_four_anchor_v2/episode_*/center_comparison.npz
new_data/model_gripper_comparison/episode_*/wilor_raw和wilor_smoothed是保留的v1对照。
三段102/126/134帧，三段各原始/平滑，共六套v2。

各stage的姿态、四元数、RPY与连续开合逐元素复用同stage v1。
v2平滑XYZ由v2原始XYZ使用sigma100ms、前后300ms高斯窗口重新计算，
不跨无效帧或>200ms间隔，不使用“v1平滑XYZ＋原始位移”。
平滑版R和开合已经是v1同stage平滑值，没有再次滤波。
开口0闭合/1张开，closure=1-open；7D=[XYZ,unwrapped RPY,closure]。
使用action_valid；历史v1 comparison_valid为双模型共同mask，不是WiLoR单方法有效性。
纳秒时间戳NPZ/CSV保持整数，JSON用字符串；无效值NaN/空值/null。

所有位置是ZED左目光学相机系（X右/Y下/Z前），米；RPY弧度，四元数xyzw。
没有机器人基座/TCP或物理夹爪量程标定，本次未发送机器人动作。
无3D真值，曲线平滑、投影贴合和末节中心定义不能证明更准确。

## 可视化与复现

new_data/wilor_four_anchor_v2/preview/index.html为v1/v2、raw/smoothed对照，
可分段、慢放及逐帧；目录包含视频、代表帧、manifest及科学图。
包包含当前数据、v1参考、必要模型输出和处理代码；不包含RGB/depth原帧、
模型权重或Python环境。从保存的模型/融合输入再生成v2不需要原深度帧；
重新融合depth或渲染RGB视频需要补回原new_data/episode_*/frames/。

```bash
python3 -m pip install -r requirements.txt
sha256sum -c SHA256SUMS.txt
python3 scripts/serve_hand_comparison.py --port 8887 --directory new_data/wilor_four_anchor_v2/preview
```

提取/核验具体参数见scripts/extract_wilor_four_anchor_v2.py和check_wilor_four_anchor_v2.py --help。
重渲染需FFmpeg/ffprobe，按可视化脚本--help指定路径。
'''.encode()
    files['SHA256SUMS.txt'] = ''.join(f'{sha(value)}  {rel}\n' for rel,value in sorted(files.items())).encode()
    output = ROOT/'new_data/exports'/(NAME+'.zip')
    output.parent.mkdir(parents=True,exist_ok=True)
    if output.exists():
        raise FileExistsError(output)
    temp = output.with_suffix('.zip.part')
    with zipfile.ZipFile(temp,'w',zipfile.ZIP_DEFLATED,compresslevel=6) as z:
        for rel,value in sorted(files.items()):
            z.writestr(NAME+'/'+rel,value)
    with zipfile.ZipFile(temp) as z:
        assert z.testzip() is None
        assert len(z.namelist()) == len(files)
        for rel,value in files.items():
            assert sha(z.read(NAME+'/'+rel)) == sha(value)
        for ep in episodes:
            for variant in VARIANTS:
                rel=f'new_data/wilor_four_anchor_v2/{ep.name}/{variant}.npz'
                with np.load(io.BytesIO(z.read(NAME+'/'+rel)),allow_pickle=False) as d:
                    assert d['action_valid'].all()
                    for key in d.files:
                        d[key]
    temp.rename(output)
    report=dict(status='verified',archive=str(output),archive_sha256=sha(output.read_bytes()),
                archive_bytes=output.stat().st_size,members=len(files),v2_trajectory_variants=6,
                crc_passed=True,all_member_hashes_passed=True,npz_readback_passed=True)
    output.with_suffix('.verification.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2))


if __name__=='__main__':
    main()
