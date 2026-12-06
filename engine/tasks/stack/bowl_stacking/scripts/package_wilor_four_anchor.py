#!/usr/bin/env python3
"""Select the existing four-anchor WiLoR trajectories without changing them."""
from pathlib import Path
import hashlib
import json
import shutil
import zipfile

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
NAME = 'HumanEgo_wilor_four_anchor_depth_fuse_20260929'
VARIANTS = ('wilor_raw', 'wilor_smoothed')


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    folder = ROOT/'new_data/exports'/NAME
    if folder.exists():
        raise FileExistsError(folder)
    folder.mkdir(parents=True)
    episodes = []
    preserved = []
    counts = dict(palm_depth=0, tip_depth=0, wilor_fallback=0)
    for ep in sorted((ROOT/'new_data/model_gripper_comparison').glob('episode_*')):
        if not (ep/'wilor_raw.npz').is_file():
            continue
        out = folder/'new_data/model_gripper_comparison'/ep.name
        out.mkdir(parents=True)
        variants = []
        for variant in VARIANTS:
            for ext in ('.npz', '.csv', '.json'):
                source = ep/(variant+ext)
                target = out/source.name
                shutil.copy2(source, target)
                assert digest(source) == digest(target)
                preserved.append(dict(file=target.relative_to(folder).as_posix(), sha256=digest(target)))
            with np.load(out/(variant+'.npz'), allow_pickle=False) as d:
                assert str(d['camera_name']) == 'zed_left'
                assert not bool(d['robot_base_calibrated'])
                assert d['action_valid'].all()
                assert np.isfinite(d['action_camera_xyz_rpy_closure']).all()
                np.testing.assert_array_equal(d['gripper_closure_fraction'], 1-d['gripper_open_fraction'])
                variants.append(dict(variant=variant, frames=len(d['frame_index']),
                                     action_valid_frames=int(d['action_valid'].sum())))
        inputs = folder/'new_data'/ep.name
        inputs.mkdir(parents=True)
        for filename in ('hand_pose_wilor_official.npz', 'hand_pose_sapiens2.npz',
                         'sapiens2_depth_fused_actions.npz', 'wilor_robot_actions.npz',
                         'metadata.json', 'frames.jsonl'):
            shutil.copy2(ROOT/'new_data'/ep.name/filename, inputs/filename)
        with np.load(inputs/'sapiens2_depth_fused_actions.npz',allow_pickle=False) as source:
            with np.load(out/'wilor_raw.npz',allow_pickle=False) as raw:
                np.testing.assert_array_equal(raw['position_camera_m'], source['T_camera_gripper'][:,:3,3])
            for name in counts:
                counts[name] += int((source['position_source']==name).sum())
        episodes.append(dict(episode=ep.name, frames=variants[0]['frames'], variants=variants))
    assert len(episodes) == 3 and sum(ep['frames'] for ep in episodes) == 362
    assert counts == dict(palm_depth=355, tip_depth=7, wilor_fallback=0)
    report = dict(method='Sapiens2 four-palm-anchor depth fuse + WiLoR orientation and continuous opening',
                  trajectory_variants=list(VARIANTS), episodes=episodes, unique_frames=362,
                  total_variant_rows=724, depth_position_sources=counts,
                  preserved_original_trajectory_files=preserved, actual_robot_commands_sent=False,
                  robot_base_calibrated=False)
    (folder/'summary.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
    scripts = ('package_wilor_four_anchor.py', 'reproduce_wilor_four_anchor.py',
               'make_model_gripper_comparison.py', 'make_continuous_gripper_trajectories.py',
               'fuse_external_hand_2d_depth.py', 'fuse_wilor_zed_depth_actions.py',
               'convert_wilor_to_robot_actions.py')
    for filename in scripts:
        target = folder/'scripts'/filename
        target.parent.mkdir(exist_ok=True)
        shutil.copy2(ROOT/'scripts'/filename,target)
    for rel in ('preprocess/AriaHandsTypes.py', 'preprocess/__init__.py', 'LICENSE'):
        target = folder/rel
        target.parent.mkdir(parents=True,exist_ok=True)
        shutil.copy2(ROOT/rel,target)
    (folder/'requirements.txt').write_text('numpy\nscipy\n')
    (folder/'README.md').write_text('''# 旧四锚点深度融合＋WiLoR轨迹

本目录只保留用户选择的方法：Sapiens2-1B提供2D采样位置，ZED深度＋内参
反投影，手腕＋拇指MCP＋食指MCP＋中指MCP估计整体平移，校正WiLoR指尖中点。
姿态由WiLoR骨架按HumanEgo夹持坐标轴计算，开合是连续0–1比例。
原算法4cm一致性筛选，腕＋拇指MCP优先分支可两点接受；
若两个实测指尖也通过3cm检查，则使用两实测指尖的3D平均值。
实际362帧中355帧掌部平移、7帧指尖深度、0帧纯WiLoR回退。

## 轨迹位置

new_data/model_gripper_comparison/episode_*/wilor_raw.{npz,csv,json}
new_data/model_gripper_comparison/episode_*/wilor_smoothed.{npz,csv,json}

三段102、126、134帧；每段两套，共六套，action_valid全部有效。
所有18个已有轨迹文件逐字节保留，没有重新推理或修改XYZ、姿态、开合和时间戳。
raw没有新增时间平滑；smoothed对XYZ、SO(3)姿态、连续开合分别进行时间高斯平滑：
sigma=100ms、前后300ms窗口，不跨无效帧或超过200ms的间隔。

专用方法请使用action_valid。原comparison_valid属于历史双模型共同对照mask，
第一段帧51为false，但WiLoR该帧action_valid=true，不能因此丢弃该帧。
开合参考固定为0.5298779717505698和1.4827303699687118；它们历史上由两模型
共同分位数得到，现已冻结，删除其他模型后不重新拟合。轨迹内嵌metadata中
其他模型SHA和共同对照说明是历史来源，其他模型数据不是本包运行依赖。

XYZ是ZED左目光学相机系，X右/Y下/Z前，米；RPY弧度、四元数xyzw。
T_camera_gripper是虚拟夹爪到相机的变换，开口0闭合/1张开，closure=1-open。
没有机器人基座/TCP或物理夹爪量程标定；有效性/连续性不代表3D精度。

## 处理代码和输入

new_data/episode_*/保留该方法所用Sapiens2/WiLoR推理、融合输入及帧索引。
scripts/fuse_external_hand_2d_depth.py和fuse_wilor_zed_depth_actions.py是旧融合实现。
scripts/make_model_gripper_comparison.py保留上游公共函数；其原CLI用于历史双模型比较，
本包专用入口是scripts/reproduce_wilor_four_anchor.py，不读取其他模型。

```bash
python3 -m pip install -r requirements.txt
sha256sum -c SHA256SUMS.txt
python3 scripts/reproduce_wilor_four_anchor.py
```

专用入口从已保存的融合输入重建raw/smoothed，默认写入新的
new_data/wilor_four_anchor_reproduced/，不会覆盖保留的原轨迹。
原始RGB/depth帧、模型权重和Python环境不在包内；重跑2D/depth融合需原采集frames/。
本次整理删除远端其他方案处理包，真机运行历史另存于Robot_rw，未触发机器人动作。
''')
    members = sorted(p for p in folder.rglob('*') if p.is_file())
    (folder/'SHA256SUMS.txt').write_text(''.join(f'{digest(p)}  {p.relative_to(folder).as_posix()}\n' for p in members))
    archive = folder.with_suffix('.zip')
    if archive.exists():
        raise FileExistsError(archive)
    with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED,compresslevel=6) as z:
        for p in sorted(folder.rglob('*')):
            if p.is_file():
                z.write(p, NAME+'/'+p.relative_to(folder).as_posix())
    with zipfile.ZipFile(archive) as z:
        assert z.testzip() is None
        for p in sorted(folder.rglob('*')):
            if p.is_file():
                assert hashlib.sha256(z.read(NAME+'/'+p.relative_to(folder).as_posix())).hexdigest()==digest(p)
    result=dict(status='verified', archive=str(archive), archive_sha256=digest(archive),
                member_files=len(members)+1, trajectory_files=18, trajectory_variants=6,
                preserved_original_bytes=True, crc_and_all_hashes_passed=True)
    archive.with_suffix('.verification.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))


if __name__ == '__main__':
    main()
