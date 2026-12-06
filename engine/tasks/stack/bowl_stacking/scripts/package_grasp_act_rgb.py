#!/usr/bin/env python3
"""Build the completed grasp nn_v5 RGB ACT inference release, CPU only."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np
import torch
import yaml


ROOT = Path(__file__).resolve().parents[1]
TRAINING = ROOT / 'our_data/policy_data/act_training'
RUN = TRAINING / 'nn_v5_zed_rgb_official_2000'
OUT = TRAINING / 'deploy_act_grasp_nn_v5_zed_rgb_2000'
TEMPLATE = ROOT / 'our_data/20261019/act_n_v2_zed_rgb/deploy_act_n_v2_zed_rgb_2000'
CALIBRATION = ROOT / 'our_data/20261022/calibration/zed_20261022_113447_416957'
REMOTE = '/home/operator/Ego/policy/deploy_act_grasp_nn_v5_zed_rgb_2000'


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def write_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n')


def main():
    torch.set_num_threads(4)
    status = json.loads((RUN / 'status.json').read_text())
    assert status['status'] == 'complete' and status['epoch'] == 2000
    assert status['best_epoch'] == 1670
    OUT.mkdir(parents=True, exist_ok=True)
    for name in ('best.pt', 'config.json', 'model_config.json', 'normalization.json',
                 'metrics.json', 'status.json', 'split.json', 'dataset.json',
                 'provenance.json', 'input_sha256.json'):
        shutil.copy2(RUN / name, OUT / name)
    shutil.copytree(RUN / 'source_snapshot', OUT / 'source_snapshot', dirs_exist_ok=True,
                    ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
    for name in ('policy.py', 'infer.py', 'smoke_test.py', 'requirements.txt'):
        shutil.copy2(TEMPLATE / name, OUT / name)
    policy_path = OUT / 'policy.py'
    policy_path.write_text(policy_path.read_text().replace(
        '8-action n_v2 checkpoint', '8-action nn_v5 checkpoint'))

    calibration_out = OUT / 'calibration'
    calibration_out.mkdir(exist_ok=True)
    for name in ('extrinsics_zed.yaml', 'intrinsics_zed.yaml'):
        shutil.copy2(CALIBRATION / name, calibration_out / name)
    confirmation_path = TRAINING.parent / 'camera_calibration_confirmation.json'
    confirmation = json.loads(confirmation_path.read_text())
    shutil.copy2(confirmation_path, calibration_out / confirmation_path.name)
    preparation = json.loads((TRAINING / 'preparation_report.json').read_text())
    calibration = yaml.safe_load((CALIBRATION / 'extrinsics_zed.yaml').read_text())
    expected_sha = '51b0de90466f1925c413c72a9e11e9e984c90293064695e3019da41520138ea3'
    assert sha(calibration_out / 'extrinsics_zed.yaml') == expected_sha
    np.testing.assert_array_equal(calibration['T_base_zed'], preparation['T_base_zed'])
    calibration.update(
        units='meters', translation_unit='metres', pose_point='URDF link_eef flange',
        T_direction='maps ZED left optical frame to robot base', zed_serial=19518649,
        camera_matrix_original=calibration['camera']['K'],
        camera_matrix_resized=(np.diag([.25, .25, 1.]) @ np.asarray(calibration['camera']['K'])).tolist(),
        original_image_hw=[720, 1280], model_image_hw=[180, 320], fps=15,
        source_calibration=REMOTE + '/calibration/extrinsics_zed.yaml',
        source_calibration_sha256=expected_sha, source_solution_status='original_Oct22_fit',
        provisional_use_acknowledged=True,
        provisional_use_note='用户确认相机未移动，沿用10月22日外参；保留原独立验证不足状态。',
        camera_calibration_confirmation=confirmation,
        T_flange_pinch_open=preparation['T_flange_pinch_open'],
        tool_mapping_mode=preparation['tool_mapping_mode'], mapping=preparation['mapping'],
        binary_state_tool_compensation=False, tool_calibration_measured=False)
    write_json(calibration_out / 'deployment.json', calibration)

    # Load only the run's frozen code and current held-out data for an independent
    # reference. The deploy policy wrapper is not imported or called here.
    snapshot = OUT / 'source_snapshot'
    sys.path.insert(0, str(snapshot))
    from train_our_data_act_rgb_standard import read_rgb_episode, RGBEpisodeDataset
    from act_rgb_standard_policy import StandardACTRGB
    checkpoint = torch.load(OUT / 'best.pt', map_location='cpu', weights_only=True)
    assert checkpoint['epoch'] == 1670 and checkpoint['config']['dataset_variant'] == 'nn_v5'
    assert not checkpoint['config']['use_depth']
    config, stats = checkpoint['config'], checkpoint['stats']
    split = json.loads((OUT / 'split.json').read_text())
    assert [len(split[k]) for k in ('train', 'validation', 'test')] == [48, 1, 1]
    episode_name = split['test'][0]
    prepared_path = TRAINING / 'prepared_act/episodes' / (episode_name + '.npz')
    episode = read_rgb_episode(prepared_path, config['image_size'], target_version='nn_v5', use_depth=False)
    dataset = RGBEpisodeDataset([episode], config, stats)
    _, row = dataset.samples[0]
    sample = dataset[0]
    state = episode['state_action10'][row].copy()
    columns = state[3:9].reshape(3, 2)
    rotation = np.column_stack((columns, np.cross(columns[:, 0], columns[:, 1])))
    np.savez_compressed(OUT / 'sample_input.npz', rgb=episode['rgb'][row],
        flange_xyz_m=state[:3], flange_rotation_matrix=rotation,
        grasp_state=np.uint8(state[9]), T_base_zed=np.asarray(calibration['T_base_zed']))
    write_json(OUT / 'sample_metadata.json', dict(
        episode=episode_name, split='test', prepared_row=int(row),
        frame_index=int(episode['frame_index'][row]), time_s=float(episode['time_s'][row]),
        prepared_episode_sha256=sha(prepared_path),
        input_state='same-frame causal demonstration proxy; not robot feedback',
        input_rgb='prepared uint8 RGB 180x320', future_offsets=list(range(1, 9)),
        rotation_encoding='R[:, :2].reshape(6), interleaved row-major columns',
        checkpoint_epoch=int(checkpoint['epoch']), reference_model='frozen training source; zero-z FP32 CPU'))
    model_config = dict(checkpoint.get('model_config', config))
    model_config['vendor_path'] = str(snapshot / 'act_official_vendor')
    model = StandardACTRGB(model_config, pretrained=False).float().cpu().eval()
    model.load_state_dict(checkpoint['model'], strict=True)
    rgb = sample['rgb'][None].float() / 255.
    normalized_state = sample['state'][None].float()
    with torch.inference_mode():
        output = model(rgb, normalized_state)['actions'][0].cpu().numpy()
    xyz = output[:, :3] * np.asarray(stats['pos_std'], np.float32) + np.asarray(stats['pos_mean'], np.float32)
    np.savez_compressed(OUT / 'reference_prediction.npz', actions_normalized=output,
        flange_xyz_m=xyz, state_normalized=normalized_state.numpy(), rgb_normalized=rgb.numpy())
    del model, checkpoint, episode, dataset

    (OUT / 'README.md').write_text(f'''# grasp nn_v5 · RGB ACT 部署包

单 ZED-left RGB 原始 ACT，训练 2000 epochs，48/1/1 条训练/验证/测试演示。`best.pt` 是验证集选出的 epoch 1670 原始文件，未重新导出。指标见 `metrics.json`。

远程目录：`{REMOTE}`。已有 Python 环境：`/home/operator/Ego/policy/.venv/bin/python`。

```bash
cd {REMOTE}
/home/operator/Ego/policy/.venv/bin/python smoke_test.py --device cuda:0 --report smoke_remote_cuda.json
/home/operator/Ego/policy/.venv/bin/python infer.py --device cuda:0 --input sample_input.npz --output prediction.npz
```

以上命令只进行离线推理并保存结果。代码依赖与冻结 ACT 模型源码均随包提供；替换旧 RGB-D 权重不能改变模型架构，接入时应使用本包 `policy.RGBFlangePolicy`。

输入 `predict(rgb, flange_xyz_m, flange_rotation_matrix, grasp_state, T_base_zed)`：RGB 为 uint8 RGB，720×1280 或 180×320，INTER_AREA 缩放至 180×320；OpenCV BGR 需先转 RGB。法兰 XYZ 为机器人基座坐标、单位米，姿态为 SO(3) 旋转矩阵，当前夹爪 0 打开 / 1 闭合；`T_base_zed` 将 ZED 左目光学坐标转换到基座。

19 维状态是 `[法兰XYZ3, R[:,:2].reshape(6), grasp1, 相机XYZ3, R_camera[:,:2].reshape(6)]`，旋转 6D 是交错两列。只对法兰与相机 XYZ 使用训练集统计归一，RGB 在模型内做 ImageNet 归一；推理使用零潜变量 FP32。

输出未来 t+1…t+8，15 Hz，共 8×10 维绝对基座法兰轨迹。`flange_xyz_m` 为米，`flange_rotation_matrix` 为正交恢复后的 SO(3)，执行时使用这两个字段。`grasp_score` 截至 [0,1]，以 >=0.5 闭合；`actions_physical` 的 6D 姿态仍为网络原值。

目标使用 nn_v5 加 100 ms 平滑的离线轨迹。固定 open nominal URDF 工具补偿已映射到法兰，**不能再次添加夹爪偏移**；开合不改变该补偿。当前训练状态来自同帧、未平滑的人手映射估计，实机必须输入同期机械臂法兰及夹爪反馈。

相机序列号 19518649，沿用 10 月 22 日标定；用户确认采集时相机未移动。`calibration/deployment.json` 保留原 `insufficient_independent_poses` 标志、原始误差统计、固定工具变换及确认记录。此标定与旧 n_v2 / V6 配置不同，接入应使用本包标定。

`sample_input.npz` 来自本次唯一测试演示的首个完整未来 8 帧窗口。参考结果由本次冻结训练源码与训练数据处理独立生成；`smoke_test.py` 检查预处理、确定性与参考推理一致性。离线测试误差不等同于真机成功率。
''')
    shutil.copy2(ROOT / 'scripts/grasp_nn_v5_replay_entry.py', OUT / 'replay_nn_v5.py')
    audit = TRAINING / 'remote_existing_code/compatibility_audit.json'
    if audit.is_file():
        shutil.copy2(audit, OUT / 'existing_remote_compatibility.json')
    with (OUT / 'README.md').open('a') as stream:
        stream.write('''

## 复用远程 replay 界面

`replay_nn_v5.py` 在当前进程注册 nn_v5 配置，复用父目录现有 replay、RGB 实时观测和执行框架。它默认选择本目录的权重、样例和 Oct22 标定，无需修改旧配置。默认读取保存样例并进行虚拟预览。

```bash
cd /home/operator/Ego/policy/deploy_act_grasp_nn_v5_zed_rgb_2000
/home/operator/Ego/policy/.venv/bin/python replay_nn_v5.py --device cuda:0
```

传入 `--live-observation` 可按已有框架读取当前相机与机械臂反馈并做虚拟预览。其他参数见 `replay_nn_v5.py --help`。部署包的离线推理校验不连接设备。
''')
    write_json(OUT / 'package_metadata.json', dict(
        schema_version=1, name=OUT.name, source_run=str(RUN), target_version='nn_v5',
        use_depth=False, trained_epochs=2000, checkpoint_epoch=1670,
        checkpoint_sha256=sha(OUT / 'best.pt'), checkpoint_unchanged=sha(RUN / 'best.pt') == sha(OUT / 'best.pt'),
        remote_directory=REMOTE, calibration_sha256=expected_sha,
        fixed_open_tool_mapping=True, output_pose_point='URDF link_eef flange',
        current_state_is_measured_robot_feedback=False, hardware_connections=0,
        reference_generation='frozen training dataset and model; independent of deployment wrapper'))
    subprocess.run([sys.executable, str(OUT / 'smoke_test.py'), '--device', 'cpu',
                    '--report', str(OUT / 'smoke_local.json')], check=True)
    # Bytecode is local runtime noise and does not belong to the portable source.
    for cache in OUT.rglob('__pycache__'):
        shutil.rmtree(cache)
    manifest = OUT / 'SHA256SUMS.txt'
    manifest.write_text(''.join(f'{sha(path)}  {path.relative_to(OUT).as_posix()}\n'
        for path in sorted(OUT.rglob('*')) if path.is_file() and path != manifest))
    print(json.dumps(dict(status='ready', directory=str(OUT), file_count=sum(1 for p in OUT.rglob('*') if p.is_file()),
                         checkpoint_sha256=sha(OUT / 'best.pt')), indent=2))


if __name__ == '__main__':
    main()
