#!/usr/bin/env python3
"""Build and independently validate the completed RGB delta ACT release."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np
import torch


ROOT = Path(__file__).resolve().parents[1]
TRAINING = ROOT / 'our_data/policy_data/act_training'
RUN = TRAINING / 'nn_v5_zed_rgb_delta_official_2000'
OUT = TRAINING / 'deploy_act_grasp_nn_v5_zed_rgb_delta_2000'
BASELINE = TRAINING / 'deploy_act_grasp_nn_v5_zed_rgb_2000'
REMOTE = '/home/operator/Ego/policy/' + OUT.name


POLICY = '''"""Offline RGB delta ACT; return decoded absolute base-flange poses."""
from __future__ import annotations

from pathlib import Path
import sys

import cv2
import numpy as np
import torch

PACKAGE = Path(__file__).resolve().parent
SNAPSHOT = PACKAGE / 'source_snapshot'
# Frozen model uses the original absolute act_delta_actions import. Resolve it
# from this bundle rather than requiring the training repository on PYTHONPATH.
sys.path.insert(0, str(SNAPSHOT))
from act_delta_actions import decode_delta_actions, rotation6_to_matrix
from act_rgb_delta_policy import ACTRGBDeltaPolicy


def finite_array(value, shape, name):
    array = np.asarray(value, dtype=np.float32)
    if array.shape != shape or not np.isfinite(array).all():
        raise ValueError(f'{name} must be finite with shape {shape}')
    return array


def rotation_matrix(value, name):
    matrix = finite_array(value, (3, 3), name)
    if not np.allclose(matrix.T @ matrix, np.eye(3), atol=2e-4, rtol=0):
        raise ValueError(f'{name} must be orthonormal')
    if not np.isclose(np.linalg.det(matrix), 1., atol=2e-4, rtol=0):
        raise ValueError(f'{name} must have determinant +1')
    return matrix


def current_anchor(flange_xyz_m, flange_rotation_matrix, grasp_state):
    xyz = finite_array(flange_xyz_m, (3,), 'flange_xyz_m')
    rotation = rotation_matrix(flange_rotation_matrix, 'flange_rotation_matrix')
    if np.abs(xyz).max() > 10:
        raise ValueError('flange_xyz_m must use metres')
    grasp = np.asarray(grasp_state)
    if grasp.shape != () or not np.isfinite(grasp) or float(grasp) not in (0., 1.):
        raise ValueError('grasp_state must be scalar 0=open or 1=closed')
    return np.r_[xyz, rotation[:, :2].reshape(6), float(grasp)].astype(np.float32)


class RGBDeltaFlangePolicy:
    """RGB + current flange XYZ/rot6/grasp -> 8 absolute decoded flange poses.

    All future deltas share the current observed pose. Optional T_base_zed is
    accepted for existing deployment API compatibility and is not model input.
    """

    def __init__(self, checkpoint=None, device=None):
        self.device = torch.device(device or ('cuda' if torch.cuda.is_available() else 'cpu'))
        if self.device.type == 'cuda':
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cudnn.allow_tf32 = False
            torch.backends.cudnn.benchmark = False
            torch.backends.cudnn.deterministic = True
        checkpoint = Path(checkpoint) if checkpoint else PACKAGE / 'best.pt'
        saved = torch.load(checkpoint, map_location='cpu', weights_only=True)
        self.config, self.stats = saved['config'], saved['stats']
        self.checkpoint_epoch = int(saved['epoch'])
        if (self.config.get('use_depth', True) or self.config.get('state_dim') != 10
                or self.config.get('use_camera_extrinsics', True)
                or self.config.get('horizon') != 8 or self.config.get('image_size') != [180, 320]
                or self.config.get('camera_names') != ['zed_left']
                or self.config.get('action_encoding') != 'current_flange_relative_delta'):
            raise ValueError('Expected single-ZED RGB, 10-state, 8-action delta checkpoint')
        for key in ('pos_mean', 'pos_std', 'delta_pos_mean', 'delta_pos_std'):
            setattr(self, key, finite_array(self.stats[key], (3,), key))
        if (self.pos_std <= 0).any() or (self.delta_pos_std <= 0).any():
            raise ValueError('Normalization std must be positive')
        model_config = dict(saved.get('model_config', self.config))
        model_config['vendor_path'] = str(SNAPSHOT / 'act_official_vendor')
        self.model = ACTRGBDeltaPolicy(model_config, pretrained=False).to(self.device, dtype=torch.float32)
        self.model.load_state_dict(saved['model'], strict=True)
        self.model.eval()

    def preprocess(self, rgb, flange_xyz_m, flange_rotation_matrix, grasp_state, T_base_zed=None):
        rgb = np.asarray(rgb)
        if rgb.dtype != np.uint8 or rgb.shape not in ((720, 1280, 3), (180, 320, 3)):
            raise ValueError('rgb must be uint8 RGB, 720x1280x3 or 180x320x3')
        resized = cv2.resize(rgb, (320, 180), interpolation=cv2.INTER_AREA)
        state = current_anchor(flange_xyz_m, flange_rotation_matrix, grasp_state)
        state[:3] = (state[:3] - self.pos_mean) / self.pos_std
        return dict(
            rgb=torch.from_numpy(resized.transpose(2, 0, 1).copy())[None, None].to(self.device).float() / 255.,
            state=torch.from_numpy(state[None]).to(self.device))

    def decode_actions(self, normalized, flange_xyz_m, flange_rotation_matrix, grasp_state):
        actions = finite_array(normalized, (8, 10), 'normalized delta actions')
        anchor = current_anchor(flange_xyz_m, flange_rotation_matrix, grasp_state)
        physical = decode_delta_actions(anchor, actions, self.stats).astype(np.float32)
        matrices = rotation6_to_matrix(physical[:, 3:9]).astype(np.float32)
        delta = actions.copy()
        delta[:, :3] = (delta[:, :3] * np.asarray(self.stats['delta_pos_std'])
                         + np.asarray(self.stats['delta_pos_mean']))
        score = np.clip(actions[:, 9], 0., 1.)
        return dict(actions_normalized=actions.copy(), actions_physical=physical,
                    actions_delta_physical=delta,
                    flange_xyz_m=physical[:, :3].copy(), flange_rotation_matrix=matrices,
                    grasp_score_raw=actions[:, 9].copy(), grasp_score=score,
                    grasp_state=(score >= .5).astype(np.uint8),
                    future_offset_s=np.arange(1, 9, dtype=np.float32) / float(self.config['fps']))

    @torch.inference_mode()
    def predict(self, rgb, flange_xyz_m, flange_rotation_matrix, grasp_state, T_base_zed=None):
        batch = self.preprocess(rgb, flange_xyz_m, flange_rotation_matrix, grasp_state, T_base_zed)
        with torch.autocast(device_type=self.device.type, enabled=False):
            normalized = self.model(**batch)['actions'][0].float().cpu().numpy()
        return self.decode_actions(normalized, flange_xyz_m, flange_rotation_matrix, grasp_state)


RGBFlangePolicy = RGBDeltaFlangePolicy
Policy = RGBDeltaFlangePolicy
'''


INFER = '''"""Offline RGB delta ACT prediction from NPZ; never executes motion."""
from __future__ import annotations

import argparse
from pathlib import Path
import numpy as np
from policy import RGBDeltaFlangePolicy

INPUT_FIELDS = ('rgb', 'flange_xyz_m', 'flange_rotation_matrix', 'grasp_state')

def load_observation(path):
    with np.load(path, allow_pickle=False) as archive:
        missing = set(INPUT_FIELDS) - set(archive.files)
        if missing:
            raise ValueError(f'Missing input fields: {sorted(missing)}')
        return {name: archive[name].copy() for name in INPUT_FIELDS}

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, default=Path(__file__).resolve().parent / 'sample_input.npz')
    parser.add_argument('--output', type=Path, default=Path('prediction.npz'))
    parser.add_argument('--checkpoint', type=Path)
    parser.add_argument('--device')
    args = parser.parse_args()
    policy = RGBDeltaFlangePolicy(args.checkpoint, args.device)
    result = policy.predict(**load_observation(args.input))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.output, **result)
    print(f'Best epoch {policy.checkpoint_epoch}; device {policy.device}; saved {args.output.resolve()}')
    print('8 absolute robot-base flange poses decoded from common-current-anchor deltas.')

if __name__ == '__main__':
    main()
'''


SMOKE = '''"""Offline deterministic/reference and common-anchor decoder checks."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import cv2
import numpy as np
import torch
from infer import load_observation
from policy import PACKAGE, RGBDeltaFlangePolicy

def rotation(axis, angle):
    axis = np.asarray(axis, np.float64)
    axis /= np.linalg.norm(axis)
    x, y, z = axis
    skew = np.array([[0., -z, y], [z, 0., -x], [-y, x, 0.]])
    return np.eye(3) + np.sin(angle) * skew + (1. - np.cos(angle)) * (skew @ skew)

def check_decoder(policy):
    # Independent geometric oracle: no call to the encoder or decode helper.
    maximum_xyz = maximum_rotation = 0.
    for current_rotation in (np.eye(3), rotation([1, 2, -1], .91), rotation([-2, 1, 3], -1.3)):
        for current_xyz in (np.array([.1, -.2, .4]), np.array([-.3, .5, .2])):
            offsets = np.arange(1, 9)[:, None] * np.array([[.003, -.002, .001]])
            relative = np.stack([rotation([1, -1, 2], angle) for angle in np.arange(1, 9) * .03])
            raw = np.zeros((8, 10), np.float32)
            raw[:, :3] = (offsets - np.asarray(policy.stats['delta_pos_mean'])) / np.asarray(policy.stats['delta_pos_std'])
            raw[:, 3:9] = relative[:, :, :2].reshape(8, 6)
            raw[:, 9] = [0., .1, .499, .5, .9, 1., -1., 2.]
            result = policy.decode_actions(raw, current_xyz, current_rotation, 0)
            maximum_xyz = max(maximum_xyz, float(np.abs(result['flange_xyz_m'] - (current_xyz + offsets)).max()))
            maximum_rotation = max(maximum_rotation, float(np.abs(result['flange_rotation_matrix'] - current_rotation[None] @ relative).max()))
            np.testing.assert_array_equal(result['grasp_state'], [0, 0, 0, 1, 1, 1, 0, 1])
            np.testing.assert_allclose(result['grasp_score'], np.clip(raw[:, 9], 0, 1))
    assert maximum_xyz < 2e-7 and maximum_rotation < 2e-6
    return dict(common_anchor_not_accumulated=True, moving_anchor_cases=6,
                nonidentity_rotation_order_checked=True,
                max_xyz_error_m=maximum_xyz, max_rotation_matrix_error=maximum_rotation)

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--report', type=Path, default=PACKAGE / 'smoke_report.json')
    args = parser.parse_args()
    torch.set_num_threads(4)
    policy = RGBDeltaFlangePolicy(device=args.device)
    observation = load_observation(PACKAGE / 'sample_input.npz')
    first = policy.predict(**observation)
    second = policy.predict(**observation)
    batch = policy.preprocess(**observation)
    with np.load(PACKAGE / 'reference_prediction.npz', allow_pickle=False) as reference:
        action_error = float(np.abs(first['actions_normalized'] - reference['actions_normalized']).max())
        xyz_error = float(np.abs(first['flange_xyz_m'] - reference['flange_xyz_m']).max())
        rotation_error = float(np.abs(first['flange_rotation_matrix'] - reference['flange_rotation_matrix']).max())
        state_error = float(np.abs(batch['state'].cpu().numpy() - reference['state_normalized']).max())
        rgb_error = float(np.abs(batch['rgb'].cpu().numpy() - reference['rgb_normalized']).max())
        reference_match = np.allclose(first['actions_normalized'], reference['actions_normalized'], atol=2e-4, rtol=2e-4)
    deterministic = all(np.array_equal(first[key], second[key]) for key in first)
    matrices = first['flange_rotation_matrix']
    orthogonality_error = float(np.abs(matrices.transpose(0, 2, 1) @ matrices - np.eye(3)).max())
    determinant_error = float(np.abs(np.linalg.det(matrices) - 1.).max())
    # Exercise original-resolution INTER_AREA preprocessing and ignored camera input.
    full = dict(observation, rgb=cv2.resize(observation['rgb'], (1280, 720), interpolation=cv2.INTER_NEAREST))
    large = policy.preprocess(**full, T_base_zed=np.eye(4))
    no_extrinsics = all(torch.equal(large[key], batch[key]) for key in batch)
    ignored = policy.preprocess(**observation, T_base_zed=np.diag([2., 3., 4., 5.]))
    no_extrinsics = no_extrinsics and all(torch.equal(ignored[key], batch[key]) for key in batch)
    decoder = check_decoder(policy)
    passed = bool(reference_match and deterministic and state_error == 0 and rgb_error <= np.finfo(np.float32).eps
                  and xyz_error < 2e-5 and rotation_error < 2e-4
                  and orthogonality_error < 2e-5 and determinant_error < 2e-5
                  and np.isfinite(first['actions_physical']).all()
                  and np.isin(first['grasp_state'], [0, 1]).all()
                  and batch['state'].shape == (1, 10) and no_extrinsics)
    report = dict(status='passed' if passed else 'failed', device=str(policy.device),
                  checkpoint_epoch=policy.checkpoint_epoch, action_shape=list(first['actions_normalized'].shape),
                  state_shape=list(batch['state'].shape), depth_input=False, camera_extrinsics_input=False,
                  reference_action_max_abs=action_error, reference_xyz_max_abs_m=xyz_error,
                  reference_rotation_matrix_max_abs=rotation_error,
                  preprocess_state_max_abs=state_error, preprocess_rgb_max_abs=rgb_error,
                  original_resolution_resize_and_optional_extrinsics_ignored=no_extrinsics,
                  deterministic=deterministic, so3_orthogonality_max_abs=orthogonality_error,
                  so3_determinant_max_abs=determinant_error, decoder_tests=decoder,
                  torch_version=torch.__version__, cuda_version=torch.version.cuda,
                  hardware_connections=0, reference_tolerance=dict(atol=2e-4, rtol=2e-4))
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2) + '\\n')
    print(json.dumps(report, indent=2))
    if not passed:
        raise SystemExit(1)

if __name__ == '__main__':
    main()
'''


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
    assert status['status'] == 'complete' and status['epoch'] == 2000 and status['best_epoch'] == 1710
    OUT.mkdir(parents=True, exist_ok=True)
    for name in ('best.pt', 'config.json', 'model_config.json', 'normalization.json',
                 'metrics.json', 'status.json', 'split.json', 'dataset.json',
                 'provenance.json', 'input_sha256.json', 'delta_contract_qa.json'):
        shutil.copy2(RUN / name, OUT / name)
    shutil.copytree(RUN / 'source_snapshot', OUT / 'source_snapshot', dirs_exist_ok=True,
                    ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
    for name, content in (('policy.py', POLICY), ('infer.py', INFER), ('smoke_test.py', SMOKE)):
        (OUT / name).write_text(content)
    shutil.copy2(BASELINE / 'requirements.txt', OUT / 'requirements.txt')
    shutil.copytree(BASELINE / 'calibration', OUT / 'calibration', dirs_exist_ok=True)
    deployment_path = OUT / 'calibration/deployment.json'
    deployment = json.loads(deployment_path.read_text())
    deployment.update(source_calibration=REMOTE + '/calibration/extrinsics_zed.yaml',
                      camera_extrinsics_model_input=False,
                      calibration_role='deployment coordinate/tool provenance only; not a policy input')
    write_json(deployment_path, deployment)

    # Independently generate reference with frozen training model and dataset,
    # without importing or executing the deployment policy wrapper.
    snapshot = OUT / 'source_snapshot'
    source_manifest = json.loads((OUT / 'provenance.json').read_text())['source_sha256']
    for name, expected in source_manifest.items():
        assert sha(snapshot / name) == expected, f'Frozen source changed: {name}'
    sys.path.insert(0, str(snapshot))
    from train_our_data_act_rgb_delta import read_rgb_episode, RGBDeltaEpisodeDataset
    from act_rgb_delta_policy import ACTRGBDeltaPolicy
    from act_delta_actions import decode_delta_actions, rotation6_to_matrix
    checkpoint = torch.load(OUT / 'best.pt', map_location='cpu', weights_only=True)
    assert checkpoint['epoch'] == 1710 and checkpoint['config']['dataset_variant'] == 'nn_v5'
    config, stats = checkpoint['config'], checkpoint['stats']
    assert config['state_dim'] == 10 and not config['use_depth'] and not config['use_camera_extrinsics']
    split = json.loads((OUT / 'split.json').read_text())
    assert [len(split[k]) for k in ('train', 'validation', 'test')] == [48, 1, 1]
    episode_name = split['test'][0]
    prepared_path = TRAINING / 'prepared_act/episodes' / (episode_name + '.npz')
    episode = read_rgb_episode(prepared_path, config['image_size'], target_version='nn_v5')
    dataset = RGBDeltaEpisodeDataset([episode], config, stats)
    _, row = dataset.samples[0]
    sample = dataset[0]
    anchor = episode['state_action10'][row].copy()
    rotation = rotation6_to_matrix(anchor[3:9]).astype(np.float32)
    np.savez_compressed(OUT / 'sample_input.npz', rgb=episode['rgb'][row],
        flange_xyz_m=anchor[:3], flange_rotation_matrix=rotation,
        grasp_state=np.uint8(anchor[9]), T_base_zed=np.asarray(deployment['T_base_zed']))
    write_json(OUT / 'sample_metadata.json', dict(
        episode=episode_name, split='test', prepared_row=int(row),
        frame_index=int(episode['frame_index'][row]), time_s=float(episode['time_s'][row]),
        prepared_episode_sha256=sha(prepared_path),
        input_state='same-frame causal demonstration proxy; not robot feedback',
        input_rgb='prepared uint8 RGB 180x320', future_offsets=list(range(1, 9)),
        state_dim=10, camera_extrinsics_model_input=False, depth_model_input=False,
        rotation_encoding='R[:, :2].reshape(6), interleaved row-major columns',
        checkpoint_epoch=int(checkpoint['epoch']), reference_model='frozen training source; zero-z FP32 CPU'))
    model_config = dict(checkpoint.get('model_config', config))
    model_config['vendor_path'] = str(snapshot / 'act_official_vendor')
    model = ACTRGBDeltaPolicy(model_config, pretrained=False).float().cpu().eval()
    model.load_state_dict(checkpoint['model'], strict=True)
    rgb = sample['rgb'][None].float() / 255.
    normalized_state = sample['state'][None].float()
    with torch.inference_mode():
        output = model(rgb, normalized_state)['actions'][0].cpu().numpy()
    absolute = decode_delta_actions(anchor, output, stats)
    np.savez_compressed(OUT / 'reference_prediction.npz', actions_normalized=output,
        actions_physical=absolute, flange_xyz_m=absolute[:, :3],
        flange_rotation_matrix=rotation6_to_matrix(absolute[:, 3:9]),
        state_normalized=normalized_state.numpy(), rgb_normalized=rgb.numpy())
    del model, checkpoint, episode, dataset

    (OUT / 'README.md').write_text(f'''# grasp nn_v5 · RGB delta ACT 部署包

单 ZED-left RGB 原始 ACT，48/1/1 条训练/验证/测试演示，训练完成 2000 epochs。`best.pt` 是验证集选出的 epoch 1710 原始文件，未重新导出；指标见 `metrics.json`。

远程目录：`{REMOTE}`，已有 Python 环境为 `/home/operator/Ego/policy/.venv/bin/python`。

```bash
cd {REMOTE}
/home/operator/Ego/policy/.venv/bin/python smoke_test.py --device cuda:0 --report smoke_remote_cuda.json
/home/operator/Ego/policy/.venv/bin/python infer.py --device cuda:0 --input sample_input.npz --output prediction.npz
```

以上命令只做离线推理；模型源码、依赖列表、归一化、样例和参考输出均随包提供。

输入 `policy.RGBDeltaFlangePolicy.predict(rgb, flange_xyz_m, flange_rotation_matrix, grasp_state)`：uint8 **RGB** 图像为 720×1280 或 180×320；按 INTER_AREA 缩放至 180×320，模型内使用 ImageNet 归一。OpenCV BGR 需先转 RGB。XYZ 为机器人基座法兰坐标，单位米；姿态为 SO(3) 矩阵，当前夹爪 0 打开 / 1 闭合。状态只有 `[XYZ3, R[:,:2].reshape(6), grasp1]` 共 10 维。**不输入深度或相机外参**。`RGBFlangePolicy` 为兼容别名，额外可选 `T_base_zed` 参数会被忽略。

网络原始输出为未来 t+1…t+8 的 8×10 维 delta action。每个未来点相对同一个当前反馈位姿；XYZ 位移使用基座坐标，姿态满足 `R_delta = R_current.T @ R_future`，旋转编码是交错两列、row-major `R_delta[:,:2].reshape(6)`。只有 delta XYZ 使用独立训练集 delta 统计归一，夹爪分数始终是绝对值。**不得把相邻输出逐步累加**。

包装器先执行 `xyz_future = xyz_current + delta_xyz`、`R_future = R_current @ R_delta`，再返回给现有 IK/执行框架：`flange_xyz_m`、`flange_rotation_matrix` 和 `actions_physical` 均为**绝对基座法兰位姿**。`actions_normalized` 为网络原始归一化 delta，`actions_delta_physical` 为反归一化 delta，二者均不能直接发送到绝对位姿接口。`grasp_score` 截至 [0,1]，>=0.5 闭合，未来时间偏移为 1/15…8/15 秒。

标签沿用 nn_v5 额外 100 ms XYZ/SO(3) 平滑；固定 open nominal URDF 工具补偿已映射到法兰，不能再次补偿。开合不改变工具补偿。训练当前状态来自同帧、未平滑的人手映射估计；实机应使用同期真实法兰与夹爪反馈。

`calibration/` 仅保存 Oct22 外参、工具转换和数据来源，供现有部署几何代码使用，并非模型输入。用户已确认相机未移动；包保留原独立标定验证状态及误差信息。

`sample_input.npz` 来自留出测试演示的首个完整未来窗口。参考输出由冻结训练源码独立生成。`smoke_test.py` 检查输入预处理、零潜变量确定性、参考推理、SO(3)、非单位旋转下的乘法顺序、共同当前锚点、移动锚点、夹爪阈值、相机外参未进入模型。所有检查均不连接硬件。
''')
    write_json(OUT / 'package_metadata.json', dict(
        schema_version=1, name=OUT.name, source_run=str(RUN), target_version='nn_v5',
        use_depth=False, use_camera_extrinsics=False, state_dim=10,
        action_encoding='current_flange_relative_delta', wrapper_output='absolute robot_base flange poses',
        trained_epochs=2000, checkpoint_epoch=1710,
        checkpoint_sha256=sha(OUT / 'best.pt'), checkpoint_unchanged=sha(RUN / 'best.pt') == sha(OUT / 'best.pt'),
        remote_directory=REMOTE, calibration_sha256=sha(OUT / 'calibration/extrinsics_zed.yaml'),
        fixed_open_tool_mapping=True, output_pose_point='URDF link_eef flange',
        current_training_state_is_measured_robot_feedback=False, hardware_connections=0,
        source_snapshot_provenance_verified=True,
        reference_generation='frozen training dataset and model; independent of deployment wrapper'))
    subprocess.run([sys.executable, str(OUT / 'smoke_test.py'), '--device', 'cpu',
                    '--report', str(OUT / 'smoke_local.json')], check=True)
    for cache in OUT.rglob('__pycache__'):
        shutil.rmtree(cache)
    manifest = OUT / 'SHA256SUMS.txt'
    manifest.write_text(''.join(f'{sha(path)}  {path.relative_to(OUT).as_posix()}\n'
        for path in sorted(OUT.rglob('*')) if path.is_file() and path != manifest))
    print(json.dumps(dict(status='ready', directory=str(OUT),
                         file_count=sum(1 for path in OUT.rglob('*') if path.is_file()),
                         checkpoint_sha256=sha(OUT / 'best.pt')), indent=2))


if __name__ == '__main__':
    main()
