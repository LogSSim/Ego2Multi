"""Frozen ACT RGB-D adapter. Poses use metres and T_parent_child notation."""
from pathlib import Path
import sys

import cv2
import numpy as np
import torch
from torch.nn import functional as F


def transform(value, name='transform'):
    value = np.asarray(value, dtype=np.float64)
    if value.shape != (4, 4) or not np.isfinite(value).all():
        raise ValueError(f'{name} must be a finite 4x4 matrix')
    rotation = value[:3, :3]
    if not (np.allclose(rotation.T @ rotation, np.eye(3), atol=2e-4)
            and np.isclose(np.linalg.det(rotation), 1., atol=2e-4)
            and np.allclose(value[3], [0, 0, 0, 1], atol=1e-7)):
        raise ValueError(f'{name} must be a rigid transform')
    return value


def encode_pose(value):
    value = transform(value)
    return np.concatenate([value[:3, 3], value[:3, :2].reshape(6)]).astype(np.float32)


def state_from_base_flange(T_base_flange, T_base_marker, T_flange_grasp, grasp_state):
    """Map measured robot flange feedback to the 10D marker grasp state."""
    if grasp_state not in (0, 1):
        raise ValueError('grasp_state must be 0=open or 1=closed')
    pose = (np.linalg.inv(transform(T_base_marker)) @ transform(T_base_flange)
            @ transform(T_flange_grasp))
    return np.r_[encode_pose(pose), np.float32(grasp_state)].astype(np.float32)


def to_base_flange(T_marker_grasp, T_base_marker, T_flange_grasp):
    """Map one predicted marker grasp pose to a calibrated robot flange pose."""
    return (transform(T_base_marker) @ transform(T_marker_grasp)
            @ np.linalg.inv(transform(T_flange_grasp)))


class MarkerRGBDPolicy:
    def __init__(self, bundle_dir=None, device='cpu'):
        self.bundle = Path(bundle_dir or Path(__file__).parent).resolve()
        self.device = torch.device(device)
        torch.set_num_threads(4)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cudnn.benchmark = False
        saved = torch.load(self.bundle / 'best.pt', map_location='cpu', weights_only=True)
        self.config, self.stats = saved['config'], saved['stats']
        self.checkpoint_epoch = int(saved['epoch'])
        expected = dict(dataset_variant='lemon_close090_marker', camera_names=['head_left'],
                        use_depth=True, state_dim=19, action_dim=10, horizon=8,
                        output_reference_frame='desk_marker', pose_point='grasp_center_not_flange')
        for name, value in expected.items():
            if self.config.get(name) != value:
                raise ValueError(f'Incompatible checkpoint: {name}')
        source = self.bundle / 'source_snapshot'
        sys.path.insert(0, str(source))
        from act_rgbd_standard_policy import StandardACTRGBD
        model_config = dict(saved['model_config'], vendor_path=str(source / 'act_official_vendor'))
        self.model = StandardACTRGBD(model_config, pretrained=False)
        self.model.load_state_dict(saved['model'], strict=True)
        self.model = self.model.to(self.device).float().eval()
        self.pos_mean = np.asarray(self.stats['pos_mean'], dtype=np.float32)
        self.pos_std = np.asarray(self.stats['pos_std'], dtype=np.float32)
        self.camera_mean = np.asarray(self.stats['camera_mean'], dtype=np.float32)
        self.camera_std = np.asarray(self.stats['camera_std'], dtype=np.float32)

    def preprocess(self, rgb, depth_m, current_state10, T_head_marker, removal_mask=None):
        """RGB must already match training's HumanEgo arm removal, without overlays."""
        rgb = np.asarray(rgb)
        depth = np.asarray(depth_m)
        if rgb.dtype != np.uint8 or rgb.ndim != 3 or rgb.shape[-1] != 3:
            raise ValueError('rgb must be uint8 H,W,3 in RGB order')
        if depth.shape != rgb.shape[:2] or not np.issubdtype(depth.dtype, np.floating):
            raise ValueError('depth_m must be floating optical-Z metres aligned with rgb')
        state = np.asarray(current_state10, dtype=np.float32).copy()
        if state.shape != (10,) or not np.isfinite(state).all() or state[9] not in (0, 1):
            raise ValueError('current_state10 must be finite XYZ3 + interleaved rot6 + binary grasp')
        columns = state[3:9].reshape(3, 2)
        if not np.allclose(columns.T @ columns, np.eye(2), atol=2e-3):
            raise ValueError('current_state10 rotation columns must be orthonormal')
        camera = encode_pose(np.linalg.inv(transform(T_head_marker, 'T_head_marker')))
        state[:3] = (state[:3] - self.pos_mean) / self.pos_std
        camera[:3] = (camera[:3] - self.camera_mean) / self.camera_std
        width, height = 320, 180
        rgb_small = cv2.resize(rgb, (width, height), interpolation=cv2.INTER_AREA)
        depth_small = cv2.resize(depth.astype(np.float32), (width, height), interpolation=cv2.INTER_NEAREST)
        valid = np.isfinite(depth_small) & (depth_small > .05) & (depth_small < 5.)
        if removal_mask is not None:
            mask = np.asarray(removal_mask)
            if mask.shape != rgb.shape[:2]:
                raise ValueError('removal_mask must align with rgb')
            valid &= cv2.resize((mask != 0).astype(np.uint8), (width, height), interpolation=cv2.INTER_NEAREST) == 0
        depth_small = np.where(valid, depth_small, np.float32(0)).astype(np.float32)
        return dict(rgb=torch.from_numpy(rgb_small.transpose(2, 0, 1).copy()).float()[None, None] / 255.,
                    depth=torch.from_numpy(depth_small.copy())[None, None],
                    state=torch.from_numpy(np.r_[state, camera].astype(np.float32))[None])

    @torch.inference_mode()
    def predict_preprocessed(self, rgb, depth_m, current_state10, T_head_marker, removal_mask=None):
        data = self.preprocess(rgb, depth_m, current_state10, T_head_marker, removal_mask)
        result = self.model(**{key: value.to(self.device) for key, value in data.items()})
        normalized = result['actions'][0].cpu().float()
        if normalized.shape != (8, 10) or not torch.isfinite(normalized).all():
            raise ValueError('Invalid action prediction')
        physical = normalized.numpy().copy()
        physical[:, :3] = physical[:, :3] * self.pos_std + self.pos_mean
        columns = torch.from_numpy(physical[:, 3:9]).reshape(-1, 3, 2)
        first = F.normalize(columns[:, :, 0], dim=-1)
        second = columns[:, :, 1] - (first * columns[:, :, 1]).sum(-1, keepdim=True) * first
        second = F.normalize(second, dim=-1)
        rotation = torch.stack([first, second, torch.cross(first, second, dim=-1)], dim=-1).numpy()
        if not np.allclose(np.linalg.det(rotation), 1., atol=1e-4):
            raise ValueError('Degenerate predicted rotation')
        poses = np.repeat(np.eye(4, dtype=np.float32)[None], 8, axis=0)
        poses[:, :3, :3], poses[:, :3, 3] = rotation, physical[:, :3]
        grasp_score = np.clip(physical[:, 9], 0, 1)
        grasp_state = (grasp_score >= .5).astype(np.int8)
        canonical = physical.copy()
        canonical[:, 3:9], canonical[:, 9] = rotation[:, :, :2].reshape(-1, 6), grasp_state
        return dict(actions_normalized=normalized.numpy(), actions_physical=physical,
                    actions_marker10=canonical, position_marker_m=physical[:, :3],
                    rotation_marker=rotation, T_marker_grasp=poses,
                    grasp_score=grasp_score, grasp_state=grasp_state,
                    state_normalized=data['state'].numpy())
