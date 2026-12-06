"""Original RGB ACT with current-flange state and direct absolute future actions.

Input: current RGB plus flange XYZ+rotation6+grasp. Camera extrinsics and depth
are not policy inputs. The architecture/loss are original ACT with decoupled
state/action dimensions. Every output is a direct future robot-base flange
pose. Only XYZ is denormalized; decoding does not receive the current pose.
"""
from __future__ import annotations

import hashlib
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np

import torch
from torch import nn
from torch.nn import functional as F


OFFICIAL_COMMIT = '742c753c0d4a5d87076c8f69e5628c79a8cc5488'
DEFAULT_VENDOR = Path(__file__).resolve().parents[1] / 'our_data' / 'robot_act_20261014' / 'act_official_vendor'


ABSOLUTE_CONTRACT = dict(
    action_encoding='absolute_base_flange',
    input_reference_frame='robot_base', output_reference_frame='robot_base',
    action_anchor='none; every future pose is directly in robot-base coordinates',
    action_translation_frame='robot_base; directly predicted future XYZ metres',
    action_rotation_definition='direct absolute R_future[:, :2].reshape(6), interleaved row-major columns',
    action_decode='xyz_future=raw_xyz*pos_std+pos_mean; orthogonalize direct absolute rot6; grasp score stays absolute',
    action_normalization='absolute XYZ train-only combined state+target mean/std, 0.01 m std floor; rot6 and grasp unnormalized',
    metrics_reference_frame='direct absolute robot_base flange poses, metres and degrees',
)


def normalize_absolute_actions(actions, stats):
    """Normalize absolute XYZ only. No current pose or relative rotation exists."""
    result = np.asarray(actions).copy()
    if result.shape[-1] != 10 or result.dtype.kind != 'f':
        raise ValueError('Absolute actions must be floating arrays ending in 10 coordinates')
    mean, std = np.asarray(stats['pos_mean']), np.asarray(stats['pos_std'])
    if mean.shape != (3,) or std.shape != (3,) or not np.isfinite([mean,std]).all() or not (std>0).all():
        raise ValueError('Invalid absolute XYZ normalization statistics')
    result[..., :3] = (result[..., :3] - mean) / std
    return result


def rotation6_to_matrix(values):
    """Project direct network rotation6 to SO(3), with deterministic fallback."""
    columns = np.asarray(values, np.float64).reshape(*np.asarray(values).shape[:-1],3,2)
    if not np.isfinite(columns).all():
        raise ValueError('Nonfinite rotation6 prediction')
    first = columns[...,0]
    scale = np.max(np.abs(first),axis=-1,keepdims=True)
    first = first / np.maximum(scale, np.finfo(float).tiny)
    norm = np.linalg.norm(first,axis=-1,keepdims=True)
    fallback = np.zeros_like(first); fallback[...,0] = 1.
    first = np.where(norm>1e-10,first/np.maximum(norm,1e-10),fallback)
    second = columns[...,1]
    scale = np.max(np.abs(second),axis=-1,keepdims=True)
    second = second / np.maximum(scale,np.finfo(float).tiny)
    second = second - (first*second).sum(-1,keepdims=True)*first
    norm = np.linalg.norm(second,axis=-1,keepdims=True)
    basis = np.eye(3)[np.argmin(np.abs(first),axis=-1)]
    fallback = basis - (first*basis).sum(-1,keepdims=True)*first
    fallback /= np.linalg.norm(fallback,axis=-1,keepdims=True)
    second = np.where(norm>1e-10,second/np.maximum(norm,1e-10),fallback)
    return np.stack((first,second,np.cross(first,second)),axis=-1)


def decode_absolute_actions(raw_actions, stats, *, project_rotation=False):
    """Absolute XYZ denormalization; optionally orthogonalize absolute rotation.

    There is deliberately no current state argument. Current XYZ is never
    added, and current rotation never multiplies a prediction.
    """
    result = np.asarray(raw_actions).copy()
    if result.shape[-1] != 10 or result.dtype.kind != 'f':
        raise ValueError('Absolute actions must be floating arrays ending in 10 coordinates')
    mean, std = np.asarray(stats['pos_mean']), np.asarray(stats['pos_std'])
    if mean.shape != (3,) or std.shape != (3,) or not np.isfinite([mean,std]).all() or not (std>0).all():
        raise ValueError('Invalid absolute XYZ normalization statistics')
    result[..., :3] = result[..., :3]*std + mean
    if project_rotation:
        result[...,3:9] = rotation6_to_matrix(result[...,3:9])[...,:,:2].reshape(*result.shape[:-1],6)
    return result


class ACTRGBAbsolutePolicy(nn.Module):
    """Official ACT CVAE with RGB, current flange state, and H absolute actions.

    forward inputs: rgb[B,C,3,H,W] float RGB [0,1], state[B,10],
    optional actions[B,horizon,10] and is_pad[B,horizon]. Outputs are a dict
    with actions[B,horizon,10], scalar kl, and is_pad_logits[B,horizon,1].
    Passing actions enables the training posterior; omit actions for zero-z
    prior inference, including validation metrics and deployment predictions.
    """

    def __init__(self, config: dict | None = None, *, pretrained: bool = True):
        super().__init__()
        supplied = {} if config is None else dict(config)
        names = list(supplied.get('camera_names', ['zed_left']))
        if not names or len(set(names)) != len(names):
            raise ValueError('camera_names must contain distinct camera names')
        if supplied.get('use_depth', False):
            raise ValueError('The original ACT RGB adaptation does not accept depth')
        state_dim = int(supplied.get('state_dim', 10))
        if state_dim != 10:
            raise ValueError('Current state must be flange XYZ3+rot6+grasp1')
        if supplied.get('use_camera_extrinsics', False):
            raise ValueError('Camera extrinsics are excluded from this policy input')
        encoding = supplied.get('action_encoding', 'absolute_base_flange')
        if encoding not in ('absolute_base_flange', 'absolute_marker_grasp'):
            raise ValueError('Absolute policy requires an absolute base-flange or marker-grasp encoding')
        if any(key in supplied for key in ('delta_translation_frame','delta_rotation_definition','delta_decode')):
            raise ValueError('Relative-action configuration cannot be loaded as absolute actions')
        reference_frame = supplied.get('output_reference_frame', 'robot_base')
        if reference_frame not in ('robot_base', 'desk_marker'):
            raise ValueError('Absolute outputs must use robot_base or desk_marker reference frame')
        self.config = dict(
            official_repository='https://github.com/tonyzhaozh/act',
            official_commit=OFFICIAL_COMMIT,
            camera_names=names,
            horizon=int(supplied.get('horizon', 8)),
            state_dim=state_dim, action_dim=10, use_camera_extrinsics=False,
            hidden_dim=int(supplied.get('hidden_dim', 512)),
            dim_feedforward=int(supplied.get('dim_feedforward', 3200)),
            encoder_layers=int(supplied.get('encoder_layers', 4)),
            decoder_layers=int(supplied.get('decoder_layers', 7)),
            heads=int(supplied.get('heads', 8)), dropout=float(supplied.get('dropout', .1)),
            latent_dim=32, pre_norm=False, backbone='resnet18',
            lr=float(supplied.get('lr', 1e-5)),
            lr_backbone=float(supplied.get('lr_backbone', 1e-5)),
            weight_decay=float(supplied.get('weight_decay', 1e-4)),
            kl_weight=float(supplied.get('kl_weight', 10)),
            use_depth=False, action_loss='official_ACT_L1',
            grasp_execution='clip_to_0_1_then_threshold_0.5',
        )
        self.config.update(ABSOLUTE_CONTRACT)
        if encoding == 'absolute_marker_grasp':
            self.config.update(
                action_encoding=encoding,
                input_reference_frame=reference_frame,
                output_reference_frame=reference_frame,
                action_anchor='none; every future pose is directly in desk-marker coordinates',
                action_translation_frame=reference_frame,
                metrics_reference_frame='direct absolute desk-marker grasp poses, metres and degrees')
        for key in ('visual_variant', 'visual_preprocessing_contract', 'visual_alignment_required_at_deployment'):
            if key in supplied:
                self.config[key] = supplied[key]
        if self.config['horizon'] <= 0:
            raise ValueError('horizon must be positive')
        if int(supplied.get('action_dim', 10)) != 10:
            raise ValueError('Cartesian output must have 10 dimensions')
        if int(supplied.get('latent_dim', 32)) != 32:
            raise ValueError('Original ACT latent dimension is 32')
        vendor = Path(supplied.get('vendor_path', DEFAULT_VENDOR)).resolve()
        if not (vendor / 'detr/models/detr_vae.py').is_file():
            raise FileNotFoundError(f'Pinned official ACT vendor not found: {vendor}')
        # Original ACT's backbone imports `util.misc` from the detr directory.
        # Do not import official policy.py or imitate_episodes.py: their entry
        # points parse CLI arguments and import simulation task environments.
        for path in (vendor / 'detr', vendor):
            if str(path) not in sys.path:
                sys.path.insert(0, str(path))
        from detr.models.detr_vae import build
        import detr.models.detr_vae as official
        if Path(official.__file__).resolve() != vendor / 'detr/models/detr_vae.py':
            raise RuntimeError('A different detr module is already loaded')
        args = SimpleNamespace(
            state_dim=self.config['state_dim'], action_dim=10,
            num_queries=self.config['horizon'], camera_names=names,
            hidden_dim=self.config['hidden_dim'],
            dim_feedforward=self.config['dim_feedforward'],
            enc_layers=self.config['encoder_layers'], dec_layers=self.config['decoder_layers'],
            nheads=self.config['heads'], dropout=self.config['dropout'],
            pre_norm=False, backbone='resnet18', position_embedding='sine',
            lr_backbone=self.config['lr_backbone'], dilation=False, masks=False,
            pretrained_backbone=pretrained,
        )
        self.model = build(args)
        self.register_buffer('rgb_mean', torch.tensor([.485, .456, .406])[None, None, :, None, None])
        self.register_buffer('rgb_std', torch.tensor([.229, .224, .225])[None, None, :, None, None])
        self.config['vendor_source_sha256'] = {
            str(path.relative_to(vendor)): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in (vendor / 'detr').rglob('*.py')
        }

    def forward(self, rgb, state, actions=None, is_pad=None, real=None):
        if real is not None:
            if is_pad is not None:
                raise ValueError('Pass either real or is_pad, not both')
            if real.dtype != torch.bool:
                raise ValueError('real must be boolean with True for valid action targets')
            is_pad = ~real
        if rgb.ndim == 4 and len(self.config['camera_names']) == 1:
            rgb = rgb.unsqueeze(1)
        expected = (len(state), len(self.config['camera_names']), 3)
        if rgb.ndim != 5 or tuple(rgb.shape[:3]) != expected:
            raise ValueError(f'RGB must be B,C,3,H,W with first dimensions {expected}')
        if state.ndim != 2 or state.shape[1] != self.config['state_dim']:
            raise ValueError(f'state must be B,{self.config["state_dim"]}')
        if not rgb.is_floating_point():
            raise TypeError('RGB input must be float RGB [0,1]')
        if actions is not None:
            if actions.shape != (len(state), self.config['horizon'], 10):
                raise ValueError('Training actions must be B,horizon,10')
            if is_pad is None:
                is_pad = torch.zeros(actions.shape[:2], device=actions.device, dtype=torch.bool)
            if is_pad.shape != actions.shape[:2] or is_pad.dtype != torch.bool:
                raise ValueError('is_pad must be boolean B,horizon')
            if bool(is_pad.all(-1).any()):
                raise ValueError('Each sample needs at least one valid future target')
        elif is_pad is not None:
            raise ValueError('Inference does not accept a future padding mask')
        normalized_rgb = (rgb - self.rgb_mean) / self.rgb_std
        prediction, pad_logits, (mu, logvar) = self.model(state, normalized_rgb, None, actions, is_pad)
        kl = state.new_zeros(()) if mu is None else (
            -.5 * (1 + logvar - mu.square() - logvar.exp())).sum(-1).mean()
        return dict(actions=prediction, kl=kl, is_pad_logits=pad_logits)

    def loss(self, result, actions, is_pad=None):
        """Original ACT objective: action L1 + kl_weight * CVAE KL.

        No padded windows should be used in our demonstrations. This preserves
        the official implementation's masking denominator for compatibility.
        is_pad head is retained in the architecture but has no supervised loss,
        as in official ACT; collected endpoint is not a task-success label.
        """
        absolute = F.l1_loss(actions, result['actions'], reduction='none')
        if is_pad is not None:
            absolute = absolute * (~is_pad).unsqueeze(-1)
        l1 = absolute.mean()
        return dict(l1=l1, kl=result['kl'], loss=l1 + self.config['kl_weight'] * result['kl'])

    def configure_optimizers(self):
        groups = [
            dict(params=[parameter for name, parameter in self.named_parameters()
                         if 'backbone' not in name and parameter.requires_grad]),
            dict(params=[parameter for name, parameter in self.named_parameters()
                         if 'backbone' in name and parameter.requires_grad],
                 lr=self.config['lr_backbone']),
        ]
        return torch.optim.AdamW(groups, lr=self.config['lr'], weight_decay=self.config['weight_decay'])

    @staticmethod
    def decode_actions(raw_actions, stats):
        """Physical absolute base-flange XYZ/rot6/grasp, independent of current state."""
        return decode_absolute_actions(raw_actions, stats, project_rotation=True)

    @staticmethod
    def gripper_execution(actions):
        """Decode raw physical grasp regression scores; no robot is contacted."""
        score = actions[..., 9].clamp(0, 1)
        return score, (score >= .5).to(torch.int64)



