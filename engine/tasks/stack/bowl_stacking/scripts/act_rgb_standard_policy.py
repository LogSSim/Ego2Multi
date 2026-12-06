"""RGB Cartesian adaptation of Tony Zhao's original ACT implementation.

Only the official DETRVAE's state/action dimensions are decoupled. State is
current flange XYZ + row-major rotation-6D + grasp, followed by one base-frame
camera XYZ + rotation-6D per RGB camera. Actions are future flange XYZ +
rotation-6D + grasp. No depth, done head, environment, or hardware is imported.

The caller normalizes state and target coordinates using train-split-only
statistics. Grasp must stay on the physical 0=open, 1=closed scale, so the
standard ACT regression output can be clipped to [0, 1] and thresholded at 0.5.
The caller supplies complete future action chunks (t+1 ... t+H); this module
never receives a future image or a future state in its decoder conditioning.
"""
from __future__ import annotations

import hashlib
from pathlib import Path
import sys
from types import SimpleNamespace

import torch
from torch import nn
from torch.nn import functional as F


OFFICIAL_COMMIT = '742c753c0d4a5d87076c8f69e5628c79a8cc5488'
DEFAULT_VENDOR = Path(__file__).resolve().parents[1] / 'our_data' / 'robot_act_20261014' / 'act_official_vendor'


class StandardACTRGB(nn.Module):
    """Official ACT CVAE with H Cartesian actions and 1+ RGB cameras.

    forward inputs: rgb[B,C,3,H,W] float RGB [0,1], state[B,10+9*C],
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
        self.config = dict(
            official_repository='https://github.com/tonyzhaozh/act',
            official_commit=OFFICIAL_COMMIT,
            camera_names=names,
            horizon=int(supplied.get('horizon', 8)),
            state_dim=10 + 9 * len(names) + int(supplied.get('extra_state_dim', 0)), action_dim=10,
            extra_state_dim=int(supplied.get('extra_state_dim', 0)),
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
        if self.config['horizon'] <= 0:
            raise ValueError('horizon must be positive')
        if self.config['extra_state_dim'] not in (0, 8):
            raise ValueError('extra_state_dim must be 0 or 8 (two XYZ positions and two validity flags)')
        if int(supplied.get('state_dim', self.config['state_dim'])) != self.config['state_dim']:
            raise ValueError('state_dim must be 10 + 9 * num_cameras + extra_state_dim')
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
    def gripper_execution(actions):
        """Decode raw physical grasp regression scores; no robot is contacted."""
        score = actions[..., 9].clamp(0, 1)
        return score, (score >= .5).to(torch.int64)


# Descriptive alias for callers; both names refer to the exact same module.
ACTRGBStandardPolicy = StandardACTRGB
