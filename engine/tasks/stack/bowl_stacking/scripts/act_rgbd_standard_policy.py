"""Official ACT RGB policy with a small, explicit metric-depth branch.

The RGB DETRVAE and its pinned vendor implementation remain the source of the
policy architecture.  Depth is metric metres and is represented by two input
channels: normalized depth and an explicit validity mask.  Invalid samples
are zero in both the depth channel and the mask channel.  The depth feature is
added to the projected ResNet feature before the unchanged ACT transformer.
"""
from __future__ import annotations

from typing import Any

import torch
from torch import nn
from torch.nn import functional as F

from act_rgb_standard_policy import StandardACTRGB


class StandardACTRGBD(StandardACTRGB):
    """Standard ACT RGB policy augmented with causal current-frame depth."""

    def __init__(self, config: dict | None = None, *, pretrained: bool = True):
        supplied = {} if config is None else dict(config)
        base_config = dict(supplied)
        base_config['use_depth'] = False
        super().__init__(base_config, pretrained=pretrained)
        self.config.update(
            use_depth=True,
            depth_description=(
                'Metric depth in metres plus an explicit valid mask; invalid '
                'depth is zeroed before a lightweight CNN and no depth '
                'pretrained weights are used.'
            ),
            depth_min_m=float(supplied.get('depth_min_m', 0.05)),
            depth_max_m=float(supplied.get('depth_max_m', 5.0)),
            depth_scale_m=float(supplied.get('depth_scale_m', 5.0)),
        )
        if self.config['depth_min_m'] <= 0:
            raise ValueError('depth_min_m must be positive')
        if self.config['depth_max_m'] <= self.config['depth_min_m']:
            raise ValueError('depth_max_m must exceed depth_min_m')
        if self.config['depth_scale_m'] <= 0:
            raise ValueError('depth_scale_m must be positive')
        hidden_dim = self.config['hidden_dim']
        depth_width = min(128, max(32, hidden_dim // 8))
        self.depth_encoder = nn.Sequential(
            nn.Conv2d(2, depth_width, kernel_size=5, stride=2, padding=2),
            nn.GroupNorm(8, depth_width),
            nn.GELU(),
            nn.Conv2d(depth_width, depth_width * 2, kernel_size=3, stride=2, padding=1),
            nn.GroupNorm(8, depth_width * 2),
            nn.GELU(),
            nn.Conv2d(depth_width * 2, hidden_dim, kernel_size=3, stride=2, padding=1),
        )

    def _prepare_depth(self, depth: torch.Tensor, rgb: torch.Tensor) -> torch.Tensor:
        camera_count = len(self.config['camera_names'])
        if depth.ndim == 3:
            depth = depth.unsqueeze(1)
        if depth.ndim == 4:
            depth = depth.unsqueeze(2)
        if depth.ndim != 5:
            raise ValueError('depth must be B,C,H,W or B,C,1,H,W')
        expected = (rgb.shape[0], camera_count, 1, rgb.shape[-2], rgb.shape[-1])
        if tuple(depth.shape) != expected:
            raise ValueError(f'depth must have shape {expected}, got {tuple(depth.shape)}')
        depth = depth[:, :, 0].to(device=rgb.device, dtype=rgb.dtype)
        valid = torch.isfinite(depth)
        valid = valid & (depth > self.config['depth_min_m'])
        valid = valid & (depth < self.config['depth_max_m'])
        cleaned = torch.where(valid, depth / self.config['depth_scale_m'], torch.zeros_like(depth))
        return torch.stack((cleaned, valid.to(dtype=rgb.dtype)), dim=2)

    def forward(
        self, rgb: torch.Tensor, state: torch.Tensor, depth: torch.Tensor,
        actions: torch.Tensor | None = None, is_pad: torch.Tensor | None = None,
        real: torch.Tensor | None = None,
    ) -> dict[str, Any]:
        if rgb.ndim == 4 and len(self.config['camera_names']) == 1:
            rgb_for_depth = rgb
        elif rgb.ndim == 5:
            # Keep one depth tensor per RGB camera.  The depth encoder is
            # flattened over B*C and the forward hook consumes features in
            # the same camera order as the RGB backbone.
            rgb_for_depth = rgb
        else:
            raise ValueError('RGB shape is invalid')
        depth_input = self._prepare_depth(depth, rgb_for_depth)
        depth_features = self.depth_encoder(depth_input.flatten(0, 1))
        depth_features = depth_features.reshape(
            depth_input.shape[0], depth_input.shape[1], depth_features.shape[1],
            depth_features.shape[-2], depth_features.shape[-1],
        )
        camera_index = {'value': 0}

        def add_depth(_module: nn.Module, _inputs: tuple[torch.Tensor, ...], output: torch.Tensor) -> torch.Tensor:
            index = camera_index['value']
            camera_index['value'] += 1
            if index >= depth_features.shape[1]:
                raise RuntimeError('RGB and depth camera counts do not match')
            fused = F.interpolate(
                depth_features[:, index], size=output.shape[-2:], mode='bilinear', align_corners=False
            )
            return output + fused.to(dtype=output.dtype)

        handle = self.model.input_proj.register_forward_hook(add_depth)
        try:
            return super().forward(rgb, state, actions=actions, is_pad=is_pad, real=real)
        finally:
            handle.remove()


ACTRGBDStandardPolicy = StandardACTRGBD

