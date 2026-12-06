"""Dual-view marker ICT with a shared RGB or RGB+optical-Z patch projection."""
import torch
from torch import nn

from two_view_policy import TwoHeadMarkerICT


class HybridMarkerICT(TwoHeadMarkerICT):
    def __init__(self, cfg):
        super().__init__(cfg)
        if cfg.view_channels not in (3, 4):
            raise ValueError("Expected RGB or RGB-D per view")
        if cfg.view_channels == 4:
            proj = self.rgb_embed.proj
            self.rgb_embed.proj = nn.Conv2d(4, proj.out_channels, proj.kernel_size, proj.stride)

    def warm_start(self, state):
        state = state.copy()
        if self.rgb_embed.proj.in_channels == 4:
            weight = state["rgb_embed.proj.weight"]
            state["rgb_embed.proj.weight"] = torch.cat([weight, torch.zeros_like(weight[:, :1])], 1)
        missing, unexpected = self.load_state_dict(state, strict=False)
        if missing != ["rgb_embed.side_bias"] or unexpected:
            raise ValueError(f"Incompatible single-head initialization: {missing}, {unexpected}")


@torch.inference_mode()
def trajectory(model, image, ict, mask, uv, noise, steps):
    x = noise.clone()
    for step in range(steps):
        t = x.new_full((len(x), 1), step / steps)
        x += model(x_rgb=image, x_ict=ict, ict_mask=mask, anchor_uv=uv, x_t=x, t=t)["v_pred"].float()/steps
    if not torch.isfinite(x).all():
        raise FloatingPointError("Nonfinite predicted trajectory")
    return x
