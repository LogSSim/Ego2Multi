"""Official HumanEgo flow-matching core with missing-anchor handling."""
from __future__ import annotations

import torch
from training.FlowMatchingModel import FlowMatchingModel


class ICT6DPolicy(FlowMatchingModel):
    def _generate_spatial_bias(self, anchor_uv, T_ict, N_vis):
        valid = torch.isfinite(anchor_uv).all(dim=-1)
        safe = torch.nan_to_num(anchor_uv, nan=.5)
        bias = super()._generate_spatial_bias(safe, T_ict, N_vis)
        # An absent observed ring has no fabricated image-center spotlight.
        return bias * valid.repeat_interleave(self.num_heads).to(bias.dtype)[:, None, None]


def make_policy(config):
    return ICT6DPolicy(single_hand=True, pred_horizon=config['horizon'], max_ict=config['max_ict'],
        img_size=tuple(config['image_size']), patch_size=16, vision_embed_dim=384,
        num_decoder_layers=6, num_heads=8, mlp_ratio=4., dropout=.05,
        use_pcd_features=False, use_aux_obj_dynamics=False, use_aux_visual_foresight=False,
        use_aux_temporal_contrastive=False, use_region_attn=True,
        use_pre_norm=True, use_ctx_norm=True, use_done_in_flow=False)
