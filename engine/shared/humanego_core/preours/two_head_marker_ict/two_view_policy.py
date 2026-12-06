"""Two-view conditioning for the original HumanEgo flow-matching model."""
from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from ict_6d_policy import ICT6DPolicy
from training.FlowMatchingModel import PatchEmbed


class ViewPatchEmbed(PatchEmbed):
    def __init__(self, embed_dim, patch_size):
        super().__init__(3, embed_dim, patch_size)
        self.side_bias = nn.Parameter(torch.zeros(1, 1, embed_dim))

    def forward(self, views):
        head = super().forward(views[:, 0].contiguous())
        if views.shape[1] == 1:
            return head
        side = self.proj(views[:, 1].contiguous())
        side = F.avg_pool2d(side, 2, stride=2, ceil_mode=True, count_include_pad=False)
        return torch.cat([head, side.flatten(2).transpose(1, 2)+self.side_bias.to(side.dtype)], dim=1)


class WithoutWeightsAttention(nn.MultiheadAttention):
    def forward(self, query, key, value, *, key_padding_mask=None, attn_mask=None):
        # The HumanEgo block only uses the attention output.
        if attn_mask is not None and key_padding_mask is not None and key_padding_mask.dtype == torch.bool:
            key_padding_mask = torch.zeros_like(key_padding_mask,dtype=attn_mask.dtype).masked_fill_(
                key_padding_mask,float("-inf"))
        return super().forward(query,key,value,need_weights=False,key_padding_mask=key_padding_mask,
                               attn_mask=attn_mask)


class TwoHeadMarkerICT(ICT6DPolicy):
    def __init__(self, cfg):
        super().__init__(single_hand=True, pred_horizon=cfg.pred_horizon,
            max_ict=cfg.max_ict, img_size=tuple(cfg.image_size), patch_size=cfg.patch_size,
            vision_embed_dim=cfg.vision_embed_dim, num_decoder_layers=cfg.num_decoder_layers,
            num_heads=cfg.num_heads, mlp_ratio=cfg.mlp_ratio, dropout=cfg.dropout,
            horizon_weighting=cfg.model_horizon_weighting, horizon_beta=cfg.model_horizon_beta,
            use_pcd_features=False, use_aux_obj_dynamics=False, use_aux_visual_foresight=False,
            use_aux_temporal_contrastive=False, use_region_attn=True,
            use_pre_norm=cfg.use_pre_norm, use_ctx_norm=cfg.use_ctx_norm, use_done_in_flow=False)
        self.rgb_embed = ViewPatchEmbed(cfg.vision_embed_dim, cfg.patch_size)
        for block in self.decoder:
            for field in ("self_attn","cross_attn"):
                setattr(block, field, WithoutWeightsAttention(cfg.vision_embed_dim, cfg.num_heads,
                                                             dropout=cfg.dropout, batch_first=True))

    def _generate_spatial_bias(self, anchor_uv, T_ict, N_vis):
        h, w = (dim//self.patch_size for dim in self.img_size)
        if N_vis == h*w:
            return super()._generate_spatial_bias(anchor_uv[:,0],T_ict,N_vis)
        head = torch.nan_to_num(anchor_uv[:,0],nan=.5)
        side = torch.nan_to_num(anchor_uv[:,1],nan=.5)
        def distance(uv, x, y):
            return (x[None,None,:]-uv[:,0,None,None]*w)**2 + (y[None,:,None]-uv[:,1,None,None]*h)**2
        x = torch.arange(w,device=head.device,dtype=head.dtype)
        y = torch.arange(h,device=head.device,dtype=head.dtype)
        head_dist = distance(head,x,y).flatten(1)
        sx = (x[0::2]+x[1::2])/2
        sy = (y[0:2*(h//2):2]+y[1::2])/2
        if h%2:
            sy = torch.cat([sy,y[-1:]])
        side_dist = distance(side,sx,sy).flatten(1)
        valid = torch.isfinite(anchor_uv).all(dim=-1)
        sigma_sq = (w*self.spatial_sigma.clamp(.05,1.))**2
        scores = -torch.cat([head_dist*valid[:,0,None], side_dist*valid[:,1,None]],dim=1)/(2*sigma_sq)
        bias = F.pad(scores,(T_ict,0))
        return bias[:,None,None,:].expand(-1,self.num_heads,self.pred_horizon,-1).reshape(
            -1,self.pred_horizon,T_ict+N_vis)
