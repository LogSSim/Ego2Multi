"""Cache invariant attention context within each 20-step Euler rollout."""
import math

import torch
from torch.nn import functional as F


def cross_context(attention, ctx, padding, bias):
    dim = attention.embed_dim
    heads = attention.num_heads
    batch, length = ctx.shape[:2]
    head_dim = dim // heads
    weight, intercept = attention.in_proj_weight, attention.in_proj_bias
    keys, values = F.linear(ctx.transpose(0, 1), weight[dim:], intercept[dim:]).unflatten(-1, (2, dim)).unbind(-2)
    keys = keys.contiguous().view(length, batch * heads, head_dim).transpose(0, 1)
    values = values.contiguous().view(length, batch * heads, head_dim).transpose(0, 1)
    pad = torch.zeros_like(padding, dtype=ctx.dtype).masked_fill_(padding, float("-inf"))
    mask = pad.view(batch, 1, 1, length).expand(-1, heads, -1, -1).reshape(batch * heads, 1, length)
    if bias is not None:
        mask = bias + mask
    return keys, values, mask


def cross_query(attention, query, context):
    keys, values, mask = context
    batch, frames, dim = query.shape
    heads = attention.num_heads
    head_dim = dim // heads
    out_weight, out_bias = attention.out_proj.weight, attention.out_proj.bias
    q = F.linear(query.transpose(0, 1), attention.in_proj_weight[:dim], attention.in_proj_bias[:dim])
    q = q.view(frames, batch * heads, head_dim).transpose(0, 1)
    if type(attention) is torch.nn.MultiheadAttention:
        # Keep the released baseline's explicit attention calculation.
        scaled = q * math.sqrt(1.0 / head_dim)
        attention_weights = torch.baddbmm(mask, scaled, keys.transpose(-2, -1)).softmax(dim=-1)
        hidden = torch.bmm(attention_weights, values).transpose(0, 1)
    else:
        # The two-view model uses the existing scaled-dot-product attention path.
        dims = (batch, heads, -1, head_dim)
        dense = F.scaled_dot_product_attention(q.view(dims), keys.view(dims), values.view(dims),
                                               mask.view(batch, heads, -1, keys.shape[1]), 0.0, False)
        hidden = dense.permute(2, 0, 1, 3)
    output = F.linear(hidden.contiguous().view(frames * batch, dim), out_weight, out_bias)
    return output.view(frames, batch, dim).transpose(0, 1)


def ordinary_context(model, rgb, states, mask, anchor, pcd):
    n, count = states.shape[:2]
    visual = model.rgb_embed(rgb)
    features = model.state_proj(states)
    if model.use_pcd_features and pcd is not None and pcd.dim() == 4:
        features = features + model.pcd_alpha * model.pcd_encoder(pcd)
    features = features + model.state_pos_emb[:, :count, :]
    visible = visual.size(1)
    ctx = model.ctx_norm(torch.cat((features, visual), dim=1))
    padding = torch.cat((~mask, torch.zeros((n, visible), dtype=torch.bool, device=rgb.device)), dim=1)
    bias = model._generate_spatial_bias(anchor, count, visible) if model.use_region_attn and anchor is not None else None
    memory = [cross_context(block.cross_attn, ctx, padding, bias) for block in model.decoder]
    aux = {}
    weights = (~padding).float().unsqueeze(-1)
    summary = (ctx * weights).sum(dim=1) / weights.sum(dim=1).clamp(min=1e-6)
    if not model.use_done_in_flow:
        aux["done_logit"] = model.head_done(summary)
    if model.use_aux_visual_foresight:
        aux["trace_pred"] = model.head_2d_trace(summary).view(n, model.pred_horizon, model.num_trace_targets, 2)
    if model.use_aux_temporal_contrastive:
        aux["ict_fut_pred"] = model.head_future_state(features)
    return memory, aux


def attach(model):
    prior = model.forward
    fixed = None
    states = None

    def evaluate(*, x_rgb, x_ict, ict_mask, x_t, t, x_pcd=None, anchor_uv=None):
        nonlocal fixed, states
        if model.training:
            return prior(x_rgb=x_rgb, x_ict=x_ict, ict_mask=ict_mask, x_t=x_t, t=t, x_pcd=x_pcd, anchor_uv=anchor_uv)
        obs = (x_rgb, x_ict, ict_mask, anchor_uv, x_pcd)
        if fixed is None or not all(a is b for a, b in zip(fixed, obs, strict=True)):
            fixed = obs
            states = ordinary_context(model, *obs)
        memory, aux = states
        q = model.action_proj(x_t) + model.pos_embed.unsqueeze(0) + model.time_mlp(t).unsqueeze(1)
        for block, context in zip(model.decoder, memory, strict=True):
            if block.use_pre_norm:
                self_result, _ = block.self_attn(block.norm1(q), block.norm1(q), block.norm1(q))
                q = q + self_result
                q = q + cross_query(block.cross_attn, block.norm2(q), context)
                q = q + block.mlp(block.norm3(q))
            else:
                self_result, _ = block.self_attn(q, q, q)
                q = block.norm1(q + self_result)
                q = block.norm2(q + cross_query(block.cross_attn, q, context))
                q = block.norm3(q + block.mlp(q))
        return dict(aux, v_pred=model.head_v(q))

    model.forward = evaluate


def reuse_padding(wrapper_class, batch_size):
    """Keep the same fixed-batch shapes without rebuilding observation tensors every step."""
    def forward(wrapper, **inputs):
        n = len(inputs["x_t"])
        if n == batch_size:
            return {"v_pred": wrapper.model(**inputs)["v_pred"]}
        observation = {name: item for name, item in inputs.items() if name not in ("x_t", "t")}
        earlier = getattr(wrapper, "_reused_inputs", None)

        def pad(item):
            return torch.cat((item, item[-1:].expand(batch_size - n, *item.shape[1:])))

        if earlier is None or not all(item is earlier[0].get(name) for name, item in observation.items()):
            earlier = observation, {name: pad(item) for name, item in observation.items()}
            wrapper._reused_inputs = earlier
        result = wrapper.model(**earlier[1], x_t=pad(inputs["x_t"]), t=pad(inputs["t"]))
        return {"v_pred": result["v_pred"][:n]}

    wrapper_class.forward = forward
