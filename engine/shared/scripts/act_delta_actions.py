"""RGB ACT delta-action contract, with no model or hardware dependencies.

Every future pose is relative to the *same observed current flange*. Translation
is a base-frame displacement; rotation is a current-flange-frame relative SO(3)
rotation. This is not a sequence of incremental deltas to accumulate.
"""
from __future__ import annotations

import numpy as np


DELTA_CONTRACT = dict(
    action_encoding='current_flange_relative_delta',
    action_anchor='same current causal observed base-flange pose for all t+1..t+8 outputs',
    delta_translation_frame='robot_base: delta_xyz = future_xyz - current_xyz, metres',
    delta_rotation_definition='R_delta = R_current.T @ R_future; interleaved row-major R_delta[:, :2].reshape(6)',
    delta_decode='xyz_future = xyz_current + delta_xyz; R_future = R_current @ R_delta; gripper score stays absolute',
    action_normalization='delta XYZ uses separate train-window-only mean/std with 0.01 m std floor; relative rot6 and absolute grasp unnormalized',
    metrics_reference_frame='decoded absolute robot_base flange poses, metres and degrees',
)


def rotation6_to_matrix(value):
    """Project interleaved first-two-column 6D values onto SO(3).

    Exact 6D target rotations are unchanged. Arbitrary network outputs use
    Gram-Schmidt. Degenerate columns get a deterministic orthogonal fallback,
    so a finite regression output always decodes to a proper rotation.
    """
    value = np.asarray(value)
    if value.shape[-1:] != (6,) or not np.isfinite(value).all():
        raise ValueError('rotation6 must be finite with a final dimension of 6')
    columns = value.astype(np.float64).reshape(*value.shape[:-1], 3, 2)
    first = columns[..., 0]
    first_scale = np.max(np.abs(first), axis=-1, keepdims=True)
    first = np.divide(first, first_scale, out=np.zeros_like(first), where=first_scale > 0)
    norm = np.linalg.norm(first, axis=-1, keepdims=True)
    x = np.divide(first, norm, out=np.zeros_like(first), where=norm > 1e-10)
    x = np.where(norm > 1e-10, x, np.array([1., 0., 0.]))
    second = columns[..., 1]
    second_scale = np.max(np.abs(second), axis=-1, keepdims=True)
    second = np.divide(second, second_scale, out=np.zeros_like(second), where=second_scale > 0)
    second = second - np.sum(x * second, axis=-1, keepdims=True) * x
    norm = np.linalg.norm(second, axis=-1, keepdims=True)
    # Choose the coordinate axis least parallel to x for an orthogonal fallback.
    axis = np.eye(3)[np.argmin(np.abs(x), axis=-1)]
    fallback = axis - np.sum(x * axis, axis=-1, keepdims=True) * x
    fallback /= np.linalg.norm(fallback, axis=-1, keepdims=True)
    y = np.divide(second, norm, out=np.zeros_like(second), where=norm > 1e-8)
    y = np.where(norm > 1e-8, y, fallback)
    z = np.cross(x, y)
    z /= np.linalg.norm(z, axis=-1, keepdims=True)
    y = np.cross(z, x)
    return np.stack([x, y, z], axis=-1)


def matrix_to_rotation6(matrix):
    matrix = np.asarray(matrix)
    if matrix.shape[-2:] != (3, 3) or not np.isfinite(matrix).all():
        raise ValueError('rotation matrix must be finite with final dimensions 3,3')
    return matrix[..., :2].reshape(*matrix.shape[:-2], 6)


def _anchor_for(anchor, actions):
    anchor, actions = np.asarray(anchor), np.asarray(actions)
    if anchor.shape[-1:] != (10,) or actions.shape[-1:] != (10,):
        raise ValueError('anchor and actions must end in XYZ3 + rotation6 + grasp1')
    if anchor.ndim == actions.ndim - 1:
        anchor = np.expand_dims(anchor, -2)
    try:
        return np.broadcast_to(anchor, actions.shape)
    except ValueError as exc:
        raise ValueError('anchor must be a single current pose per action chunk') from exc


def encode_delta_actions(anchor, absolute):
    """Encode raw physical absolute future actions against one current pose."""
    absolute = np.asarray(absolute)
    current = _anchor_for(anchor, absolute)
    if not np.isfinite(current).all() or not np.isfinite(absolute).all():
        raise ValueError('anchor and absolute actions must be finite')
    result = absolute.astype(np.result_type(absolute.dtype, np.float32), copy=True)
    result[..., :3] = absolute[..., :3] - current[..., :3]
    relative = np.swapaxes(rotation6_to_matrix(current[..., 3:9]), -1, -2) @ rotation6_to_matrix(absolute[..., 3:9])
    result[..., 3:9] = matrix_to_rotation6(relative)
    return result


def normalize_delta_actions(delta, stats):
    result = np.asarray(delta).astype(np.float32, copy=True)
    result[..., :3] = (result[..., :3] - np.asarray(stats['delta_pos_mean'], np.float32)) / np.asarray(stats['delta_pos_std'], np.float32)
    return result


def decode_delta_actions(anchor, actions, stats=None):
    """Decode an entire chunk relative to one current pose; no accumulation.

    Pass normalization stats for raw network outputs; omit stats for physical
    (unnormalized) deltas. Gripper scores are copied unchanged. Clip/threshold
    them at execution time, after decoding, using the normal ACT convention.
    """
    delta = np.asarray(actions)
    current = _anchor_for(anchor, delta)
    if not np.isfinite(current).all() or not np.isfinite(delta).all():
        raise ValueError('anchor and delta actions must be finite')
    result = delta.astype(np.result_type(delta.dtype, np.float32), copy=True)
    if stats is not None:
        result[..., :3] = result[..., :3] * np.asarray(stats['delta_pos_std']) + np.asarray(stats['delta_pos_mean'])
    result[..., :3] += current[..., :3]
    absolute_rotation = rotation6_to_matrix(current[..., 3:9]) @ rotation6_to_matrix(delta[..., 3:9])
    result[..., 3:9] = matrix_to_rotation6(absolute_rotation)
    return result
