"""Shared marker-frame nominal pinch-center encoding for Lemon Setting 1."""

import numpy as np


SCHEMA = 'pinch_center_marker_v1'
FREE_TCP_TO_PINCH_M = (-0.002073, 0.000832, 0.012970)
NATIVE_TCP_TO_PINCH_M = FREE_TCP_TO_PINCH_M
TEST_ARMS = ('xarm7', 'aloha2', 'panda', 'ur5e')
POSITION_EPSILON = 1e-8


def representation():
    return {
        'schema': SCHEMA,
        'action_layout': 'marker XYZ pinch center, rotation 6D, binary grasp',
        'free_tcp_to_pinch_m': list(FREE_TCP_TO_PINCH_M),
        'native_tcp_to_pinch_m': {name: list(NATIVE_TCP_TO_PINCH_M) for name in TEST_ARMS},
        'offset_frame': 'local TCP: lateral X, forward Y, right-handed Z',
        'free_offset_source': 'LEMON_OFFSET_TCP_M, median policy TCP-to-object offset from 49 training recordings',
        'native_offset_source': 'LEMON_OFFSET_TCP_M in original prepare/build-model inward pad calibration',
        'hand_state_frame': 'pinch center; object-relative hand positions also translated',
        'images': 'unchanged paired FIX/right-side arm-removed RGB and virtual gripper',
        'rotation_and_grasp': 'unchanged',
    }


def local_displacement(rotations, offset):
    return np.asarray(rotations) @ np.asarray(offset)


def tcp_targets_to_pinch(positions, rotations, offset):
    return np.asarray(positions) + local_displacement(rotations, offset)


def pinch_targets_to_tcp(positions, rotations, offset):
    return np.asarray(positions) - local_displacement(rotations, offset)


def canonicalize_hand_pose(hand, offset):
    pose = np.asarray(hand).copy()
    pose[..., :3, 3] = tcp_targets_to_pinch(pose[..., :3, 3], pose[..., :3, :3], offset)
    return pose


def rotations_from_6d(encoded):
    # ICT encodes the first two columns in row-major order.
    values = encoded.reshape(*encoded.shape[:-1], 3, 2)
    first, second = values[..., 0], values[..., 1]
    first = first / np.maximum(np.linalg.norm(first, axis=-1, keepdims=True), POSITION_EPSILON)
    second = second - np.sum(first * second, axis=-1, keepdims=True) * first
    second = second / np.maximum(np.linalg.norm(second, axis=-1, keepdims=True), POSITION_EPSILON)
    return np.stack((first, second, np.cross(first, second)), axis=-1)


def _map_position(values, orientation, before, after, offset):
    old_mean, old_std = before
    mean, std = after
    position = values * (old_std + POSITION_EPSILON) + old_mean
    if orientation is not None:
        position = tcp_targets_to_pinch(position, rotations_from_6d(orientation), offset)
    return (position - mean) / (std + POSITION_EPSILON)


def convert_split(actions, tokens, mask, before, after, offset=FREE_TCP_TO_PINCH_M):
    """Convert only position slices in the two existing decoded-in-memory tensors."""
    old = tuple(np.asarray(before['pos'][key], dtype=np.float32) for key in ('mean', 'std'))
    new = tuple(np.asarray(after['pos'][key], dtype=np.float32) for key in ('mean', 'std'))
    displacement = np.asarray(offset, dtype=np.float32)
    for first in range(0, len(actions), 1024):
        batch = slice(first, first + 1024)
        action = actions[batch]
        action[..., :3] = _map_position(action[..., :3], action[..., 3:9], old, new, displacement)

        states = tokens[batch]
        valid = mask[batch]
        hand = valid & (states[..., 0] == 1)
        objects = valid & np.isin(states[..., 0], (3, 4))
        states[hand, 1:4] = _map_position(states[hand, 1:4], states[hand, 4:10], old, new, displacement)
        states[hand, 10:13] = _map_position(states[hand, 10:13], None, old, new, displacement)
        states[objects, 1:4] = _map_position(states[objects, 1:4], None, old, new, displacement)
        states[objects, 10:13] = _map_position(states[objects, 10:13], states[objects, 13:19], old, new, displacement)
