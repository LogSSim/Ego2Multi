"""Resolve the explicitly selected operating hand without changing legacy defaults."""
import json
import numpy as np


def operation_hand(source):
    if 'operation_hand' in source:
        hand = str(source['operation_hand'])
    elif 'hand' in source:
        hand = str(source['hand'])
    else:
        meta = json.loads(str(source.get('metadata_json', '{}')))
        hand = meta.get('operation_hand') or 'right'
    if hand not in ('left', 'right'):
        raise ValueError(f'An explicit operating hand is required, got {hand!r}')
    return hand, int(hand == 'right')


def reflected_gripper_basis(right_basis):
    """Reflect the two anatomical axes and rebuild a proper cross-product Z."""
    return np.diag([-1., 1., 1.]) @ right_basis @ np.diag([1., 1., -1.])
