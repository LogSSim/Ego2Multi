"""HumanEgo's ICT loader on strictly contiguous, verified 1118 HEAD labels."""
from __future__ import annotations

from functools import lru_cache
import importlib
import json
from pathlib import Path

import numpy as np
import torch

official = importlib.import_module('training.FlowMatchingDataloader')
official.read_json = lru_cache(maxsize=12000)(official.read_json)


def strict_starts(valid, indices, timestamps_ns, horizon=50, max_gap_s=.12):
    valid, indices, timestamps_ns = map(np.asarray, (valid, indices, timestamps_ns))
    result = np.zeros(len(valid), bool)
    for row in range(max(0, len(valid)-horizon)):
        interval = slice(row, row+horizon+1)
        gaps = np.diff(timestamps_ns[interval]) / 1e9
        result[row] = (valid[interval].all() and (np.diff(indices[interval]) == 1).all()
                       and (gaps > 0).all() and (gaps <= max_gap_s).all())
    return result


def reference_transform(marker_from_camera, variant):
    if variant == 'head_marker_ICT':
        return np.eye(4)
    if variant == 'head_obj_ICT':
        return np.linalg.inv(marker_from_camera)
    raise ValueError(variant)


def split_episodes(episodes, validation_episode):
    names = sorted(episodes)
    if len(names) != 50 or len(set(names)) != 50 or validation_episode not in names:
        raise ValueError('Expected 50 distinct captures and one specified validation capture')
    return dict(train=[n for n in names if n != validation_episode], validation=[validation_episode])


class Head1118Dataset(official.FlowMatchingDataloader):
    def _build_index(self):
        super()._build_index()
        self.samples = [p for p in self.samples
                        if official.read_json(p)['metadata']['complete_valid_future_steps'] >= self.pred_horizon]

    def __getitem__(self, index):
        result = super().__getitem__(index)
        data = official.read_json(self.samples[index])
        # Use the real calibrated dimensions. The upstream shortcut 2*cx,2*cy
        # is not the image size for the off-centre calibrated ZED principal point.
        uv = np.full(2, np.nan, np.float32)
        anchor = data['entities']['objects'].get(data['metadata']['anchor_key'])
        if anchor is not None:
            camera_point = (np.linalg.inv(np.asarray(data['metadata']['c2w']))
                            @ np.asarray(anchor['T_obj_to_world']))[:3, 3]
            pixel = np.asarray(data['metadata']['k']).reshape(3, 3) @ camera_point
            if camera_point[2] > .05:
                candidate = pixel[:2] / pixel[2] / [data['metadata']['w'], data['metadata']['h']]
                if np.isfinite(candidate).all() and ((candidate >= 0) & (candidate <= 1)).all():
                    uv = candidate.astype(np.float32)
        result['anchor_uv'] = torch.from_numpy(uv)
        return result


def training_statistics(dataset):
    """Same hand-only position statistics as upstream, without loading RGB/futures."""
    values = []
    for path in dataset.samples:
        data = official.read_json(path)
        hand = np.asarray(data['entities']['hands'][dataset.single_hand_side]['T_hand_to_world'], np.float32)
        values.append((dataset._get_T_w2ref(data) @ hand)[:3, 3])
    if not values:
        raise ValueError('No training windows')
    values = np.asarray(values)
    return dict(pos=dict(mean=values.mean(0).astype(float).tolist(),
                         std=np.maximum(values.std(0), 1e-4).astype(float).tolist()))


def load_pair(prepared, variant, config, stats=None):
    prepared = Path(prepared)
    split = json.loads((prepared/'split.json').read_text())
    if [len(split[k]) for k in ['train', 'validation']] != [49, 1]:
        raise ValueError('Expected a 49/1 recording split')
    if set(split['train']) & set(split['validation']):
        raise ValueError('Recording leakage')
    common = dict(image_size=config.image_size, pred_horizon=config.pred_horizon,
                  single_hand=True, single_hand_side='left', max_ict=8,
                  img_name=config.img_name, centric_mode='object_centric',
                  frame_mode='anchor_frame' if variant == 'head_marker_ICT' else 'camera_frame',
                  action_mode='absolute', use_pcd_features=False,
                  use_aux_obj_dynamics=False, use_aux_visual_foresight=False,
                  use_aux_temporal_contrastive=False, hand_tracking_method='aria_mps',
                  use_legacy_image_loading=True, use_legacy_rng=True, seed=config.seed)
    def make(key, augmentation, normalization):
        return Head1118Dataset(sessions=[official.MPSSessions(str(prepared/'sessions'/n)) for n in split[key]],
            enable_augmentation=augmentation, enable_aug_img=config.enable_aug_img,
            enable_aug_rrc=config.enable_aug_rrc, enable_aug_target_jittering=config.enable_aug_target_jittering,
            enable_aug_cutout=config.enable_aug_cutout, enable_aug_interpolation=config.enable_aug_interpolation,
            enable_aug_temporal_stride=False, stats=normalization, **common)
    train = make('train', True, stats)
    if stats is None:
        train.enable_augmentation = False
        stats = training_statistics(train)
        train.pos_mean = np.asarray(stats['pos']['mean'], np.float32)
        train.pos_std = np.asarray(stats['pos']['std'], np.float32)
        train.enable_augmentation = True
    validation = make('validation', False, stats)
    if not len(train) or not len(validation):
        raise ValueError('Empty train or validation dataset after validity/horizon filtering')
    return train, validation, stats, split
