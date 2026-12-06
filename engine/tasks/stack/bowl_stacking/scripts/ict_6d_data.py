"""Single-left RGB adapter for HumanEgo's 20D, full-SE(3) ICT tokens."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import sys

import numpy as np
import torch
from torch.utils.data import Dataset

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from prepare_ict_object_6d import digest, write_json
from train_our_data_act import windows
from utils.utils_math import normalize_o6d, o6d_to_rotmat


def poses_from_actions(actions):
    actions = np.asarray(actions)
    result = np.broadcast_to(np.eye(4), (*actions.shape[:-1], 4, 4)).copy()
    result[..., :3, 3] = actions[..., :3]
    r6 = normalize_o6d(actions[..., 3:9].reshape(-1, 6)).reshape(*actions.shape[:-1], 3, 2)
    result[..., :3, :2] = r6
    result[..., :3, 2] = np.cross(r6[..., 0], r6[..., 1])
    return result


def encode_pose(pose, mean, std):
    return np.r_[(pose[:3, 3]-mean)/(std+1e-8),
                 normalize_o6d(pose[:3, :2].reshape(6))].astype(np.float32)


def build_ict(T_base_grasp, T_base_objects, object_valid, grasp, mean, std, max_ict=8):
    """Matches the official builder: hand, anchor=ring, other=lemon, pads.

    Object inputs are actual 4x4 estimates. Both their global pose and the full
    inverse(T_base_object) @ T_base_grasp relation are encoded, including R.
    """
    tokens = np.zeros((max_ict, 20), np.float32)
    mask = np.zeros(max_ict, bool)
    tokens[0] = np.r_[1., encode_pose(T_base_grasp, mean, std),
                       encode_pose(np.eye(4), mean, std), float(grasp)]
    mask[0] = True
    # Fixed anchor identity is stable even when either object is absent.
    for slot, target, type_id in [(1, 1, 3.), (2, 0, 4.)]:
        if object_valid[target]:
            pose = T_base_objects[target]
            tokens[slot] = np.r_[type_id, encode_pose(pose, mean, std),
                                encode_pose(np.linalg.inv(pose)@T_base_grasp, mean, std), -1.]
            mask[slot] = True
    if not np.isfinite(tokens).all():
        raise ValueError('Nonfinite ICT')
    return tokens, mask


def read_episode(path, pose_root):
    path = Path(path)
    pose_path = Path(pose_root)/path.stem/'poses.npz'
    receipt = json.loads(pose_path.with_name('receipt.json').read_text())
    if digest(pose_path) != receipt['sha256']:
        raise ValueError('6D pose checksum differs from receipt')
    with np.load(path, allow_pickle=False) as a:
        description = json.loads(str(a['metadata_json']))
        if not (description['target_version'] == 'skill_fix_robot_ours_targets_v1'
                and description['coordinate_frame'] == 'robot_base'
                and description['controlled_frame'] == 'URDF_flange'
                and description['current_state_causal'] is False
                and description['state_uses_future_frames'] is True
                and description['observation_timing'] == 'same_frame'):
            raise ValueError('Expected declared old ours FIX base-flange data')
        # Right RGB and depth are never returned to the policy. The existing
        # archive decompresses RGB as one member; select left before retaining.
        rgb = a['rgb'][:, 0].copy()
        data = {k: a[k].copy() for k in ('state_action10', 'target_action10', 'valid',
                'time_s', 'frame_index', 'T_base_marker', 'T_base_camera',
                'T_flange_grasp', 'camera_matrix', 'camera_image_timestamp_ns')}
    with np.load(pose_path, allow_pickle=False) as a:
        pose_metadata = json.loads(str(a['metadata_json']))
        if pose_metadata['future_frames_used'] or pose_metadata['hand_actions_used']:
            raise ValueError('Object conditions must be causal and independent of action labels')
        np.testing.assert_array_equal(a['frame_index'], data['frame_index'])
        np.testing.assert_array_equal(a['camera_image_timestamp_ns'], data['camera_image_timestamp_ns'][:, 0])
        T_marker_object, object_valid = a['T_marker_object'].copy(), a['object_valid2'].copy()
    n = len(data['valid'])
    if rgb.shape != (n, 180, 320, 3) or rgb.dtype != np.uint8:
        raise ValueError('Unexpected saved left RGB')
    if T_marker_object.shape != (n, 2, 4, 4) or object_valid.shape != (n, 2):
        raise ValueError('Full 6D object matrices are required')
    current_grasp = poses_from_actions(data['state_action10'])@data['T_flange_grasp']
    object_base = data['T_base_marker'][:, None]@T_marker_object
    for poses in [current_grasp[data['valid']], object_base[object_valid]]:
        rotation = poses[:, :3, :3]
        np.testing.assert_allclose(rotation.transpose(0, 2, 1)@rotation,
                                   np.broadcast_to(np.eye(3), rotation.shape), atol=1e-5, rtol=0)
        np.testing.assert_allclose(np.linalg.det(rotation), 1., atol=1e-5, rtol=0)
    if not np.isfinite(data['target_action10'][data['valid']]).all():
        raise ValueError('Nonfinite action supervision')
    return dict(name=path.stem, path=str(path.resolve()), rgb=rgb,
                current_grasp=current_grasp, object_base=object_base, object_valid=object_valid,
                source_metadata=description, object_metadata=pose_metadata,
                pose_sha256=receipt['sha256'], **data)


def train_statistics(episodes):
    # Deliberately excludes validation/test objects as well as hand labels.
    points = []
    for data in episodes:
        valid = data['valid']
        points += [data['current_grasp'][valid, :3, 3], data['target_action10'][valid, :3]]
        for target in range(2):
            keep = valid & data['object_valid'][:, target]
            points.append(data['object_base'][keep, target, :3, 3])
    points = np.concatenate(points)
    if not np.isfinite(points).all():
        raise ValueError('Nonfinite training statistics')
    return dict(pos_mean=points.mean(0).tolist(), pos_std=np.maximum(points.std(0), .01).tolist(),
                policy='train episodes only; gripper, future flange and visible object XYZ; std floor 1cm',
                episodes=[d['name'] for d in episodes])


class ICTDataset(Dataset):
    def __init__(self, episodes, config, stats):
        self.episodes, self.config, self.stats = episodes, config, stats
        self.pos_mean = np.asarray(stats['pos_mean'], np.float32)
        self.pos_std = np.asarray(stats['pos_std'], np.float32)
        self.samples, self.report = [], []
        self.icts, self.masks, self.anchor_uvs = [], [], []
        for index, data in enumerate(episodes):
            starts, segments = windows(data, config['horizon'], 1, config['max_delta_time_s'])
            self.samples.extend((index, frame) for frame in starts)
            self.report.append(dict(episode=data['name'], frames=len(data['valid']),
                                    valid_frames=int(data['valid'].sum()), windows=len(starts),
                                    object_valid_counts=data['object_valid'].sum(0).tolist(), segments=segments))
            n = len(data['valid'])
            tokens = np.zeros((n, config['max_ict'], 20), np.float32)
            masks = np.zeros((n, config['max_ict']), bool)
            anchor_uv = np.full((n, 2), np.nan, np.float32)
            w2c = np.linalg.inv(data['T_base_camera'][0])
            K = data['camera_matrix'][0]
            for f in np.flatnonzero(data['valid']):
                tokens[f], masks[f] = build_ict(data['current_grasp'][f], data['object_base'][f],
                    data['object_valid'][f], data['state_action10'][f, 9],
                    self.pos_mean, self.pos_std, config['max_ict'])
                if data['object_valid'][f, 1]:
                    camera_point = (w2c@data['object_base'][f, 1])[:3, 3]
                    pixel = K@camera_point
                    if pixel[2] > .05:
                        anchor_uv[f] = np.clip(pixel[:2]/pixel[2]/[320, 180], 0, 1)
            self.icts.append(tokens)
            self.masks.append(masks)
            self.anchor_uvs.append(anchor_uv)
        if not self.samples:
            raise ValueError('No valid full future chunks')

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        e, f = self.samples[index]
        data = self.episodes[e]
        future = f+np.arange(1, self.config['horizon']+1)
        action = data['target_action10'][future].copy()
        action[:, :3] = (action[:, :3]-self.pos_mean)/self.pos_std
        hold = data['state_action10'][f].copy()
        hold[:3] = (hold[:3]-self.pos_mean)/self.pos_std
        return dict(rgb=torch.from_numpy(data['rgb'][f].transpose(2, 0, 1).copy()),
                    x_ict=torch.from_numpy(self.icts[e][f]),
                    ict_mask=torch.from_numpy(self.masks[e][f]),
                    anchor_uv=torch.from_numpy(self.anchor_uvs[e][f]),
                    target=torch.from_numpy(action), hold=torch.from_numpy(hold),
                    sample_index=torch.tensor(index))


def load_datasets(old_root, pose_root, config, output=None):
    old_root, pose_root = Path(old_root), Path(pose_root)
    split_path = old_root/'fix_robot/split.json'
    split = json.loads(split_path.read_text())
    names = sum(split.values(), [])
    if len(names) != 50 or len(set(names)) != 50 or [len(split[k]) for k in ['train', 'validation', 'test']] != [48, 1, 1]:
        raise ValueError('Expected original 48/1/1 nonoverlapping episode split')
    paths = [old_root/'fix_robot/episodes'/(n+'.npz') for n in names]
    with ThreadPoolExecutor(max_workers=4) as pool:
        episodes = dict(zip(names, pool.map(lambda p: read_episode(p, pose_root), paths)))
    stats = train_statistics([episodes[n] for n in split['train']])
    datasets = {key: ICTDataset([episodes[n] for n in values], config, stats) for key, values in split.items()}
    report = {key: dict(episodes=len(ds.episodes), frames=sum(len(d['valid']) for d in ds.episodes),
                       windows=len(ds), segments=ds.report) for key, ds in datasets.items()}
    provenance = dict(old_dataset=str(old_root.resolve()), split_sha256=digest(split_path),
                      old_action_variant='ours, before new_skill_1118; labels and old RGB reused unchanged',
                      object_pose_root=str(pose_root.resolve()),
                      object_pose_sha256={n: episodes[n]['pose_sha256'] for n in names},
                      current_state_and_virtual_gripper_use_offline_future_fitting=True,
                      object_pose_conditions_causal=True,
                      image_input='FIX left RGB only; right RGB, depth and point-cloud branches absent')
    if output:
        output = Path(output)
        write_json(output/'split.json', split)
        write_json(output/'normalization.json', stats)
        write_json(output/'dataset.json', report)
        write_json(output/'provenance.json', provenance)
    return datasets, stats, report
