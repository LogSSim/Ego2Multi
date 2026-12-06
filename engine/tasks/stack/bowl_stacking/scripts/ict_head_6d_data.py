"""Head-left RGB / marker grasp ICT, reusing paired FIX object SE(3)."""
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path

import numpy as np

from ict_6d_data import ICTDataset, build_ict, encode_pose, poses_from_actions
from prepare_ict_object_6d import digest, write_json
from train_our_data_act import windows


def read_head_episode(path, pose_root, fix_episode_root):
    path = Path(path)
    with np.load(path, allow_pickle=False) as a:
        metadata = json.loads(str(a['metadata_json']))
        if not (metadata['target_version'] == 'skill_marker_ours_targets_v1'
                and metadata['coordinate_frame'] == 'desk_marker'
                and metadata['controlled_frame'] == 'grasp_center_not_flange'
                and metadata['state_uses_future_frames'] is True):
            raise ValueError('Expected existing head-marker ours demonstration')
        data = {k:a[k].copy() for k in ['state_action10', 'target_action10', 'valid', 'frame_index',
                                       'time_s', 'T_marker_camera', 'camera_matrix', 'camera_image_timestamp_ns']}
        data['rgb'] = a['rgb'][:, 0].copy()
    pose_path = Path(pose_root)/path.stem/'poses.npz'
    receipt = json.loads(pose_path.with_name('receipt.json').read_text())
    if digest(pose_path) != receipt['sha256']:
        raise ValueError('Object SE3 digest differs from receipt')
    with np.load(Path(fix_episode_root)/path.name, allow_pickle=False) as a:
        fixed_index, fixed_timestamps = a['frame_index'], a['camera_image_timestamp_ns'][:, 0]
    with np.load(pose_path, allow_pickle=False) as a:
        description = json.loads(str(a['metadata_json']))
        if description['future_frames_used'] or description['hand_actions_used']:
            raise ValueError('Object poses must be independent of future actions')
        np.testing.assert_array_equal(a['frame_index'], data['frame_index'])
        np.testing.assert_array_equal(a['frame_index'], fixed_index)
        np.testing.assert_array_equal(a['camera_image_timestamp_ns'], fixed_timestamps)
        object_poses, object_valid = a['T_marker_object'].copy(), a['object_valid2'].copy()
    skew_ms = (data['camera_image_timestamp_ns'][:, 0]-fixed_timestamps)*1e-6
    # Preserve the original paired observations without trajectory retiming.
    # Large exposure skew masks only the externally observed object conditions.
    object_valid &= (np.abs(skew_ms) <= 100.)[:, None]
    current = poses_from_actions(data['state_action10'])
    camera = data['T_marker_camera'][:, 0]
    valid = data['valid']
    if not np.isfinite(current[valid]).all() or not np.isfinite(camera[valid]).all():
        raise ValueError('Missing current grasp/camera geometry in valid head data')
    for T in [current[valid], camera[valid], object_poses[object_valid]]:
        R = T[:, :3, :3]
        np.testing.assert_allclose(R.transpose(0, 2, 1)@R, np.broadcast_to(np.eye(3), R.shape), atol=1e-5)
        np.testing.assert_allclose(np.linalg.det(R), 1., atol=1e-5)
    return dict(name=path.stem, current_grasp=current, camera_marker=camera,
                object_marker=object_poses, object_valid=object_valid, pose_sha256=receipt['sha256'],
                paired_exposure_skew_ms=skew_ms, source_metadata=metadata, **data)


def statistics(episodes):
    points = []
    for data in episodes:
        valid = data['valid']
        points += [data['current_grasp'][valid, :3, 3], data['target_action10'][valid, :3],
                   data['camera_marker'][valid, :3, 3]]
        for target in range(2):
            keep = valid & data['object_valid'][:, target]
            points.append(data['object_marker'][keep, target, :3, 3])
    points = np.concatenate(points)
    return dict(pos_mean=points.mean(0).tolist(), pos_std=np.maximum(points.std(0), .01).tolist(),
                episodes=[d['name'] for d in episodes],
                policy='training episodes only; marker gripper, camera, objects; std floor 1cm')


def build_head_ict(grasp, camera, objects, valid, grip, mean, std):
    tokens, mask = build_ict(grasp, objects, valid, grip, mean, std)
    tokens[3] = np.r_[5., encode_pose(camera, mean, std),
                      encode_pose(np.linalg.inv(camera)@grasp, mean, std), 1.]
    mask[3] = True
    return tokens, mask


class HeadICTDataset(ICTDataset):
    def __init__(self, episodes, config, stats):
        self.episodes, self.config, self.stats = episodes, config, stats
        self.pos_mean, self.pos_std = np.asarray(stats['pos_mean'], np.float32), np.asarray(stats['pos_std'], np.float32)
        self.samples, self.report = [], []
        self.icts, self.masks, self.anchor_uvs = [], [], []
        for index, data in enumerate(episodes):
            starts, segments = windows(data, config['horizon'], 1, config['max_delta_time_s'])
            self.samples.extend((index, frame) for frame in starts)
            self.report.append(dict(episode=data['name'], frames=len(data['valid']), valid_frames=int(data['valid'].sum()),
                windows=len(starts), segments=segments, object_valid_counts=data['object_valid'].sum(0).tolist(),
                max_abs_paired_exposure_skew_ms=float(np.abs(data['paired_exposure_skew_ms']).max())))
            n = len(data['valid'])
            tokens, masks = np.zeros((n, 8, 20), np.float32), np.zeros((n, 8), bool)
            uv = np.full((n, 2), np.nan, np.float32)
            for f in np.flatnonzero(data['valid']):
                tokens[f], masks[f] = build_head_ict(data['current_grasp'][f], data['camera_marker'][f],
                    data['object_marker'][f], data['object_valid'][f], data['state_action10'][f, 9], self.pos_mean, self.pos_std)
                if data['object_valid'][f, 1]:
                    ring_camera = (np.linalg.inv(data['camera_marker'][f])@data['object_marker'][f, 1])[:3, 3]
                    pixel = data['camera_matrix'][0]@ring_camera
                    if pixel[2] > .05:
                        candidate = pixel[:2]/pixel[2]/[320, 180]
                        if ((candidate >= 0) & (candidate <= 1)).all():
                            uv[f] = candidate
            self.icts.append(tokens); self.masks.append(masks); self.anchor_uvs.append(uv)
        if not self.samples:
            raise ValueError('No complete head action chunks')


def load_datasets(old_root, pose_root, config, output=None):
    old_root, pose_root = Path(old_root), Path(pose_root)
    split_path = old_root/'head_marker/split.json'
    split = json.loads(split_path.read_text())
    other_split = json.loads((old_root/'fix_robot/split.json').read_text())
    if split != other_split or [len(split[k])for k in ['train', 'validation', 'test']] != [48, 1, 1]:
        raise ValueError('Head and FIX must share the original 48/1/1 episode split')
    names = sum(split.values(), [])
    if len(set(names)) != 50:
        raise ValueError('Overlapping episode split')
    with ThreadPoolExecutor(max_workers=4) as pool:
        loaded = list(pool.map(lambda name:read_head_episode(old_root/'head_marker/episodes'/(name+'.npz'),
                                                              pose_root, old_root/'fix_robot/episodes'), names))
    episodes = dict(zip(names, loaded))
    stats = statistics([episodes[n]for n in split['train']])
    datasets = {key:HeadICTDataset([episodes[n]for n in values], config, stats)for key, values in split.items()}
    report = {k:dict(episodes=len(ds.episodes), frames=sum(len(d['valid'])for d in ds.episodes),
                     windows=len(ds), segments=ds.report)for k,ds in datasets.items()}
    provenance = dict(old_action_source=str((old_root/'head_marker/episodes').resolve()),
        old_action_variant='older ours; no new_skill_1118 reprocessing', image_input='head left RGB only',
        object_pose_root=str(pose_root.resolve()), object_pose_source='paired FIX RGB-D, transformed into the shared desk marker frame',
        object_pose_sha256={n:episodes[n]['pose_sha256']for n in names},
        pairing='original paired capture indices; not hardware exposure synchronization; no temporal resampling',
        max_abs_paired_exposure_skew_ms=max(float(np.abs(d['paired_exposure_skew_ms']).max())for d in loaded),
        current_state_and_gripper_rendering_uses_offline_future_fitting=True,
        camera_marker_relation_in_input=True, split_sha256=digest(split_path))
    if output:
        for name,value in [('split.json',split),('normalization.json',stats),('dataset.json',report),('provenance.json',provenance)]:
            write_json(Path(output)/name,value)
    return datasets,stats,report
