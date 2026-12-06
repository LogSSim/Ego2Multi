"""Independent geometry, supervision, pixels and archive checks before training."""
from __future__ import annotations

import json
from pathlib import Path
import sys
import time

import cv2
import numpy as np

from lemon_multiview_data import OUT, ROOT, HW, sha, episode_supervision, write_json
from stereo_rgbd_utils import stereo_depth_pair

sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(OUT / 'runtime_deps'))
from preprocess.EmbodimentCleanRGB import render_virtual_gripper


def validate(row, role, path, receipt, *, right_depth_stride=24):
    started = time.monotonic()
    assert sha(path) == receipt['prepared_npz_sha256']
    assert receipt['source_raw_sha256'] == row['sha256']
    with np.load(path, allow_pickle=False) as z:
        fields = ('rgb', 'raw_rgb', 'cleaned_rgb', 'depth', 'arm_removal_mask',
                  'protected_object_mask', 'state_action10', 'target_action10',
                  'camera_state9', 'frame_index', 'time_s', 'valid', 'T_marker_camera',
                  'head_image_timestamp_ns', 'fix_image_timestamp_ns', 'camera_image_timestamp_ns',
                  'camera_matrix', 'original_camera_matrix', 'stereo_baseline_m')
        arrays = {k: z[k].copy() for k in fields}
        meta = json.loads(str(z['metadata_json']))
        records = json.loads(str(z['source_records_json'])) if 'source_records_json' in z.files else None
    source = Path(row['raw_path'])
    native_available = source.is_file() and source.stat().st_size == row['bytes']
    if records is None:
        assert native_available
        import h5py
        with h5py.File(source, 'r') as store:
            records = [json.loads(v.decode() if isinstance(v, bytes) else v) for v in store['frames']]
    expected, expected_meta = episode_supervision(row, role, records)
    for key, value in expected.items():
        np.testing.assert_array_equal(arrays[key], value, err_msg=key)
    n = row['frames']
    assert arrays['rgb'].shape == arrays['raw_rgb'].shape == arrays['cleaned_rgb'].shape == (n, 2, *HW, 3)
    assert arrays['rgb'].dtype == arrays['raw_rgb'].dtype == arrays['cleaned_rgb'].dtype == np.uint8
    assert arrays['depth'].shape == (n, 2, *HW) and arrays['depth'].dtype == np.float32
    assert arrays['camera_state9'].shape == (n, 18)
    z = arrays['depth']
    assert np.isfinite(z).all() and ((z == 0) | ((z > .05) & (z < 5.))).all()
    mask = arrays['arm_removal_mask'] > 0
    protected = arrays['protected_object_mask'] > 0
    assert (z[mask] == 0).all()
    np.testing.assert_array_equal(arrays['cleaned_rgb'][~mask], arrays['raw_rgb'][~mask])
    np.testing.assert_array_equal(arrays['cleaned_rgb'][protected], arrays['raw_rgb'][protected])
    camera = row['cameras'][role]
    np.testing.assert_array_equal(arrays['original_camera_matrix'],
                                  np.asarray([camera[e]['K'] for e in ('left', 'right')]))
    assert float(arrays['stereo_baseline_m']) == camera['stereo_baseline_m']
    for index in range(n):
        for eye in range(2):
            state = expected['state_action10'][index].copy()
            if not expected['valid'][index]:
                state[:] = np.nan
            rendered, _ = render_virtual_gripper(arrays['cleaned_rgb'][index, eye], state,
                                                  arrays['camera_matrix'][eye],
                                                  expected['T_marker_camera'][index, eye], np.eye(4))
            np.testing.assert_array_equal(arrays['rgb'][index, eye], rendered)
    native_rgb_frames = 0
    native_right_depth_frames = 0
    if native_available:
        import h5py
        selected_depth = set(range(0, n, right_depth_stride)) | {n - 1}
        with h5py.File(source, 'r') as store:
            for index in range(n):
                for eye, eye_name in enumerate(('left', 'right')):
                    raw = store['data'][role + '_' + eye_name + '_rgb'][index]
                    scaled = cv2.resize(raw, (HW[1], HW[0]), interpolation=cv2.INTER_AREA)
                    np.testing.assert_array_equal(arrays['raw_rgb'][index, eye], scaled)
                native_rgb_frames += 1
                original_z = store['data'][role + '_depth_m'][index]
                left = cv2.resize(original_z, (HW[1], HW[0]), interpolation=cv2.INTER_NEAREST)
                left = np.where(np.isfinite(left) & (left > .05) & (left < 5.), left, np.float32(0.)).astype(np.float32)
                left[mask[index, 0]] = 0.
                np.testing.assert_array_equal(arrays['depth'][index, 0], left)
                if index in selected_depth:
                    _, right = stereo_depth_pair(original_z, *arrays['original_camera_matrix'],
                                                  float(arrays['stereo_baseline_m']), output_hw=HW)
                    right[mask[index, 1]] = 0.
                    np.testing.assert_array_equal(arrays['depth'][index, 1], right)
                    native_right_depth_frames += 1
    assert meta['visual_preprocessing_id'] == 'humanego_lama_virtual_gripper_v1'
    result = dict(status='passed', episode=row['episode'], role=role, frames=n,
                  prepared_npz_sha256=receipt['prepared_npz_sha256'],
                  source_raw_sha256=row['sha256'], training_eligible=row['training_eligible'],
                  original_supervision_exact=True, per_camera_transform_exact=True,
                  all_frame_virtual_gripper_exact=True, all_frame_unmasked_and_protected_pixels_exact=True,
                  native_rgb_stereo_frames_checked=native_rgb_frames,
                  native_left_depth_frames_checked=native_rgb_frames,
                  native_right_depth_frames_checked=native_right_depth_frames,
                  native_checks_unavailable_reason=None if native_available else 'Remote raw retained in place; source hashes/readback validated by producer',
                  elapsed_s=time.monotonic()-started)
    return result


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--episode', required=True)
    parser.add_argument('--role', required=True, choices=('head', 'fix'))
    args = parser.parse_args()
    row = next(r for r in json.loads((OUT/'intake/sources.json').read_text())['episodes'] if r['episode'] == args.episode)
    receipt = json.loads((OUT/'data'/args.role/'diagnostics'/(args.episode+'.json')).read_text())
    result = validate(row, args.role, OUT/'data'/args.role/'episodes'/(args.episode+'.npz'), receipt)
    write_json(OUT/'validation'/args.role/(args.episode+'.json'), result)
    print(json.dumps(result))
