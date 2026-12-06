"""Read-only marker supervision and rectified stereo geometry for the new views."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import zipfile

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'our_data/1111_lemon_stereo'
PRIOR = ROOT / 'our_data/1110_lemon_combined/act_rgbd_close090'
VERSION = 'lemon_close090_marker'
HW = (180, 320)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 << 20), b''):
            h.update(block)
    return h.hexdigest()


def write_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.partial')
    temporary.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
    temporary.replace(path)


def load_npz(path):
    with np.load(path, allow_pickle=False) as archive:
        return {k: archive[k].copy() for k in archive.files}


def invert_poses(matrix):
    matrix = np.asarray(matrix, np.float64)
    inverse = np.broadcast_to(np.eye(4), matrix.shape).copy()
    inverse[..., :3, :3] = matrix[..., :3, :3].swapaxes(-1, -2)
    inverse[..., :3, 3] = -np.einsum('...ij,...j->...i', inverse[..., :3, :3], matrix[..., :3, 3])
    return inverse


def camera_poses(left_camera_marker, baseline):
    """T_marker_right = T_marker_left @ T_left_right, right centre at +baseline X."""
    if not np.isfinite(baseline) or baseline <= 0:
        raise ValueError('Need a calibrated positive rectified stereo baseline')
    left = invert_poses(left_camera_marker)
    left_right = np.eye(4)
    left_right[0, 3] = baseline
    right = left @ left_right
    transforms = np.stack((left, right), axis=1)
    encoding = np.concatenate((transforms[..., :3, 3],
                               transforms[..., :3, :2].reshape(len(left), 2, 6)), axis=-1)
    valid = np.isfinite(left_camera_marker).all((1, 2))
    np.testing.assert_allclose((left @ left_camera_marker)[valid],
                              np.broadcast_to(np.eye(4), (int(valid.sum()), 4, 4)), atol=1e-8, rtol=0)
    return transforms, encoding.reshape(len(left), 18).astype(np.float32)


def episode_supervision(row, role, records):
    """Reuse immutable 0.90 labels; never recompute a hand trajectory from a new view."""
    n = row['frames']
    frames = np.asarray([v['index'] for v in records], np.int64)
    head_ts = np.asarray([v['head']['image_timestamp_ns'] for v in records], np.int64)
    fix_ts = np.asarray([v['fix']['image_timestamp_ns'] for v in records], np.int64)
    old = PRIOR / 'episodes' / (row['episode'] + '.npz')
    geometry_path = Path(row['geometry_path'])
    label_hash = None
    if row['training_eligible']:
        thin = OUT / 'supervision' / (row['episode'] + '.npz')
        if thin.exists():
            ledger = json.loads((OUT / 'supervision/manifest.json').read_text())[row['episode']]
            assert sha(thin) == ledger['sha256']
            label_hash = ledger['original_prepared_npz_sha256']
            old = thin
        else:
            receipt = json.loads((PRIOR / 'diagnostics' / (row['episode'] + '.json')).read_text())
            label_hash = sha(old)
            assert label_hash == receipt['prepared_npz_sha256']
        with np.load(old, allow_pickle=False) as archive:
            fields = ('state_action10', 'target_action10', 'frame_index', 'time_s', 'valid',
                      'head_image_timestamp_ns')
            data = {k: archive[k].copy() for k in fields}
            meta = json.loads(str(archive['metadata_json']))
        assert meta['close_threshold'] == .90 and meta['controlled_frame'] == 'grasp_center_not_flange'
        assert meta['source_capture_sha256'] == row['sha256']
        np.testing.assert_array_equal(data['frame_index'], frames)
        np.testing.assert_array_equal(data['head_image_timestamp_ns'], head_ts)
        assert sha(geometry_path) == meta['source_geometry_sha256']
    else:
        data = dict(state_action10=np.full((n, 10), np.nan, np.float32),
                    target_action10=np.full((n, 10), np.nan, np.float32),
                    frame_index=frames, time_s=(head_ts - head_ts[0]).astype(np.float64) / 1e9,
                    valid=np.zeros(n, bool), head_image_timestamp_ns=head_ts)
        meta = dict(target_version=VERSION, close_threshold=.90, reopen_threshold=1.,
                    coordinate_frame='desk_marker', controlled_frame='grasp_center_not_flange',
                    current_state_causal=False, state_uses_future_frames=True,
                    offline_observation_reason='Visual-only excluded episode; marker supervision is not approved for training.',
                    observation_timing='same_frame', source_capture_sha256=row['sha256'])
    if geometry_path.is_file() and not row.get('source_version_status', '').startswith('changed'):
        geometry = load_npz(geometry_path)
        np.testing.assert_array_equal(geometry['frame_index'], frames)
        np.testing.assert_array_equal(geometry['head_image_timestamp_ns'], head_ts)
        np.testing.assert_array_equal(geometry['fix_image_timestamp_ns'], fix_ts)
        left_camera_marker = np.asarray(geometry['T_' + role + '_marker'], np.float64)
        if left_camera_marker.shape == (4, 4):
            left_camera_marker = np.broadcast_to(left_camera_marker, (n, 4, 4)).copy()
        assert left_camera_marker.shape == (n, 4, 4)
        np.testing.assert_allclose(geometry['K_' + role], row['cameras'][role]['left']['K'], atol=1e-9, rtol=0)
    else:
        left_camera_marker = np.full((n, 4, 4), np.nan)
    poses, encoding = camera_poses(left_camera_marker, row['cameras'][role]['stereo_baseline_m'])
    data['camera_state9'] = encoding
    data['T_marker_camera'] = poses
    data['fix_image_timestamp_ns'] = fix_ts
    data['camera_image_timestamp_ns'] = np.repeat((head_ts if role == 'head' else fix_ts)[:, None], 2, axis=1)
    data['valid'] &= np.isfinite(encoding).all(1)
    # Preserve the recorder's pairings, while making excessive cross-camera skew invalid.
    delta = np.abs(fix_ts.astype(np.float64) - head_ts.astype(np.float64)) / 1e9
    data['valid'] &= delta <= .10
    meta.update(camera_names=[role + '_left', role + '_right'],
                camera_state_definition='Per camera T_marker_camera XYZ + interleaved R[:,:2]; left then right',
                camera_pose_equation='T_marker_left=inverse(T_left_marker); T_marker_right=T_marker_left @ T_left_right',
                fixed_camera_pose='robust constant stereo marker fit within this recording' if role == 'fix' else None,
                source_prior_prepared_npz_sha256=label_hash,
                source_version_status=row.get('source_version_status', 'matches_trusted_intake'),
                training_eligible=bool(row['training_eligible']),
                head_fix_timestamp_skew_ms_max=float(delta.max() * 1000),
                visual_input='Previous fixed-camera CleanImageEngine at 180x320; same-frame raw marker grasp virtual gripper',
                renderer_pose_equation='T_camera_grasp=inverse(T_marker_camera) @ T_marker_grasp_current; identity virtual grasp-to-gripper transform',
                renderer_uses_future_target=False,
                renderer_identity_transform_is_virtual_gripper_definition_not_robot_tool_calibration=True,
                depth_input='left measured optical Z; right derived by native calibrated stereo z-buffer; no completed depth',
                native_rgb_resolution=[720, 1280], image_size=list(HW),
                depth_arm_mask_matches_rgb=True)
    return data, meta


def save_archive(path, arrays):
    """Standard NPZ, low compression level, then full byte and CRC verification."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix('.partial.npz')
    compression = zipfile.ZIP_STORED if os.environ.get('LEMON_NPZ_STORED') == '1' else zipfile.ZIP_DEFLATED
    with zipfile.ZipFile(temporary, 'w', compression=compression, compresslevel=1,
                         allowZip64=True) as archive:
        for key, value in arrays.items():
            value = np.asanyarray(value)
            assert not value.dtype.hasobject
            with archive.open(key + '.npy', 'w', force_zip64=True) as stream:
                np.lib.format.write_array(stream, value, allow_pickle=False)
    with np.load(temporary, allow_pickle=False) as restored:
        assert set(restored.files) == set(arrays)
        for key, expected in arrays.items():
            actual = restored[key]
            assert actual.shape == expected.shape and actual.dtype == expected.dtype, key
            assert actual.tobytes() == expected.tobytes(), key
    with zipfile.ZipFile(temporary) as archive:
        assert archive.testzip() is None
    for _ in range(3):
        digest = sha(temporary)
        if sha(temporary) == digest:
            break
    else:
        raise ValueError('Prepared archive digest is unstable across consecutive reads')
    temporary.replace(path)
    return digest


def contact_sheet(arrays, path):
    n = len(arrays['frame_index'])
    picks = sorted({0, n // 3, 2 * n // 3, n - 1})
    lines = []
    for index in picks:
        panels = []
        for eye in range(2):
            for key, title in [('raw_rgb', 'RAW'), ('rgb', 'CLEAN + GRIPPER')]:
                panel = cv2.cvtColor(arrays[key][index, eye], cv2.COLOR_RGB2BGR)
                banner = np.zeros((22, panel.shape[1], 3), np.uint8)
                cv2.putText(banner, f'{title} {"L" if eye == 0 else "R"} / {index}', (5, 15),
                            cv2.FONT_HERSHEY_SIMPLEX, .42, (240, 240, 240), 1, cv2.LINE_AA)
                panels.append(np.vstack((banner, panel)))
        lines.append(np.hstack(panels))
    path.parent.mkdir(parents=True, exist_ok=True)
    assert cv2.imwrite(str(path), np.vstack(lines), [cv2.IMWRITE_JPEG_QUALITY, 92])
