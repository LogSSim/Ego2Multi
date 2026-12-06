#!/usr/bin/env python3
"""Persistent GPU workers for head/fix stereo with CPU-prefetched RGB and depth."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import fcntl
import json
import os
from pathlib import Path
import sys
import time
import traceback

import cv2
import numpy as np

from lemon_multiview_data import (ROOT, OUT, PRIOR, HW, sha, write_json,
                                  episode_supervision, save_archive, contact_sheet)
from stereo_rgbd_utils import stereo_depth_pair

sys.path.insert(0, str(OUT / 'runtime_deps'))
sys.path.insert(0, str(ROOT))


def now():
    return datetime.now(timezone.utc).isoformat()


def fatal_cuda_error(error):
    text = str(error).lower()
    return any(message in text for message in (
        'illegal memory access', 'device-side assert', 'cuda failure 700',
        'context is destroyed', 'unspecified launch failure', 'cudnn_status_internal_error'))


def verify_source_digest(path, expected):
    # Keep the pinned digest strict, while tolerating a transient bad hash
    # computation on the producer only after two complete matching rereads.
    for _ in range(3):
        if [sha(path), sha(path)] == [expected, expected]:
            return
    raise ValueError('Source HDF5 cannot reproduce the pinned hash on consecutive reads')


def process_episode(row, role, engine, worker_id, *, smoke_frames=0):
    import h5py

    name = row['episode']
    prefix = OUT / 'smoke' if smoke_frames else OUT
    target = prefix / 'data' / role / 'episodes' / (name + '.npz')
    receipt_path = prefix / 'data' / role / 'diagnostics' / (name + '.json')
    source = Path(row['raw_path'])
    verified = json.loads((OUT / 'intake/verified_sources' / (name + '.json')).read_text())
    assert verified['status'] == 'verified' and verified['sha256'] == row['sha256']
    expected_stamp = (row['bytes'], verified['mtime_ns'])
    assert (source.stat().st_size, source.stat().st_mtime_ns) == expected_stamp
    status_path = OUT / 'workers' / (f'worker{worker_id}.json')
    started = time.monotonic()
    with h5py.File(source, 'r') as store:
        metadata = json.loads(store.attrs['metadata_json'])
        records = [json.loads(v.decode() if isinstance(v, bytes) else v) for v in store['frames']]
        assert metadata['status'] == 'completed' and metadata.get('error') is None
        assert len(records) == row['frames'] == int(store.attrs['committed_frames'])
        assert metadata['cameras'] == row['cameras']
        data, description = episode_supervision(row, role, records)
        n = min(smoke_frames, row['frames']) if smoke_frames else row['frames']
        if n != row['frames']:
            data = {k: v[:n].copy() for k, v in data.items()}
        arrays = dict(data)
        for key in ('raw_rgb', 'cleaned_rgb', 'rgb'):
            arrays[key] = np.empty((n, 2, *HW, 3), np.uint8)
        arrays['depth'] = np.empty((n, 2, *HW), np.float32)
        arrays['arm_removal_mask'] = np.empty((n, 2, *HW), np.uint8)
        arrays['protected_object_mask'] = np.empty((n, 2, *HW), np.uint8)
        camera = row['cameras'][role]
        native_k = [np.asarray(camera[eye]['K'], np.float64) for eye in ('left', 'right')]
        small_k = np.stack([np.diag([HW[1]/1280., HW[0]/720., 1.]) @ k for k in native_k])
        arrays['camera_matrix'] = small_k
        arrays['original_camera_matrix'] = np.stack(native_k)
        arrays['stereo_baseline_m'] = np.asarray(camera['stereo_baseline_m'], np.float64)
        diagnostics = []

        def fetch(index):
            rgb = []
            for eye in ('left', 'right'):
                value = store['data'][role + '_' + eye + '_rgb'][index]
                assert value.dtype == np.uint8 and value.shape == (720, 1280, 3)
                if os.environ.get('LEMON_VERIFY_SOURCE_ARRAYS') == '1':
                    assert value.tobytes() == store['data'][role + '_' + eye + '_rgb'][index].tobytes()
                rgb.append(cv2.resize(value, (HW[1], HW[0]), interpolation=cv2.INTER_AREA))
            native_z = store['data'][role + '_depth_m'][index]
            assert native_z.dtype == np.float32 and native_z.shape == (720, 1280)
            if os.environ.get('LEMON_VERIFY_SOURCE_ARRAYS') == '1':
                assert native_z.tobytes() == store['data'][role + '_depth_m'][index].tobytes()
            depth = stereo_depth_pair(native_z, *native_k, camera['stereo_baseline_m'], output_hw=HW)
            return rgb, depth

        # Keep one native-resolution depth projection ahead of GPU segmentation.
        with ThreadPoolExecutor(max_workers=1) as prefetch:
            future = prefetch.submit(fetch, 0)
            for index in range(n):
                rgb, depth = future.result()
                if index + 1 < n:
                    future = prefetch.submit(fetch, index + 1)
                frame_diag = []
                for eye in range(2):
                    state = data['state_action10'][index].copy()
                    if not data['valid'][index]:
                        state[:] = np.nan
                    result = engine.process(rgb[eye], state, small_k[eye],
                                            data['T_marker_camera'][index, eye], np.eye(4), domain='human')
                    assert result['diagnostics']['outside_mask_unchanged']
                    assert result['diagnostics']['protected_object_pixels_unchanged']
                    mask = np.asarray(result['mask']) > 0
                    z = depth[eye].copy()
                    z[mask] = 0.
                    assert np.isfinite(z).all() and ((z == 0) | ((z > .05) & (z < 5.))).all()
                    arrays['raw_rgb'][index, eye] = rgb[eye]
                    arrays['cleaned_rgb'][index, eye] = result['cleaned_rgb']
                    arrays['rgb'][index, eye] = result['rendered_rgb']
                    arrays['depth'][index, eye] = z
                    arrays['arm_removal_mask'][index, eye] = mask.astype(np.uint8)
                    arrays['protected_object_mask'][index, eye] = (result['protected_object_mask'] > 0).astype(np.uint8)
                    diag = dict(result['diagnostics'], depth_valid_fraction=float((z > 0).mean()))
                    frame_diag.append(diag)
                diagnostics.append(frame_diag)
                if index % 10 == 0 or index + 1 == n:
                    progress = dict(status='processing', worker=worker_id, pid=os.getpid(), episode=name,
                                    role=role, frames=index + 1, total_frames=n,
                                    elapsed_s=time.monotonic()-started, updated_utc=now())
                    write_json(status_path, progress)
                    print(json.dumps(progress), flush=True)
        description.update(visual_preprocessing_contract=engine.runtime_contract(),
                           visual_preprocessing_id=engine.runtime_contract()['id'],
                           episode=name, camera_role=role, source_raw_path=str(source),
                           source_raw_sha256=row['sha256'], source_frame_count=row['frames'],
                           frames_processed=n, source_native_rgb_resized_with='OpenCV INTER_AREA',
                           source_depth_left_is_measured=True, right_depth_is_derived=True,
                           pixel_preservation_checked_all_frames=True, smoke_only=bool(smoke_frames))
        arrays['metadata_json'] = np.asarray(json.dumps(description, ensure_ascii=False, allow_nan=False))
        arrays['source_records_json'] = np.asarray(json.dumps(records[:n], ensure_ascii=False))
    assert (source.stat().st_size, source.stat().st_mtime_ns) == expected_stamp
    if os.environ.get('LEMON_VERIFY_SOURCE_ARRAYS') == '1':
        verify_source_digest(source, row['sha256'])
    output_hash = save_archive(target, arrays)
    contact_sheet(arrays, prefix / 'preview' / role / (name + '.jpg'))
    if row['training_eligible'] and not smoke_frames:
        training_path = OUT / 'train' / role / 'episodes' / target.name
        training_path.parent.mkdir(parents=True, exist_ok=True)
        if training_path.exists():
            assert sha(training_path) == output_hash
        else:
            os.link(target, training_path)
    receipt = dict(status='passed', episode=name, role=role, frames=n,
                   valid_frames=int(arrays['valid'].sum()), training_eligible=bool(row['training_eligible']),
                   source_version_status=row.get('source_version_status', 'matches_trusted_intake'),
                   prepared_path=str(target), prepared_npz_sha256=output_hash,
                   source_raw_sha256=row['sha256'], source_prior_prepared_npz_sha256=description['source_prior_prepared_npz_sha256'],
                   camera_names=description['camera_names'], rgb_shape=list(arrays['rgb'].shape),
                   depth_shape=list(arrays['depth'].shape), camera_state_shape=list(arrays['camera_state9'].shape),
                   measured_left_depth=True, right_depth_is_derived=True,
                   same_frame_state_and_target_reused_unchanged=bool(row['training_eligible']),
                   depth_mask_matches_rgb=True, all_pixels_outside_mask_unchanged=True,
                   head_fix_timestamp_skew_ms_max=description['head_fix_timestamp_skew_ms_max'],
                   elapsed_s=time.monotonic()-started, completed_utc=now(), frame_diagnostics=diagnostics,
                   code_sha256={str(p): sha(p) for p in [Path(__file__), ROOT/'scripts/lemon_multiview_data.py',
                       ROOT/'scripts/stereo_rgbd_utils.py', ROOT/'preprocess/EmbodimentCleanRGB.py']})
    write_json(receipt_path, receipt)
    return {k: v for k, v in receipt.items() if k != 'frame_diagnostics'}


def choose_task(episode=None, host='local'):
    rows = json.loads((OUT / 'intake/sources.json').read_text())['episodes']
    rows.sort(key=lambda r: (not r['training_eligible'], r['frames']))
    pending = 0
    failed = 0
    for row in rows:
        if row.get('processing_host', 'local') != host:
            continue
        if episode and row['episode'] != episode:
            continue
        for role in ('head', 'fix'):
            name = row['episode']
            diagnostic = OUT / 'data' / role / 'diagnostics' / (name + '.json')
            if diagnostic.is_file():
                continue
            failure = OUT / 'failures' / (role + '_' + name + '.json')
            if failure.is_file():
                failed += 1
                continue
            pending += 1
            if not (OUT / 'intake/verified_sources' / (name + '.json')).is_file():
                continue
            lock = OUT / 'locks' / (role + '_' + name + '.lock')
            lock.parent.mkdir(parents=True, exist_ok=True)
            handle = lock.open('a')
            try:
                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                handle.close()
                continue
            if diagnostic.exists():
                handle.close()
                continue
            return row, role, handle, pending, failed
    return None, None, None, pending, failed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--worker-id', type=int, default=0)
    parser.add_argument('--episode')
    parser.add_argument('--camera-role', choices=('head', 'fix'), default='head')
    parser.add_argument('--smoke-frames', type=int, default=0)
    parser.add_argument('--host', choices=('local', 'remote'), default='local')
    args = parser.parse_args()
    cv2.setNumThreads(1)
    sys.path.insert(0, str(ROOT / 'preours'))
    from post_process import prepare_cuda_runtime
    prepare_cuda_runtime()
    from preprocess.EmbodimentCleanRGB import CleanImageEngine
    engine = CleanImageEngine.from_default(device='cuda:0', threads=2)
    write_json(OUT / 'runtime' / f'worker{args.worker_id}_visual_contract.json', engine.runtime_contract())
    if args.smoke_frames:
        rows = json.loads((OUT / 'intake/sources.json').read_text())['episodes']
        row = next(r for r in rows if r['episode'] == args.episode)
        print(json.dumps(process_episode(row, args.camera_role, engine, args.worker_id,
                                         smoke_frames=args.smoke_frames)), flush=True)
        return
    while True:
        row, role, handle, pending, failed = choose_task(args.episode, args.host)
        if row is None:
            if not pending:
                write_json(OUT/'workers'/f'worker{args.worker_id}.json',
                           dict(status='complete' if not failed else 'partial', pid=os.getpid(), updated_utc=now()))
                return
            write_json(OUT/'workers'/f'worker{args.worker_id}.json',
                       dict(status='waiting_for_verified_source_or_other_worker', pid=os.getpid(), updated_utc=now()))
            time.sleep(3)
            continue
        try:
            result = process_episode(row, role, engine, args.worker_id)
            print(json.dumps(result), flush=True)
        except Exception as error:
            traceback.print_exc()
            needs_restart = fatal_cuda_error(error)
            write_json(OUT/'failures'/(role+'_'+row['episode']+'.json'),
                       dict(status='failed', episode=row['episode'], role=role,
                            error=repr(error), traceback=traceback.format_exc(), updated_utc=now(),
                            requires_fresh_cuda_context=needs_restart))
            if needs_restart:
                # CUDA failure 700 poisons this entire process. A fresh
                # supervisor launch must handle the remaining episodes.
                raise SystemExit(2) from error
        finally:
            handle.close()


if __name__ == '__main__':
    main()
