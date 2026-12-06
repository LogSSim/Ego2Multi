#!/usr/bin/env python3
"""Independently verify the read-only V6 anomaly visualization artifacts."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def rotation_steps(rotation: np.ndarray) -> np.ndarray:
    out = np.zeros(len(rotation))
    relative = np.einsum('nji,njk->nik', rotation[:-1], rotation[1:])
    out[1:] = np.rad2deg(np.arccos(np.clip((np.trace(relative, axis1=1, axis2=2)-1)/2, -1, 1)))
    return out


def probe_video(item: tuple[Path, int, float, str]) -> dict:
    path, frames, fps, ffprobe = item
    result = subprocess.run([
        ffprobe, '-v', 'error', '-threads', '1', '-select_streams', 'v:0',
        '-count_frames', '-show_entries',
        'stream=codec_name,width,height,nb_read_frames,nb_frames,r_frame_rate,avg_frame_rate,duration',
        '-of', 'json', str(path),
    ], text=True, capture_output=True, check=True)
    assert not result.stderr.strip(), f'{path.name}: decode errors {result.stderr}'
    streams = json.loads(result.stdout)['streams']
    assert len(streams) == 1, f'{path.name}: expected one video stream'
    s = streams[0]
    actual = int(s['nb_read_frames'])
    assert actual == frames, f'{path.name}: decoded {actual}, expected {frames}'
    rate = s['avg_frame_rate']
    a, b = rate.split('/')
    assert abs(float(a)/float(b)-fps) < 1e-8, f'{path.name}: rate {rate}'
    assert int(s['width']) == 1600 and int(s['height']) == 1620, f'{path.name}: dimensions {s}'
    return {'path': str(path), 'expected_frames': frames, 'decoded_frames': actual,
            'full_decode_count_passed': True, **s}


def verify(manifest_path: Path, ffprobe: str) -> dict:
    out = manifest_path.parent
    m = json.loads(manifest_path.read_text())
    selection_path = out/'selection_audit.json'
    a = json.loads(selection_path.read_text())
    assert a['episode_count'] == 7 and a['case_count'] == 9 and a['fallback_frame_count'] == 32
    assert len(m['episodes']) == 7
    assert len({e['name'] for e in m['episodes']}) == 7
    assert {e['name'] for e in m['episodes']} == set(a['episode_names'])
    assert m['case_count'] == 9
    fps = float(m['fps'])
    assert fps == 15
    baseline_path = out/'qa_source_baseline.json'
    baseline = json.loads(baseline_path.read_text())
    assert sha256(selection_path) == baseline['selection_sha256']
    source_hashes = {}
    for path, expected in baseline['files'].items():
        actual = sha256(Path(path))
        assert actual == expected, f'baseline source changed: {path}'
        source_hashes[str(Path(path).relative_to(ROOT))] = actual

    fallback = set()
    for p in sorted((ROOT/'our_data/processed_v6/trajectories').glob('episode_*/comparison.npz')):
        with np.load(p, allow_pickle=False) as z:
            for row in np.flatnonzero(z['position_source'] == 'wilor_fallback'):
                fallback.add((p.parent.name, int(row)))
    assert len(fallback) == 32, f'actual fallback count {len(fallback)}'
    included = set()
    event_lookup = {}
    combined_rows = []
    video_jobs = []
    episode_results = []
    image_results = []
    seen_images = set()
    for e in m['episodes']:
        name = e['name']
        rows = np.asarray(e['rows'], dtype=np.int64)
        assert len(rows) == int(e['frames']) and len(rows)
        assert np.all(np.diff(rows) > 0), f'{name}: rows must be unique and ascending'
        assert len(e['frame_indices']) == len(rows) == len(e['time_s']) == len(e['zed_image_timestamp_ns'])
        assert len(e['crop_xywh']) == 4
        crop = np.asarray(e['crop_xywh'], dtype=float)
        assert np.isfinite(crop).all() and np.all(crop[2:] > 0)
        assert len(e['panel_crops_xywh']) == 4
        for panel_crop in e['panel_crops_xywh']:
            np.testing.assert_array_equal(panel_crop, crop)
        comparison = ROOT/'our_data/processed_v6/trajectories'/name/'comparison.npz'
        frames_jsonl = ROOT/'our_data/work_v6/episodes'/name/'frames.jsonl'
        records = [json.loads(l) for l in frames_jsonl.read_text().splitlines() if l.strip()]
        with np.load(comparison, allow_pickle=False) as z:
            d = {k: z[k] for k in z.files}
        n = len(records)
        assert int(e['original_frames']) == n
        assert rows[0] >= 0 and rows[-1] < n
        np.testing.assert_array_equal(d['frame_index'], [r['index'] for r in records])
        np.testing.assert_array_equal(d['zed_image_timestamp_ns'], [r['zed']['image_timestamp_ns'] for r in records])
        np.testing.assert_array_equal(e['frame_indices'], d['frame_index'][rows])
        np.testing.assert_allclose(e['time_s'], d['time_s'][rows], rtol=0, atol=1e-12)
        np.testing.assert_array_equal([int(v) for v in e['zed_image_timestamp_ns']], d['zed_image_timestamp_ns'][rows])
        np.testing.assert_array_equal(d['reference_joint_ids'], [0, 7, 1, 10])
        assert d['fused_reference_joints_camera_m'].shape == (n, 4, 3)
        for idx, key in enumerate(['thumb_tip_camera_m', 'thumb_ip_camera_m', 'index_tip_camera_m', 'index_dip_camera_m']):
            np.testing.assert_array_equal(d['fused_reference_joints_camera_m'][:, idx], d[key])
        np.testing.assert_allclose(d['v5_raw_xyz_m'],
            (d['thumb_tip_camera_m']+d['index_tip_camera_m'])/2, rtol=0, atol=1e-9)
        switch = np.r_[False, np.diff(d['grasp_state_raw']) != 0]
        np.testing.assert_array_equal(d['gripper_switch'], switch)
        np.testing.assert_array_equal(d['pose_held_for_gripper_switch'], switch)
        assert not np.any(switch[1:] & switch[:-1]), 'consecutive holds require separate review'
        for stage in ('raw', 'smoothed'):
            assert set(np.unique(d[f'gripper_open_{stage}'])).issubset({0, 1})
            np.testing.assert_array_equal(d[f'gripper_open_{stage}'], 1-d[f'grasp_state_{stage}'])
            for field in ('xyz_m', 'rotation_matrix'):
                v5, v6 = d[f'v5_{stage}_{field}'], d[f'v6_{stage}_{field}']
                np.testing.assert_array_equal(v6[~switch], v5[~switch])
                for row in np.flatnonzero(switch):
                    assert int(d['pose_hold_source_index'][row]) == row-1
                    np.testing.assert_array_equal(v6[row], v5[row-1])
                    np.testing.assert_array_equal(v6[row], v6[row-1])
        np.testing.assert_array_equal(d['gripper_open_raw'], d['gripper_open_smoothed'])
        merged_rows = []
        for segment in e['segments']:
            first, last = int(segment['start_row']), int(segment['end_row'])
            start, end = int(segment['clip_start_frame']), int(segment['clip_end_frame'])
            window = list(range(first, last+1))
            assert rows[start:end+1].tolist() == window
            merged_rows.extend(window)
        assert merged_rows == rows.tolist(), f'{name}: segments do not exactly match selected rows'
        for path, expected in e['source_sha256'].items():
            actual = sha256(ROOT/path)
            assert actual == expected, f'renderer source changed: {path}'
            if path in source_hashes:
                assert source_hashes[path] == expected
            source_hashes[path] = actual
        for source in (comparison, frames_jsonl):
            assert str(source.relative_to(ROOT)) in e['source_sha256']
        for row in rows:
            raw_path = ROOT/'our_data/work_v6/episodes'/name/records[row]['file']
            assert str(raw_path.relative_to(ROOT)) in e['source_sha256'], f'missing rendered source hash {raw_path}'
        for event in e['events']:
            assert event['id'] not in event_lookup
            row = int(event['row'])
            clip = int(event['clip_frame'])
            assert int(rows[clip]) == row
            assert int(event['frame_index']) == int(d['frame_index'][row])
            assert abs(float(event['time_s'])-float(d['time_s'][row])) < 1e-12
            assert set(event['focus_rows']).issubset(set(rows.tolist()))
            event_lookup[event['id']] = (name, event)
            for im in event['images']:
                ir = int(im['row'])
                assert ir in rows
                image_path = out/im['image']
                if image_path in seen_images:
                    continue
                seen_images.add(image_path)
                img = cv2.imread(str(image_path))
                assert img is not None and img.shape == (1620, 1600, 3), f'bad image {image_path}'
                image_results.append({'image': str(image_path.relative_to(out)), 'episode': name,
                                      'row': ir, 'width': img.shape[1], 'height': img.shape[0]})
        for stage in ('raw', 'smoothed'):
            for model in ('v5', 'v6'):
                d[f'{model}_{stage}_translation_step_mm'] = np.r_[0, np.linalg.norm(np.diff(d[f'{model}_{stage}_xyz_m'], axis=0), axis=1)*1000]
                d[f'{model}_{stage}_rotation_step_deg'] = rotation_steps(d[f'{model}_{stage}_rotation_matrix'])
        for case in a['cases']:
            if case['episode'] != name:
                continue
            assert set(range(case['start_row'], case['end_row']+1)).issubset(set(rows.tolist()))
            assert case['id'] in event_lookup
            event_name, event = event_lookup[case['id']]
            assert event_name == name and event['row'] == case['row']
            if case['kind'] != 'depth_fusion_fallback':
                row = case['row']
                for stage in ('raw', 'smoothed'):
                    for model in ('v5', 'v6'):
                        for metric in ('translation_step_mm', 'rotation_step_deg'):
                            key = f'{model}_{metric}'
                            np.testing.assert_allclose(case['metrics'][stage][key], d[f'{model}_{stage}_{metric}'][row], rtol=0, atol=1e-8)
        included.update((name, int(row)) for row in rows)
        combined_rows.extend({'episode': name, 'row': int(row)} for row in rows)
        for key in ('video', 'video_webm'):
            video_jobs.append((out/e[key], len(rows), fps, ffprobe))
        episode_results.append({'episode': name, 'selected_frames': len(rows), 'original_frames': n,
                                'fallback_frames_included': sum((name, int(row)) in fallback for row in rows),
                                'source_alignment_passed': True, 'pose_hold_semantics_passed': True,
                                'fixed_shared_crop_passed': True})
    assert fallback.issubset(included), f'missing fallback frames: {sorted(fallback-included)}'
    assert m['combined']['rows'] == combined_rows
    total = len(combined_rows)
    assert int(m['combined']['frames']) == total == int(m['total_frames'])
    for key in ('video', 'video_webm'):
        video_jobs.append((out/m['combined'][key], total, fps, ffprobe))
    with ThreadPoolExecutor(max_workers=2) as executor:
        videos = list(executor.map(probe_video, video_jobs))
    return {'passed': True, 'read_only_source_verification': True,
            'manifest_sha256': sha256(manifest_path), 'episode_count': len(episode_results),
            'case_count': len(a['cases']), 'event_count': len(event_lookup),
            'fallback_frames_all_included': len(fallback), 'selected_frame_count': total,
            'source_hashes_verified': len(source_hashes), 'baseline_source_files_unchanged': len(baseline['files']),
            'episodes': episode_results, 'images': image_results, 'videos': videos,
            'scope_zh': '校验来源对齐、时间映射、固定共享裁剪、二值开合与V6冻结规则、源文件SHA256及完整视频解码帧数；不证明物理位姿精度。'}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('manifest', nargs='?', type=Path, default=ROOT/'our_data/processed_v6/anomaly_review/manifest.json')
    parser.add_argument('--ffprobe', default=str(ROOT/'preours/.env/bin/ffprobe'))
    args = parser.parse_args()
    try:
        result = verify(args.manifest.resolve(), args.ffprobe)
    except Exception as exc:
        result = {'passed': False, 'error_type': type(exc).__name__, 'error': str(exc)}
        (args.manifest.parent/'qa.json').write_text(json.dumps(result, ensure_ascii=False, indent=2)+'\n')
        raise
    (args.manifest.parent/'qa.json').write_text(json.dumps(result, ensure_ascii=False, indent=2)+'\n')
    print(json.dumps({k: v for k, v in result.items() if k not in ('episodes', 'images', 'videos')}, ensure_ascii=False))
    return 0


if __name__ == '__main__':
    sys.exit(main())
