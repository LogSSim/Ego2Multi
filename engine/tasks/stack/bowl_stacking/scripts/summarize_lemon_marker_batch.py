"""Summarize integrity-gated marker processing without reading source images."""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import json
from pathlib import Path

import numpy as np


STAGES = ('convert', 'geometry', 'hand', 'baseline', 'baseline_viewer', 'targets', 'optimized', 'comparison')
TARGET_STAGES = {'targets', 'optimized', 'comparison'}


def read_optional(path):
    return json.loads(path.read_text()) if path.is_file() else None


def stereo_support(path, close_frame):
    if not path.is_file():
        return None
    with np.load(path, allow_pickle=False) as fit:
        valid = fit['stereo_measurement_valid']
        frames = fit['frame_index']
        result = {'frames': len(frames)}
        indices = np.flatnonzero(frames == close_frame) if close_frame is not None else []
        for name, joint in (('thumb_tip', 4), ('index_tip', 8)):
            result[name] = dict(valid_frames=int(valid[:, joint].sum()),
                                valid_fraction=float(valid[:, joint].mean()) if len(frames) else None,
                                first_close_supported=bool(valid[indices[0], joint]) if len(indices) else None)
        metadata = json.loads(str(fit['metadata_json'])) if 'metadata_json' in fit else {}
        calibration = metadata.get('calibration', {})
        result['calibration'] = {key: calibration.get(key) for key in
                                 ('hand', 'scale_source', 'stereo_scale_supported', 'note')}
        return result


def summarize(processed_root, source_manifest, ready_manifest, target_variant):
    source = json.loads(source_manifest.read_text())['episodes']
    ready = (read_optional(ready_manifest) or {}).get('episodes', {})
    batch = read_optional(processed_root / 'batch_status.json') or {}
    rows = []
    for name in source:
        episode = processed_root / 'episodes' / name
        target_root = episode / 'target_variants' / target_variant if target_variant else episode
        stages = {}
        for stage in STAGES:
            suffix = '_' + target_variant if target_variant and stage in TARGET_STAGES else ''
            receipt = read_optional(episode / 'receipts' / (stage + suffix + '.json'))
            stages[stage] = dict(status=receipt.get('status', 'pending'), error=receipt.get('error')) if receipt else dict(status='pending', error=None)
        geometry = read_optional(episode / 'geometry/report.json') if stages['geometry']['status'] == 'passed' else None
        baseline = read_optional(episode / 'baseline/report.json') if stages['baseline']['status'] == 'passed' else None
        targets = read_optional(target_root / 'targets/targets.json') if stages['targets']['status'] == 'passed' else None
        optimization = read_optional(target_root / 'optimized/optimization_report.json') if stages['optimized']['status'] == 'passed' else None
        verification = baseline.get('verification', {}) if baseline else {}
        selection = baseline.get('metadata', {}).get('phase_selection', {}) if baseline else {}
        close_frame = selection.get('close_frame_index')
        marker = None
        if geometry:
            marker = dict(marker_id=geometry.get('marker_id'), marker_size_m=geometry.get('marker_size_m'),
                          size_note=geometry.get('size_note'),
                          cameras={role: {key: camera.get(key) for key in
                                          ('valid_frames', 'invalid_frames', 'median_rms_px')}
                                   for role, camera in geometry.get('cameras', {}).items()})
        target_references = None
        if targets:
            target_references = {kind: dict(frame_indices=[item['frame_index'] for item in
                                                           targets.get(kind, {}).get('observations', [])],
                                             definition=targets.get(kind, {}).get('position_definition'))
                                 for kind in ('pick', 'place')}
        row = dict(episode=name, transfer_status=ready.get(name, {}).get('status', 'pending'), stages=stages,
                   marker=marker, frames=verification.get('frames'), valid_actions=verification.get('valid_actions'),
                   position_repairs=verification.get('position_repairs'), rotation_repairs=verification.get('rotation_repairs'),
                   review_frames=len(baseline['review_frames']) if baseline and 'review_frames' in baseline else None,
                   unresolved_pose_frames=len(baseline['unresolved_pose_frames']) if baseline and 'unresolved_pose_frames' in baseline else None,
                   close_frame=close_frame, reopen_frame=selection.get('reopen_frame_index'),
                   target_references=target_references,
                   optimization_status=optimization.get('status') if optimization else None,
                   max_extra_change_mm=optimization.get('max_position_change_mm') if optimization else None,
                   rejected_blocks=[{key: block.get(key) for key in
                                     ('phase', 'status', 'start_frame_index', 'end_frame_index', 'bound_shortfall_m')}
                                    for block in optimization.get('blocks', []) if not block.get('accepted')]
                                    if optimization else None,
                   stereo=stereo_support(episode / 'hand/nn_v5/episodes' / name / 'nn_v5_stereo_fit.npz', close_frame)
                   if stages['hand']['status'] == 'passed' else None)
        rows.append(row)
    return dict(updated_utc=datetime.now(timezone.utc).isoformat(), target_variant=target_variant,
                assumptions=batch.get('assumptions'),
                counts=dict(total=len(rows), transfer_passed=sum(row['transfer_status'] == 'passed' for row in rows),
                            baseline_passed=sum(row['stages']['baseline']['status'] == 'passed' for row in rows),
                            comparisons_generated=sum(row['stages']['comparison']['status'] == 'passed' for row in rows),
                            optimization_passed=sum(row['optimization_status'] == 'passed' for row in rows),
                            optimization_partial=sum(row['optimization_status'] == 'partial_with_infeasible_or_rejected_blocks' for row in rows)),
                episodes=rows)


def save_report(report, output):
    output.mkdir(parents=True, exist_ok=True)
    temporary = output / 'summary.json.tmp'
    temporary.write_text(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + '\n')
    temporary.replace(output / 'summary.json')
    fields = ('episode', 'transfer_status', 'frames', 'valid_actions', 'position_repairs', 'rotation_repairs',
              'review_frames', 'unresolved_pose_frames', 'close_frame', 'reopen_frame', 'optimization_status',
              'max_extra_change_mm', 'rejected_blocks', 'target_references', 'stages', 'stereo', 'marker')
    temporary = output / 'summary.csv.tmp'
    with temporary.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for row in report['episodes']:
            writer.writerow({key: json.dumps(value, ensure_ascii=False) if isinstance(value, (dict, list)) else value
                             for key, value in row.items() if key in fields})
    temporary.replace(output / 'summary.csv')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--processed-root', type=Path, required=True)
    parser.add_argument('--ready-manifest', type=Path, required=True)
    parser.add_argument('--source-manifest', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--target-variant', default='early_reference')
    args = parser.parse_args()
    report = summarize(args.processed_root, args.source_manifest, args.ready_manifest, args.target_variant)
    save_report(report, args.output)
    print(json.dumps(report['counts']))


if __name__ == '__main__':
    main()
