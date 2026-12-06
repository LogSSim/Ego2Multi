"""Independently verify saved phase boundaries, unchanged tails and smoothing bounds."""
import argparse
import json
from pathlib import Path

import numpy as np

from best_post_process.filtering import rotation_distance
from best_post_process.run import ROOT, load_npz, write_json


def verify(batch, output):
    summaries = []
    for path in sorted(output.glob('episode_*/trajectory.npz')):
        result = load_npz(path)
        source = load_npz(batch / 'nn_v5/episodes' / path.parent.name / 'grasp_center_camera_nn_v5_raw.npz')
        metadata = json.loads(str(result['metadata_json']))
        states = source['grasp_state']
        events = np.flatnonzero(np.diff(states) != 0) + 1
        if len(events) < 2 or states[0] != 0 or states[events[0]] != 1 or states[events[1]] != 0:
            raise ValueError(f'Unexpected grasp cycle: {path.parent.name}')
        close_index, reopen_index = events[:2]
        selected = np.arange(len(states)) < reopen_index
        np.testing.assert_array_equal(result['processing_mask'], selected)
        np.testing.assert_array_equal(result['phase'][:close_index], 'approach')
        np.testing.assert_array_equal(result['phase'][close_index:reopen_index], 'closed_transport')
        np.testing.assert_array_equal(result['phase'][reopen_index:], 'after_reopen_preserved')
        for key in ('frame_index', 'zed_image_timestamp_ns', 'grasp_state', 'grasp_valid'):
            np.testing.assert_array_equal(result[key], source[key])
        fields = [('position_camera_m', 'grasp_center_position_m'),
                  ('rotation_matrix', 'grasp_center_rotation_matrix'),
                  ('T_camera_grasp', 'T_reference_grasp_center'),
                  ('position_valid', 'position_valid'), ('orientation_valid', 'orientation_valid'),
                  ('pose_valid', 'pose_valid')]
        for key, source_key in fields:
            np.testing.assert_array_equal(result[key][~selected], source[source_key][~selected])
        for key in ('position_repaired', 'rotation_repaired', 'position_reason', 'rotation_reason'):
            if result[key][~selected].any():
                raise ValueError(f'Excluded frame marked modified: {key}')
        valid = result['pose_valid'] & selected
        poses = result['T_camera_grasp'][valid]
        np.testing.assert_allclose(poses[:, :3, 3], result['position_camera_m'][valid], atol=1e-12, rtol=0)
        np.testing.assert_allclose(poses[:, :3, :3], result['rotation_matrix'][valid], atol=1e-12, rtol=0)
        np.testing.assert_allclose(np.linalg.det(poses[:, :3, :3]), 1, atol=1e-6, rtol=0)
        smooth_change = np.linalg.norm(result['position_camera_m'][valid] - result['repaired_position_camera_m'][valid], axis=1)
        smooth_angle = rotation_distance(result['repaired_rotation_matrix'][valid], result['rotation_matrix'][valid]) if valid.any() else np.empty(0)
        limits = metadata['filter_config']
        if (smooth_change > limits['max_smooth_change_m'] + 1e-9).any():
            raise ValueError('Position smoothing exceeds configured bound')
        if (smooth_angle > limits['max_smooth_change_deg'] + 1e-8).any():
            raise ValueError('Rotation smoothing exceeds configured bound')
        summaries.append(dict(episode=path.parent.name, frames=len(states),
            selected_frames=int(selected.sum()), preserved_frames=int((~selected).sum()),
            position_repairs=int(result['position_repaired'].sum()),
            rotation_repairs=int(result['rotation_repaired'].sum()),
            max_smoothing_mm=float(smooth_change.max() * 1000) if len(smooth_change) else 0,
            max_smoothing_deg=float(smooth_angle.max()) if len(smooth_angle) else 0))
    if not summaries:
        raise ValueError('No completed results to verify')
    skipped_path = output / 'selection_skips.json'
    skipped = json.loads(skipped_path.read_text()) if skipped_path.exists() else {}
    expected = {path.name for path in (batch / 'grasp').glob('episode_*') if path.is_dir()}
    actual = {row['episode'] for row in summaries}
    if actual & set(skipped) or (actual | set(skipped)) - expected:
        raise ValueError('Output/skip inventory conflicts with source episodes')
    report = dict(status='passed', checked_episodes=len(summaries),
        checked_frames=sum(row['frames'] for row in summaries),
        selected_frames=sum(row['selected_frames'] for row in summaries),
        exactly_preserved_tail_frames=sum(row['preserved_frames'] for row in summaries),
        position_repair_count=sum(row['position_repairs'] for row in summaries),
        rotation_repair_count=sum(row['rotation_repairs'] for row in summaries),
        skipped_episodes=skipped, unprocessed_episodes=sorted(expected - actual - set(skipped)),
        episodes=summaries)
    write_json(output / 'verification.json', report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--batch', type=Path, default=ROOT / 'our_data/policy_data')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    report = verify(args.batch.resolve(), args.output.resolve())
    print(json.dumps({key: value for key, value in report.items() if key != 'episodes'}, ensure_ascii=False))


if __name__ == '__main__':
    main()
