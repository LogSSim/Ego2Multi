import hashlib
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
from scipy.spatial.transform import Rotation

from process_pickplace_optimization import write_csv
from validate_pickplace_actions import validate_export


def file_sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def metrics(points, target):
    distance = np.linalg.norm(points - target, axis=1)
    changes = np.diff(distance)
    return dict(start_distance_m=float(distance[0]), end_distance_m=float(distance[-1]),
                increasing_pairs=int((changes > 1e-7).sum()), max_increase_m=float(max(0., changes.max())))


class PickPlaceExportValidationTests(unittest.TestCase):
    def fixture(self, root):
        paths = {name: root / filename for name, filename in
                 [('source', 'source.npz'), ('raw', 'raw.npz'), ('targets', 'targets.json'), ('geometry', 'geometry.npz')]}
        output = root / 'optimized'
        output.mkdir()
        np.savez_compressed(paths['geometry'], reference_marker_id=np.array(7))
        geometry_sha = file_sha(paths['geometry'])
        target_values = {'pick': [0., 0., 0.], 'place': [1., 0., 0.]}
        targets = dict(coordinate_frame='desk_marker', reference_marker_id=7, source_geometry_sha256=geometry_sha,
                       **{key: dict(position_marker_m=value) for key, value in target_values.items()})
        paths['targets'].write_text(json.dumps(targets))
        count = 12
        positions = np.c_[[.4, .32, .34, .2, .25, .35, .33, .6, .62, .7, .8, .9], np.zeros((count, 2))]
        poses = np.tile(np.eye(4), (count, 1, 1))
        poses[:, :3, 3] = positions
        states = np.repeat([0, 1, 0], 4).astype(np.int8)
        rotation = poses[:, :3, :3]
        valid = np.ones(count, bool)
        timestamp = 1_000_000_000 + np.arange(count) * 66_666_667
        metadata = dict(coordinate_frame='desk_marker', controlled_frame='grasp_center_not_flange',
                        position_units='metres', robot_base_or_flange_calibration_applied=False,
                        geometry_metadata=dict(marker_id=7),
                        source_files_sha256={str(paths['geometry']): geometry_sha})
        source = dict(T_marker_grasp=poses, position_marker_m=positions, rotation_matrix=rotation,
                      rotation_6d=rotation[:, :, :2].reshape(count, 6),
                      quaternion_xyzw=Rotation.from_matrix(rotation).as_quat(), rpy_xyz_rad=np.zeros((count, 3)),
                      grasp_state=states, pose_valid=valid, grasp_valid=valid, action_valid=valid,
                      frame_index=np.arange(count), head_image_timestamp_ns=timestamp,
                      time_s=(timestamp - timestamp[0]) * 1e-9, metadata_json=np.asarray(json.dumps(metadata)))
        source['action'] = np.c_[positions, source['rotation_6d'], states]
        for name in ('source', 'raw'):
            np.savez_compressed(paths[name], **source)
        optimized = {key: value.copy() for key, value in source.items()}
        optimized['T_marker_grasp'][1:3, 0, 3] = [.33, .32]
        optimized['T_marker_grasp'][5:7, 0, 3] = [.34, .35]
        optimized['position_marker_m'] = optimized['T_marker_grasp'][:, :3, 3]
        optimized['action'] = np.c_[optimized['position_marker_m'], optimized['rotation_6d'], states]
        selected = np.arange(count) < 8
        phase = np.array(['approach'] * 4 + ['closed_transport'] * 4 + ['after_reopen_preserved'] * 4)
        target_track = np.full((count, 3), np.nan)
        target_track[:4], target_track[4:8] = target_values['pick'], target_values['place']
        changes = np.linalg.norm(optimized['position_marker_m'] - positions, axis=1)
        details = dict(T_marker_grasp=optimized['T_marker_grasp'], processing_mask=selected, phase=phase,
                       position_changed=changes > 1e-10, target_position_marker_m=target_track,
                       position_change_m=changes, **{key: source[key] for key in
                            ('frame_index', 'time_s', 'pose_valid', 'grasp_state', 'grasp_valid')})
        config = dict(max_change_m=.025, max_frame_gap_s=.12, monotonic_tolerance_m=1e-7)
        selection = dict(status='selected_first_cycle', close_frame_index=4, reopen_frame_index=8,
                         selected_frames=8, preserved_frames=4)
        blocks = []
        for name, kind, start, end in [('approach', 'pick', 0, 4), ('closed_transport', 'place', 4, 8)]:
            block = np.arange(start, end)
            target = np.asarray(target_values[kind])
            blocks.append(dict(phase=name, source_array_indices=block.tolist(), frames=4,
                               start_frame_index=start, end_frame_index=end - 1, target_marker_m=target.tolist(),
                               accepted=True, before=metrics(positions[block], target),
                               after=metrics(optimized['position_marker_m'][block], target)))
        code_path = root / 'historical.py'
        code_path.write_text('changed after processing\n')
        report = dict(coordinate_frame='desk_marker', config=config, phase_selection=selection, blocks=blocks,
                      changed_frames=int((changes > 1e-10).sum()), max_position_change_mm=float(changes.max() * 1000),
                      exactly_preserved_tail_frames=4, rejected_blocks=0, status='passed',
                      source_actions=str(paths['source']), raw_actions=str(paths['raw']), target_file=str(paths['targets']),
                      source_files_sha256={**{str(path): file_sha(path) for path in paths.values()}, str(code_path): 'old-sha'})
        metadata['pickplace_optimization'] = dict(config=config, targets=target_values,
            source_actions_sha256=file_sha(paths['source']), target_file_sha256=file_sha(paths['targets']))
        optimized['metadata_json'] = np.asarray(json.dumps(metadata))
        self.save(output, optimized, details, report)
        return paths, output, optimized, details, report

    def save(self, output, optimized, details, report):
        np.savez_compressed(output / 'actions_marker_optimized.npz', **optimized)
        np.savez_compressed(output / 'optimization_details.npz', **details)
        write_csv(output / 'actions_marker_optimized.csv', optimized)
        (output / 'optimization_report.json').write_text(json.dumps(report))

    def validate(self, paths, output):
        return validate_export(output, paths['source'], paths['raw'], paths['targets'], paths['geometry'])

    def test_valid_export_accepts_historical_code_changes(self):
        with tempfile.TemporaryDirectory() as folder:
            paths, output, _, _, _ = self.fixture(Path(folder))
            result = self.validate(paths, output)
            self.assertEqual(result['status'], 'passed')
            self.assertEqual(result['changed_frames'], 4)
            self.assertEqual(result['preserved_tail_frames'], 4)
            self.assertEqual(len(result['historical_code_paths_changed']), 1)

    def test_coherent_tail_position_change_is_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            paths, output, data, details, report = self.fixture(Path(folder))
            data['T_marker_grasp'][9, 0, 3] += .001
            data['action'][9, 0] += .001
            self.save(output, data, details, report)
            with self.assertRaises(AssertionError):
                self.validate(paths, output)

    def test_coherent_orientation_change_is_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            paths, output, data, details, report = self.fixture(Path(folder))
            rotation = Rotation.from_euler('z', .1)
            data['T_marker_grasp'][1, :3, :3] = rotation.as_matrix()
            data['rotation_matrix'][1] = rotation.as_matrix()
            data['rotation_6d'][1] = rotation.as_matrix()[:, :2].reshape(6)
            data['quaternion_xyzw'][1] = rotation.as_quat()
            data['rpy_xyz_rad'][1] = rotation.as_euler('xyz')
            data['action'][1, 3:9] = data['rotation_6d'][1]
            self.save(output, data, details, report)
            with self.assertRaises(AssertionError):
                self.validate(paths, output)

    def test_forged_accepted_reversal_is_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            paths, output, data, details, report = self.fixture(Path(folder))
            data['T_marker_grasp'][1:3, 0, 3] = [.32, .34]
            data['action'][1:3, 0] = [.32, .34]
            with np.load(paths['source']) as source:
                changes = np.linalg.norm(data['position_marker_m'] - source['position_marker_m'], axis=1)
            details['position_change_m'] = changes
            details['position_changed'] = changes > 1e-10
            report['changed_frames'] = int((changes > 1e-10).sum())
            report['blocks'][0]['after'] = metrics(data['position_marker_m'][:4], np.zeros(3))
            self.save(output, data, details, report)
            with self.assertRaisesRegex(ValueError, 'moves away'):
                self.validate(paths, output)

    def test_changed_source_input_hash_is_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            paths, output, _, _, _ = self.fixture(Path(folder))
            with paths['raw'].open('ab') as stream:
                stream.write(b'changed source bytes')
            with self.assertRaisesRegex(ValueError, 'hash differs'):
                self.validate(paths, output)

    def test_report_cannot_hide_a_continuous_block(self):
        with tempfile.TemporaryDirectory() as folder:
            paths, output, data, details, report = self.fixture(Path(folder))
            report['blocks'].pop()
            self.save(output, data, details, report)
            with self.assertRaisesRegex(ValueError, 'continuous blocks differ'):
                self.validate(paths, output)


if __name__ == '__main__':
    unittest.main()
