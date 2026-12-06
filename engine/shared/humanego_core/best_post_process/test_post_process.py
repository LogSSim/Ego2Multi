"""Regression checks for repair decisions, geometric validity and input preservation."""
from dataclasses import replace
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
from scipy.spatial.transform import Rotation

from best_post_process.filtering import FilterConfig, first_grasp_cycle, repair_trajectory
from best_post_process.objects import ObjectConfig, estimate_object, validate_object_track
from best_post_process.run import process_episode


class TrajectoryTests(unittest.TestCase):
    def setUp(self):
        self.time = np.arange(15) / 15
        self.position = np.column_stack([self.time * .1, np.zeros(15), np.ones(15)])
        self.rotation = np.repeat(np.eye(3)[None], 15, axis=0)
        self.valid = np.ones(15, bool)
        self.states = np.zeros(15, np.int8)
        self.config = FilterConfig(smooth_sigma_s=0)

    def run_filter(self, position=None, rotations=None, **kwargs):
        return repair_trajectory(kwargs.pop('time_s', self.time), kwargs.pop('frame_index', np.arange(15)),
            self.position if position is None else position,
            self.rotation if rotations is None else rotations,
            kwargs.pop('valid', self.valid), kwargs.pop('states', self.states),
            config=kwargs.pop('config', self.config), **kwargs)

    def test_short_spike_repairs_using_original_anchors(self):
        source = self.position.copy()
        source[6:8, 1] = .25
        output = self.run_filter(source)
        np.testing.assert_allclose(output['position_camera_m'], self.position, atol=1e-12)
        np.testing.assert_array_equal(np.flatnonzero(output['position_repaired']), [6, 7])
        np.testing.assert_array_equal(output['position_anchor_frame_index'][6:8], [[5, 8], [5, 8]])
        np.testing.assert_array_equal(source[6:8, 1], [.25, .25])

    def test_interpolation_uses_timestamps(self):
        time_s = self.time.copy()
        time_s[7] += .015
        source = np.column_stack([time_s * .1, np.zeros(15), np.ones(15)])
        expected = source.copy()
        source[7, 2] += .3
        output = self.run_filter(source, time_s=time_s)
        np.testing.assert_allclose(output['position_camera_m'], expected, atol=1e-12)

    def test_short_missing_gap_and_no_extrapolation(self):
        source = self.position.copy()
        source[[0, 7, 14]] = np.nan
        output = self.run_filter(source)
        self.assertTrue(output['position_repaired'][7])
        self.assertFalse(output['position_valid'][0])
        self.assertFalse(output['position_valid'][14])

    def test_long_excursion_is_reviewed_without_smoothing_spread(self):
        source = self.position.copy()
        source[4:10, 1] = .4
        output = self.run_filter(source, config=FilterConfig())
        self.assertFalse(output['position_repaired'].any())
        self.assertTrue(output['review_required'][3:5].all())
        np.testing.assert_allclose(output['position_camera_m'][[3, 4, 9, 10]], source[[3, 4, 9, 10]])

    def test_normal_approach_retreat_and_motion_far_from_object(self):
        source = self.position.copy()
        source[:, 1] = .3 * np.sin(np.linspace(0, np.pi, 15))
        objects = np.repeat([[0., 0., 1.]], 15, axis=0)
        output = self.run_filter(source, object_position=objects, object_valid=self.valid)
        self.assertFalse(output['position_repaired'].any())
        np.testing.assert_array_equal(output['position_camera_m'], source)

    def test_moving_object_is_not_static_anchor(self):
        objects = self.position + [0, .025, 0]
        output = self.run_filter(object_position=objects, object_valid=self.valid)
        self.assertFalse(output['position_repaired'].any())

    def test_object_support_can_detect_lower_speed_excursion(self):
        time_s = np.arange(15) * .1
        source = np.repeat([[0., 0., 1.]], 15, axis=0)
        source[7, 1] = .1
        objects = np.repeat([[0., 0., 1.]], 15, axis=0)
        self.assertFalse(self.run_filter(source, time_s=time_s)['position_repaired'].any())
        output = self.run_filter(source, time_s=time_s, object_position=objects, object_valid=self.valid)
        self.assertTrue(output['position_repaired'][7])
        self.assertEqual(output['position_reason'][7], 4)

    def test_occluded_or_jumping_object_disables_distance_constraint(self):
        time_s = np.arange(15) * .1
        source = np.repeat([[0., 0., 1.]], 15, axis=0)
        source[7, 1] = .1
        objects = np.repeat([[0., 0., 1.]], 15, axis=0)
        object_valid = self.valid.copy()
        object_valid[7] = False
        output = self.run_filter(source, time_s=time_s, object_position=objects, object_valid=object_valid)
        self.assertFalse(output['position_repaired'].any())
        objects[7, 0] = .5
        accepted = validate_object_track(time_s, np.arange(15), objects, self.valid)
        self.assertFalse(accepted[6:9].any())

    def test_no_repair_across_state_change_time_gap_or_frame_gap(self):
        source = self.position.copy()
        source[7, 1] = .3
        states = self.states.copy()
        states[7:] = 1
        self.assertFalse(self.run_filter(source, states=states)['position_repaired'].any())
        time_s = self.time.copy()
        time_s[7:] += .5
        self.assertFalse(self.run_filter(source, time_s=time_s)['position_repaired'].any())
        indices = np.arange(15)
        indices[7:] += 1
        self.assertFalse(self.run_filter(source, frame_index=indices)['position_repaired'].any())

    def test_unknown_gripper_state_disables_repair(self):
        source = self.position.copy()
        source[7, 1] = .3
        states = self.states.copy()
        states[7] = -1
        output = self.run_filter(source, states=states)
        self.assertFalse(output['position_repaired'].any())
        self.assertTrue(output['review_required'][7])

    def test_rotation_spike_slerp_and_wraparound(self):
        rotations = self.rotation.copy()
        rotations[7] = Rotation.from_euler('z', 110, degrees=True).as_matrix()
        output = self.run_filter(rotations=rotations)
        self.assertTrue(output['rotation_repaired'][7])
        np.testing.assert_allclose(output['rotation_matrix'], self.rotation, atol=1e-12)
        rotations = Rotation.from_euler('z', np.linspace(165, 195, 15), degrees=True).as_matrix()
        output = self.run_filter(rotations=rotations, config=FilterConfig())
        self.assertFalse(output['rotation_repaired'].any())
        np.testing.assert_allclose(np.linalg.det(output['rotation_matrix']), 1, atol=1e-12)
        self.assertLess(np.max(np.abs(output['rotation_matrix'] - rotations)), .02)

    def test_smoothing_is_bounded_and_pins_transition_anchors(self):
        source = self.position.copy()
        source[:, 1] = np.array([0, .01, -.01] * 5)
        states = self.states.copy()
        states[7:] = 1
        config = replace(FilterConfig(), max_smooth_change_m=.002)
        output = self.run_filter(source, states=states, config=config)
        self.assertLessEqual(np.linalg.norm(output['position_camera_m'] - source, axis=1).max(), .002 + 1e-12)
        np.testing.assert_array_equal(output['position_camera_m'][[0, 6, 7, 14]], source[[0, 6, 7, 14]])

    def test_invalid_input_is_not_fabricated(self):
        output = self.run_filter(valid=np.zeros(15, bool))
        self.assertFalse(output['pose_valid'].any())
        self.assertTrue(np.isnan(output['position_camera_m']).all())
        with self.assertRaises(ValueError):
            self.run_filter(time_s=np.zeros(15))


class ObjectTests(unittest.TestCase):
    def setUp(self):
        self.rgb = np.zeros((120, 160, 3), np.uint8)
        self.rgb[45:65, 70:90] = [255, 220, 0]
        self.depth = np.full((120, 160), .8, np.float32)
        self.intrinsics = np.array([[150., 0, 80], [0, 150., 60], [0, 0, 1]])

    def test_backprojection_and_orientation_not_claimed(self):
        result, mask = estimate_object(self.rgb, self.depth, self.intrinsics)
        self.assertTrue(result['valid'])
        np.testing.assert_allclose(result['position_camera_m'], [-.5 / 150 * .8, -5.5 / 150 * .8, .8], atol=1e-7)
        self.assertFalse(result['orientation_valid'])
        self.assertGreater(mask.sum(), 50)

    def test_missing_depth_stays_missing(self):
        result, _ = estimate_object(self.rgb, self.depth * np.nan, self.intrinsics)
        self.assertFalse(result['valid'])
        self.assertTrue(np.isnan(result['position_camera_m']).all())

    def test_multiple_yellow_instances_require_roi(self):
        self.rgb[45:65, 25:45] = [255, 220, 0]
        result, _ = estimate_object(self.rgb, self.depth, self.intrinsics)
        self.assertEqual(result['status'], 'ambiguous_instances')
        result, _ = estimate_object(self.rgb, self.depth, self.intrinsics,
                                    ObjectConfig(roi_xyxy=(.4, 0, 1, 1)))
        self.assertTrue(result['valid'])

    def test_ambiguous_depth_layers_are_rejected(self):
        self.depth[:, 80:] = 1.4
        result, _ = estimate_object(self.rgb, self.depth, self.intrinsics)
        self.assertEqual(result['status'], 'ambiguous_depth_layers')

    def test_external_mask_is_single_instance_and_original_grid(self):
        mask = np.zeros((120, 160), np.uint8)
        mask[45:65, 70:90] = 255
        result, _ = estimate_object(np.zeros_like(self.rgb), self.depth, self.intrinsics, supplied_mask=mask)
        self.assertTrue(result['valid'])
        with self.assertRaises(ValueError):
            estimate_object(self.rgb, self.depth, self.intrinsics, supplied_mask=mask[::2])


class IntegrationTests(unittest.TestCase):
    def test_episode_preserves_source_and_frame_identity(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            name = 'episode_test'
            raw = root / 'grasp' / name
            frames = raw / 'frames'
            frames.mkdir(parents=True)
            trajectories = root / 'nn_v5/episodes' / name
            trajectories.mkdir(parents=True)
            intrinsics = np.array([[150., 0, 80], [0, 150., 60], [0, 0, 1]])
            count = 12
            timestamps = 1700000000000000000 + np.arange(count, dtype=np.int64) * 66666667
            records = []
            for index in range(count):
                rgb = np.zeros((120, 160, 3), np.uint8)
                rgb[45:65, 70:90] = [255, 220, 0]
                np.savez(frames / f'{index:06d}.npz', zed_left_rgb=rgb,
                         zed_depth_m=np.full((120, 160), .8, np.float32))
                records.append(dict(index=index, file=f'frames/{index:06d}.npz',
                                    zed=dict(image_timestamp_ns=int(timestamps[index]))))
            (raw / 'frames.jsonl').write_text('\n'.join(json.dumps(record) for record in records))
            (raw / 'metadata.json').write_text(json.dumps(dict(status='completed', saved_pairs=count,
                color_order='RGB', cameras=dict(zed=dict(left=dict(rectified=True, K=intrinsics.tolist(), image_size=[160, 120]))))))
            positions = np.repeat([[0., 0., .8]], count, axis=0)
            positions[4, 0] = .25
            states = np.zeros(count, np.int8)
            states[2:8] = 1
            positions[9, 1] = .3
            source = trajectories / 'grasp_center_camera_nn_v5_raw.npz'
            np.savez(source, frame_index=np.arange(count), zed_image_timestamp_ns=timestamps,
                grasp_center_position_m=positions, grasp_center_rotation_matrix=np.repeat(np.eye(3)[None], count, axis=0),
                pose_valid=np.ones(count, bool), grasp_state=states, grasp_valid=np.ones(count, bool), camera_matrix=intrinsics,
                metadata_json=np.asarray(json.dumps(dict(coordinate_frame='zed_left_rectified_optical',
                    controlled_frame='grasp_center_not_flange', stage='raw'))))
            source_bytes = source.read_bytes()
            report = process_episode(root, name, root / 'output', FilterConfig(), ObjectConfig())
            self.assertEqual(report['position_repaired_frames'], [4])
            self.assertEqual(source.read_bytes(), source_bytes)
            with np.load(root / 'output' / name / 'trajectory.npz') as result:
                np.testing.assert_array_equal(result['zed_image_timestamp_ns'], timestamps)
                np.testing.assert_array_equal(result['grasp_state'], states)
                np.testing.assert_array_equal(result['position_camera_m'][8:], positions[8:])
                self.assertFalse(result['processing_mask'][8:].any())
            self.assertTrue((root / 'output' / name / 'comparison.png').is_file())
            with self.assertRaises(FileExistsError):
                process_episode(root, name, root / 'output', FilterConfig(), ObjectConfig())


class PhaseTests(unittest.TestCase):
    def test_first_complete_cycle_excludes_reopening_and_later_cycles(self):
        states = np.array([0, 0, 0, 1, 1, 1, 0, 0, 1, 0])
        selected, phases, report = first_grasp_cycle(np.arange(10) / 15, np.arange(10), states, np.ones(10, bool))
        np.testing.assert_array_equal(np.flatnonzero(selected), np.arange(6))
        self.assertEqual(report['close_frame_index'], 3)
        self.assertEqual(report['reopen_frame_index'], 6)
        self.assertTrue((phases[6:] == 'after_reopen_preserved').all())

    def test_missing_events_and_ambiguous_states_do_not_process(self):
        for states in [np.zeros(10), np.ones(10), np.array([0] * 4 + [1] * 6),
                       np.array([0, 0, -1, 1, 1, 0, 0, 0, 0, 0])]:
            selected, _, _ = first_grasp_cycle(np.arange(10) / 15, np.arange(10), states, np.ones(10, bool))
            self.assertFalse(selected.any())

    def test_release_within_gap_is_not_inferred(self):
        states = np.array([0, 0, 1, 1, 0, 0])
        timestamps = np.arange(6) / 15
        timestamps[4:] += .5
        selected, _, report = first_grasp_cycle(timestamps, np.arange(6), states, np.ones(6, bool))
        self.assertFalse(selected.any())
        self.assertEqual(report['status'], 'gripper_transition_inside_time_or_frame_gap')

    def test_preserved_tail_is_exact_and_not_used_as_context(self):
        time_s = np.arange(15) / 15
        states = np.array([0] * 5 + [1] * 5 + [0] * 5)
        selected, _, _ = first_grasp_cycle(time_s, np.arange(15), states, np.ones(15, bool))
        position = np.column_stack([time_s * .1, np.zeros(15), np.ones(15)])
        position[12, 1] = 8.
        position[14] = np.nan
        rotation = Rotation.from_euler('z', np.arange(15) * 2., degrees=True).as_matrix()
        rotation[12] = Rotation.from_euler('y', 170, degrees=True).as_matrix()
        output = repair_trajectory(time_s, np.arange(15), position, rotation, np.ones(15, bool), states,
                                    processing_mask=selected)
        np.testing.assert_array_equal(output['position_camera_m'][10:], position[10:])
        np.testing.assert_array_equal(output['rotation_matrix'][10:], rotation[10:])
        self.assertFalse(output['position_repaired'][10:].any())
        self.assertFalse(output['rotation_repaired'][10:].any())
        self.assertFalse(output['review_required'][10:].any())
        position[10:] = 1000.
        other = repair_trajectory(time_s, np.arange(15), position, rotation, np.ones(15, bool), states,
                                    processing_mask=selected)
        np.testing.assert_array_equal(output['position_camera_m'][:10], other['position_camera_m'][:10])


if __name__ == '__main__':
    unittest.main()
