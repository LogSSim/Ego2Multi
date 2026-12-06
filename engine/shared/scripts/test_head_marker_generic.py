"""Small stereo fixtures exercise role mapping without running hand models."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import cv2
import numpy as np

from head_marker_geometry import UNIT_SQUARE, detect_episode, episode_inputs
from postprocess_head_marker import object_observations, validate_alignment
from best_post_process.filtering import FilterConfig
from best_post_process.objects import ObjectConfig


ROOT = Path(__file__).resolve().parents[1]


class GenericMarkerPipelineTests(unittest.TestCase):
    def make_episode(self, root, count=18):
        episode = root / 'episode_synthetic'
        (episode / 'frames').mkdir(parents=True)
        camera = dict(stereo_baseline_m=.06)
        matrix = np.array([[600., 0, 320.], [0, 600., 240.], [0, 0, 1.]])
        for eye in ('left', 'right'):
            camera[eye] = dict(K=matrix.tolist(), image_size=[640, 480], rectified=True)
        metadata = dict(saved_pairs=count, cameras={'ego': camera}, pairing='synthetic synchronous stereo')
        (episode / 'metadata.json').write_text(json.dumps(metadata))
        dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
        tag = cv2.aruco.generateImageMarker(dictionary, 7, 100)
        records = []
        for index in range(count):
            images = {}
            for eye_index, eye in enumerate(('left', 'right')):
                points = UNIT_SQUARE * .1 @ np.diag([1., -1., -1.])
                points += [index * .0005 - eye_index * .06, 0, .6]
                pixels = points @ matrix.T
                pixels = pixels[:, :2] / pixels[:, 2:3]
                warp = cv2.getPerspectiveTransform(np.array([[0, 0], [99, 0], [99, 99], [0, 99]], np.float32), pixels.astype(np.float32))
                image = cv2.warpPerspective(tag, warp, (640, 480), flags=cv2.INTER_NEAREST, borderValue=255)
                images[f'ego_{eye}_rgb'] = np.repeat(image[:, :, None], 3, axis=2)
            filename = f'frames/{index:06d}.npz'
            np.savez_compressed(episode / filename, **images)
            records.append(dict(index=index, file=filename, ego=dict(image_timestamp_ns=1_000_000_000 + index * 66_666_667)))
        (episode / 'frames.jsonl').write_text(''.join(json.dumps(row) + '\n' for row in records))
        return episode, records

    def run_script(self, script, *arguments):
        result = subprocess.run([sys.executable, str(ROOT / 'scripts' / script), *map(str, arguments)], capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def test_custom_role_dictionary_and_no_fixed_camera_end_to_end(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            episode, records = self.make_episode(root)
            self.run_script('head_marker_geometry.py', '--raw-episode', episode,
                '--marker-size-m', '.1', '--marker-id', '7', '--dictionary', 'DICT_4X4_50',
                '--hand-camera-role', 'ego', '--object-camera-role', 'none', '--output', root / 'geometry')
            with np.load(root / 'geometry/geometry.npz', allow_pickle=False) as archive:
                geometry = {key: archive[key] for key in archive.files}
            self.assertTrue(geometry['head_marker_valid'].all())
            self.assertNotIn('T_fix_marker', geometry)
            report = json.loads(str(geometry['metadata_json']))
            self.assertEqual(report['camera_role_mapping'], {'head': 'ego'})
            self.assertEqual(report['dictionary'], 'DICT_4X4_50')
            count = len(records)
            grasp = np.tile(np.eye(4), (count, 1, 1))
            grasp[:, :3, 3] = [.1, -.05, .04]
            source_path = root / 'source.npz'
            source = dict(frame_index=np.arange(count), time_s=np.arange(count) / 15,
                zed_image_timestamp_ns=geometry['head_image_timestamp_ns'],
                T_reference_grasp_center=geometry['T_head_marker'] @ grasp,
                pose_valid=np.ones(count, bool),
                grasp_state=np.r_[np.zeros(6), np.ones(6), np.zeros(6)].astype(np.int8), grasp_valid=np.ones(count, bool))
            np.savez_compressed(source_path, **source)
            self.run_script('postprocess_head_marker.py', '--raw-episode', episode,
                '--camera-trajectory', source_path, '--geometry', root / 'geometry/geometry.npz',
                '--output', root / 'processed', '--hand-camera-role', 'ego',
                '--object-mode', 'none', '--skip-plots')
            self.assertFalse((root / 'processed/comparison_marker.png').exists())
            with np.load(root / 'processed/object_positions.npz', allow_pickle=False) as objects:
                self.assertFalse(objects['constraint_valid'].any())
                self.assertTrue(np.isnan(objects['position_marker_m']).all())
            with np.load(root / 'processed/actions_marker_smoothed.npz', allow_pickle=False) as actions:
                self.assertTrue(actions['action_valid'].all())
                np.testing.assert_allclose(actions['T_marker_grasp'], grasp, atol=1e-10)
            with self.assertRaises(ValueError):
                validate_alignment(source, geometry, records, 'head', object_mode='none')

    def test_calibrated_dimensions_are_checked(self):
        with tempfile.TemporaryDirectory() as folder:
            episode, records = self.make_episode(Path(folder), count=1)
            metadata, records, roles = episode_inputs(episode, 'ego', 'none')
            metadata['cameras']['ego']['left']['image_size'] = [320, 240]
            with self.assertRaisesRegex(ValueError, 'resolution'):
                detect_episode(episode, records, roles, metadata['cameras'], 'DICT_4X4_50')

    def test_custom_fixed_camera_surface_transforms_to_marker(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            rgb = np.zeros((100, 100, 3), np.uint8)
            rgb[40:60, 40:60] = [255, 255, 0]
            np.savez_compressed(root / 'frame.npz', bench_left_rgb=rgb, bench_depth_m=np.full((100, 100), .6, np.float32))
            transform = np.eye(4)
            transform[:3, 3] = [.1, .2, .3]
            geometry = dict(K_fix=np.array([[600., 0, 49.5], [0, 600., 49.5], [0, 0, 1.]]), T_fix_marker=transform)
            objects = object_observations(root, [dict(file='frame.npz')], geometry,
                np.array([0.]), np.array([0]), np.array([True]), ObjectConfig(), FilterConfig(), camera_role='bench')
            self.assertTrue(objects['constraint_valid'][0])
            np.testing.assert_allclose(objects['position_marker_m'][0], [-.1, -.2, .3], atol=1e-7)

    def test_nonmonotonic_camera_timestamps_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            episode, records = self.make_episode(Path(folder), count=2)
            records[1]['ego']['image_timestamp_ns'] = records[0]['ego']['image_timestamp_ns']
            (episode / 'frames.jsonl').write_text(''.join(json.dumps(row) + '\n' for row in records))
            with self.assertRaisesRegex(ValueError, 'timestamps'):
                episode_inputs(episode, 'ego', 'none')


if __name__ == '__main__':
    unittest.main()
