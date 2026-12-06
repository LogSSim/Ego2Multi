from argparse import Namespace
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from segment_pickplace_targets import digest, plane_center, ring_interior, run


class PickPlaceTargetGeometryTests(unittest.TestCase):
    def test_ring_interior_excludes_rim(self):
        mask = np.zeros((300, 400), np.uint8)
        cv2.ellipse(mask, ((210., 140.), (180., 100.), 12.), 255, 7)
        interior, result = ring_interior(mask)
        self.assertGreater(interior[140, 210], 0)
        self.assertEqual(int(((interior > 0) & (mask > 0)).sum()), 0)
        np.testing.assert_allclose(result['center_px'], [210, 140], atol=1)

    def test_tilted_plane_center_uses_center_ray_and_rejects_depth_outliers(self):
        matrix = np.array([[600., 0, 320.], [0, 600., 240.], [0, 0, 1.]])
        rows, columns = np.meshgrid(np.arange(250, 301), np.arange(350, 401))
        rays = np.c_[(columns.ravel() - 320) / 600, (rows.ravel() - 240) / 600, np.ones(columns.size)]
        normal = np.array([.1, .6, .8])
        points = rays * (.65 / (rays @ normal))[:, None]
        points[::20, 2] += .15
        pixel = [375., 275.]
        actual, report = plane_center(points, pixel, matrix)
        center_ray = np.linalg.solve(matrix, np.r_[pixel, 1.])
        expected = center_ray * (.65 / (normal @ center_ray))
        np.testing.assert_allclose(actual, expected, atol=1e-8)
        self.assertLess(report['residual_rms_m'], 1e-8)
        self.assertLess(report['inlier_pixels'], len(points))


class PickPlaceTargetExportTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.raw = self.root / 'raw'
        self.raw.mkdir()
        self.cache = self.root / 'cache'
        self.cache.mkdir()
        matrix = [[200., 0., 80.], [0., 200., 60.], [0., 0., 1.]]
        metadata = dict(cameras={role: dict(left=dict(K=matrix)) for role in ('fix', 'other')})
        (self.raw / 'metadata.json').write_text(json.dumps(metadata))
        (self.raw / 'frames.jsonl').write_text(json.dumps(dict(index=7, file='frame.npz')) + '\n')
        depth = np.full((120, 160), .8, np.float32)
        depth[25:56, 20:51] = .6
        np.savez(self.raw / 'frame.npz', fix_left_rgb=np.zeros((120, 160, 3), np.uint8), fix_depth_m=depth)
        self.geometry = self.root / 'geometry.npz'
        np.savez(self.geometry, T_fix_marker=np.eye(4), reference_marker_id=3)
        pick_mask = np.zeros(depth.shape, np.uint8)
        pick_mask[25:56, 20:51] = 255
        place_mask = np.zeros(depth.shape, np.uint8)
        cv2.ellipse(place_mask, ((110., 65.), (60., 40.), 0.), 255, 7)
        targets = dict(camera_role='fix', source_geometry_sha256=digest(self.geometry), provenance={'detector': 'test'})
        for kind, prompt, mask in [('pick', 'red cube.', pick_mask), ('place', 'green ring.', place_mask)]:
            mask_name = kind + '.png'
            cv2.imwrite(str(self.cache / mask_name), mask)
            targets[kind] = dict(observations=[dict(frame_index=7, source_sha256=digest(self.raw / 'frame.npz'),
                mask_path=mask_name, segmentation=dict(prompt=prompt, label=kind))])
        self.cached_targets = targets
        self.save_cache()

    def save_cache(self):
        (self.cache / 'targets.json').write_text(json.dumps(self.cached_targets))

    def arguments(self, name='output', **changes):
        values = dict(raw_episode=self.raw, geometry=self.geometry, output=self.root / name,
            camera_role='fix', frames=[0], pick_prompt='red cube.', place_prompt='green ring.',
            pick_reference_mode='surface-median', place_reference_mode='ring-plane', device='cuda',
            mask_source=self.cache, skip_previews=True)
        values.update(changes)
        return Namespace(**values)

    def test_cached_masks_export_generic_references_without_previews(self):
        args = self.arguments()
        with patch('segment_pickplace_targets.SemanticSegmenter', side_effect=AssertionError('Must not load models')):
            run(args)
        result = json.loads((args.output / 'targets.json').read_text())
        np.testing.assert_allclose(result['pick']['position_fix_m'], [-.135, -.06, .6], atol=1e-7)
        np.testing.assert_allclose(result['place']['position_fix_m'], [.12, .02, .8], atol=1e-3)
        self.assertEqual(result['pick']['prompt'], 'red cube.')
        self.assertEqual(result['place']['reference_mode'], 'ring-plane')
        self.assertNotIn('lemon', result['pick']['position_definition'])
        self.assertNotIn('summary_image', result)
        self.assertNotIn('overlay_path', result['pick'])
        self.assertEqual(list(args.output.glob('*.jpg')), [])
        self.assertTrue((args.output / 'pick_000000_mask.png').is_file())
        self.assertTrue((args.output / 'place_000000_depth_region.png').is_file())
        self.assertEqual(result['pick']['observations'][0]['frame_index'], 7)

    def test_reference_modes_are_independent_of_pick_or_place_role(self):
        self.cached_targets['pick']['observations'][0]['mask_path'] = 'place.png'
        self.cached_targets['place']['observations'][0]['mask_path'] = 'pick.png'
        self.save_cache()
        args = self.arguments(pick_reference_mode='ring-plane', place_reference_mode='surface-median')
        run(args)
        result = json.loads((args.output / 'targets.json').read_text())
        self.assertIn('tabletop_plane', result['pick']['observations'][0]['segmentation'])
        self.assertNotIn('tabletop_plane', result['place']['observations'][0]['segmentation'])
        np.testing.assert_allclose(result['place']['position_fix_m'], [-.135, -.06, .6], atol=1e-7)

    def test_geometry_rejects_mismatched_camera_even_when_cache_matches(self):
        self.cached_targets['camera_role'] = 'other'
        self.save_cache()
        with self.assertRaisesRegex(ValueError, 'geometry mapping'):
            run(self.arguments(camera_role='other'))

    def test_custom_fixed_role_and_calibrated_intrinsics(self):
        metadata = json.loads((self.raw / 'metadata.json').read_text())
        metadata['cameras']['bench'] = metadata['cameras']['fix']
        (self.raw / 'metadata.json').write_text(json.dumps(metadata))
        with np.load(self.raw / 'frame.npz', allow_pickle=False) as archive:
            rgb, depth = archive['fix_left_rgb'], archive['fix_depth_m']
        np.savez(self.raw / 'frame.npz', bench_left_rgb=rgb, bench_depth_m=depth)
        np.savez(self.geometry, T_fix_marker=np.eye(4), reference_marker_id=3,
                 K_fix=np.asarray(metadata['cameras']['bench']['left']['K']),
                 metadata_json=np.asarray(json.dumps(dict(camera_role_mapping={'fix': 'bench'}))))
        self.cached_targets['camera_role'] = 'bench'
        self.cached_targets['source_geometry_sha256'] = digest(self.geometry)
        for kind in ('pick', 'place'):
            self.cached_targets[kind]['observations'][0]['source_sha256'] = digest(self.raw / 'frame.npz')
        self.save_cache()
        run(self.arguments(camera_role='bench'))
        result = json.loads((self.root / 'output/targets.json').read_text())
        self.assertEqual(result['camera_role'], 'bench')
        metadata['cameras']['bench']['left']['K'][0][0] += 1
        (self.raw / 'metadata.json').write_text(json.dumps(metadata))
        with self.assertRaisesRegex(AssertionError, 'intrinsics'):
            run(self.arguments('wrong_intrinsics', camera_role='bench'))

    def test_cached_identity_mismatches_are_rejected(self):
        for name, changes, key, replacement in [
                ('prompt', dict(pick_prompt='orange ball.'), None, None),
                ('camera', dict(camera_role='other'), None, None),
                ('geometry', {}, 'source_geometry_sha256', 'wrong'),
                ('frame', {}, 'frame', 'wrong')]:
            with self.subTest(name=name):
                original = json.loads(json.dumps(self.cached_targets))
                if key == 'frame':
                    self.cached_targets['pick']['observations'][0]['source_sha256'] = replacement
                elif key:
                    self.cached_targets[key] = replacement
                self.save_cache()
                with self.assertRaises(ValueError):
                    run(self.arguments(name, **changes))
                self.cached_targets = original
                self.save_cache()


if __name__ == '__main__':
    unittest.main()
