"""Exercise process-only execution without importing or running hand models."""
import ast
from contextlib import nullcontext
import json
from pathlib import Path
from types import SimpleNamespace
import tempfile
import time
import unittest
from unittest.mock import patch

import numpy as np

import process_head_marker_hands as adapter


class HeadMarkerRuntimeTests(unittest.TestCase):
    def test_staging_retries_corrupt_bytes_and_preserves_failure(self):
        with tempfile.TemporaryDirectory() as directory:
            target = Path(directory) / 'frames/000000.npz'
            values = dict(zed_left_rgb=np.arange(18, dtype=np.uint8).reshape(2, 3, 3),
                          zed_depth_m=np.array([[np.nan, .1, .2], [.3, .4, .5]], np.float32))
            real_save = np.savez_compressed
            attempts = []

            def corrupt_first(path, **arrays):
                attempts.append(path)
                copied = {key: value.copy() for key, value in arrays.items()}
                if len(attempts) == 1:
                    copied['zed_left_rgb'][0, 0, 0] = 255
                real_save(path, **copied)

            with patch.object(adapter.np, 'savez_compressed', side_effect=corrupt_first):
                adapter.verified_frame_write(target, values)
            self.assertEqual(len(attempts), 2)
            self.assertEqual(len(list((target.parent.parent / 'verification_failures').glob('*.npz'))), 1)
            with np.load(target, allow_pickle=False) as result:
                for key, original in values.items():
                    self.assertEqual(result[key].tobytes(), original.tobytes())

    def test_staging_rejects_all_failed_attempts_without_replacing_target(self):
        with tempfile.TemporaryDirectory() as directory:
            target = Path(directory) / 'frames/000000.npz'
            target.parent.mkdir()
            target.write_bytes(b'previous target')

            def bad_archive(path, **arrays):
                Path(path).write_bytes(b'invalid archive')

            with patch.object(adapter.np, 'savez_compressed', side_effect=bad_archive) as writer:
                with self.assertRaisesRegex(RuntimeError, '3 strict verification attempts'):
                    adapter.verified_frame_write(target, dict(zed_depth_m=np.zeros((2, 3), np.float32)))
            self.assertEqual(writer.call_count, 3)
            self.assertEqual(target.read_bytes(), b'previous target')
            self.assertEqual(len(list((target.parent.parent / 'verification_failures').glob('*.npz'))), 3)

    def test_selected_venv_symlink_is_not_resolved_to_base_python(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            base = root / 'base-python'
            base.touch()
            selected = root / 'venv/bin/python'
            selected.parent.mkdir(parents=True)
            selected.symlink_to(base)
            argv = ['process_head_marker_hands.py', '--mode', 'run', '--source-episode', str(root / 'episode_test'),
                    '--batch', str(root / 'batch'), '--hand-calibration', str(root / 'hand.json'),
                    '--wilor-python', str(selected)]
            with patch('sys.argv', argv), patch.object(adapter, 'run', return_value=0) as run:
                self.assertEqual(adapter.main(), 0)
            self.assertEqual(run.call_args.args[1]['wilor'], selected)
            self.assertNotEqual(run.call_args.args[1]['wilor'], selected.resolve())

    def test_disabled_overlay_does_not_construct_graphics_or_change_prediction_arrays(self):
        source_path = Path(__file__).with_name('estimate_hand_pose_wilor_official.py')
        tree = ast.parse(source_path.read_text())
        function = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == 'process_episode')
        camera = np.array([[100., 0, 16.], [0, 100., 12.], [0, 0, 1.]])
        video_events = []

        class FakeWriter:
            def __init__(self, *arguments):
                video_events.append('construct')

            def write(self, frame):
                video_events.append('write')

            def close(self):
                video_events.append('close')

        hook = SimpleNamespace(remove=lambda: None)
        block = SimpleNamespace(register_forward_hook=lambda callback: hook)
        model = SimpleNamespace(backbone=SimpleNamespace(blocks=[block] * 32), mano=SimpleNamespace(faces=np.zeros((0, 3), int)))
        runtime = (model, None, lambda *args, **kwargs: [SimpleNamespace(boxes=[])],
                   SimpleNamespace(type='cpu'), None, None, None,
                   dict(coordinates='optical', joint_order='test'))
        namespace = dict(np=np, json=json, time=time, Path=Path, VideoWriter=FakeWriter,
                         torch=SimpleNamespace(inference_mode=nullcontext),
                         _load_camera=lambda path: (dict(settings=dict(fps=15)), camera, 32, 24),
                         _project=lambda points, matrix: np.full(points.shape[:-1] + (2,), np.nan),
                         overlay=lambda *args: np.zeros((24, 32, 3), np.uint8))
        exec(compile(ast.Module(body=[function], type_ignores=[]), str(source_path), 'exec'), namespace)
        with tempfile.TemporaryDirectory() as directory:
            episode = Path(directory)
            (episode / 'frames').mkdir()
            np.savez_compressed(episode / 'frames/000000.npz', zed_left_rgb=np.zeros((24, 32, 3), np.uint8),
                                zed_depth_m=np.full((24, 32), np.nan, np.float32))
            record = dict(index=0, file='frames/000000.npz', zed=dict(host_unix_ns=1, image_timestamp_ns=2))
            (episode / 'frames.jsonl').write_text(json.dumps(record) + '\n')
            summary = namespace['process_episode'](episode, runtime, .3, None, write_overlay=False)
            self.assertEqual(video_events, [])
            self.assertIsNone(summary['overlay_video'])
            with np.load(episode / 'hand_pose_wilor_official.npz', allow_pickle=False) as archive:
                without_video = {key: archive[key].copy() for key in archive.files if key != 'inference_s'}
            namespace['process_episode'](episode, runtime, .3, None, write_overlay=True)
            self.assertEqual(video_events, ['construct', 'write', 'close'])
            with np.load(episode / 'hand_pose_wilor_official.npz', allow_pickle=False) as archive:
                for key, value in without_video.items():
                    np.testing.assert_array_equal(archive[key], value)


if __name__ == '__main__':
    unittest.main()
