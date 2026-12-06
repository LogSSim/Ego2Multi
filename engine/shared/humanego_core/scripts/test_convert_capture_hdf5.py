import json
from pathlib import Path
import tempfile
import unittest
import zipfile
from unittest.mock import patch

import h5py
import numpy as np

from convert_capture_hdf5 import convert, digest, verified_frame


class CaptureHdf5ConversionTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.source = self.root / 'episode_synthetic'
        self.source.mkdir()
        self.output = self.root / 'converted'

    def fixture(self, status='completed', saved=3, committed=3, field_count=3, error=None):
        metadata = dict(schema_version=2, status=status, error=error, saved_pairs=saved,
                        session_id='episode_synthetic', cameras={'head': {'serial': 'test'}},
                        custom={'preserve': ['exact', 17]})
        records = [dict(index=10 + index, head=dict(image_timestamp_ns=1_793_954_436_641_492_557 + index * 66_666_667),
                        pair_received_skew_ms=1.5, extra={'value': index}) for index in range(3)]
        depth = np.array([[[.5, np.nan], [np.inf, -np.inf]]] * field_count, dtype=np.float32)
        rgb = np.arange(field_count * 2 * 2 * 3, dtype=np.uint8).reshape(field_count, 2, 2, 3)
        with h5py.File(self.source / 'episode.hdf5', 'w') as store:
            store.attrs['schema_version'] = 2
            store.attrs['committed_frames'] = committed
            store.attrs['metadata_json'] = json.dumps(metadata)
            store.create_dataset('frames', data=[json.dumps(record) for record in records],
                                 dtype=h5py.string_dtype('utf-8'))
            data = store.create_group('data')
            data.create_dataset('head_depth_m', data=depth)
            data.create_dataset('head_left_rgb', data=rgb)
            data.create_dataset('extra_numeric', data=np.arange(field_count, dtype=np.int64))
        return metadata, records, depth, rgb

    def test_preserves_all_fields_float_bits_and_large_integer_timestamps(self):
        metadata, records, depth, rgb = self.fixture()
        original_sha = digest(self.source / 'episode.hdf5')
        report = convert(self.source, self.output)
        self.assertEqual(digest(self.source / 'episode.hdf5'), original_sha)
        saved_metadata = json.loads((self.output / 'metadata.json').read_text())
        conversion = saved_metadata.pop('hdf5_conversion')
        self.assertEqual(saved_metadata, metadata)
        self.assertEqual(saved_metadata['schema_version'], 2)
        self.assertEqual(conversion['source_sha256'], original_sha)
        saved_records = [json.loads(line) for line in (self.output / 'frames.jsonl').read_text().splitlines()]
        for row, record in enumerate(saved_records):
            filename = record.pop('file')
            self.assertEqual(record, records[row])
            self.assertEqual(record['head']['image_timestamp_ns'], records[row]['head']['image_timestamp_ns'])
            with np.load(self.output / filename, allow_pickle=False) as archive:
                self.assertEqual(set(archive.files), {'head_depth_m', 'head_left_rgb', 'extra_numeric'})
                self.assertEqual(archive['head_depth_m'].tobytes(), depth[row].tobytes())
                np.testing.assert_array_equal(archive['head_left_rgb'], rgb[row])
                self.assertEqual(int(archive['extra_numeric']), row)
        self.assertEqual(report['frames'], 3)
        self.assertTrue(report['all_frames_bitwise_equal'])
        self.assertEqual(report['output_records_sha256'], digest(self.output / 'frames.jsonl'))
        for file in report['files']:
            self.assertEqual(file['sha256'], digest(self.output / file['file']))

    def test_unfinished_or_failed_capture_is_rejected_without_success_output(self):
        for index, kwargs in enumerate([{'status': 'recording'}, {'error': 'capture interrupted'}]):
            with self.subTest(kwargs=kwargs):
                self.fixture(**kwargs)
                output = self.root / str(index)
                with self.assertRaisesRegex(ValueError, 'completed'):
                    convert(self.source, output)
                self.assertFalse(output.exists())

    def test_inconsistent_frame_counts_are_rejected(self):
        for index, kwargs in enumerate([{'saved': 2}, {'committed': 2}, {'field_count': 2}]):
            with self.subTest(kwargs=kwargs):
                self.fixture(**kwargs)
                output = self.root / str(index)
                with self.assertRaisesRegex(ValueError, '[Cc]ount'):
                    convert(self.source, output)
                self.assertFalse((output / 'conversion_report.json').exists())

    def test_existing_output_is_not_modified(self):
        self.fixture()
        self.output.mkdir()
        sentinel = self.output / 'keep.txt'
        sentinel.write_text('existing data')
        with self.assertRaises(FileExistsError):
            convert(self.source, self.output)
        self.assertEqual(sentinel.read_text(), 'existing data')

    def test_source_change_retains_partial_output_without_success_report(self):
        self.fixture()
        with patch('convert_capture_hdf5.signature', side_effect=[(100, 1), (100, 1), (101, 2)]):
            with self.assertRaisesRegex(RuntimeError, 'changed during conversion'):
                convert(self.source, self.output)
        self.assertTrue((self.output / 'frames/000000.npz').is_file())
        self.assertFalse((self.output / 'conversion_report.json').exists())

    def test_transient_crc_is_retained_and_retried_with_full_verification(self):
        destination = self.root / 'frame.npz'
        failures = self.root / 'failures'
        original_load = np.load
        calls = []

        def load_once_corrupted(*args, **kwargs):
            calls.append(args[0])
            if len(calls) == 1:
                raise zipfile.BadZipFile('injected transient CRC failure')
            return original_load(*args, **kwargs)

        arrays = {'depth': np.array([np.nan, .123, np.inf], dtype=np.float32)}
        with patch('convert_capture_hdf5.np.load', side_effect=load_once_corrupted):
            result = verified_frame(arrays, destination, 2, 3, failures)
        self.assertEqual(result['attempts'], 2)
        self.assertEqual(len(calls), 3)
        self.assertTrue((failures / 'frame.attempt_1.npz').is_file())
        with np.load(destination) as saved:
            self.assertEqual(saved['depth'].tobytes(), arrays['depth'].tobytes())

    def test_persistent_crc_failure_never_publishes_frame(self):
        destination = self.root / 'frame.npz'
        with patch('convert_capture_hdf5.np.load', side_effect=zipfile.BadZipFile('persistent')):
            with self.assertRaisesRegex(RuntimeError, 'all verified write attempts'):
                verified_frame({'depth': np.ones(4)}, destination, 2, 3, self.root / 'failures')
        self.assertFalse(destination.exists())
        self.assertEqual(len(list((self.root / 'failures').glob('*.npz'))), 3)

    def test_strict_source_hash_change_never_publishes_success(self):
        self.fixture()
        with patch('convert_capture_hdf5.digest', side_effect=['a' * 64, 'b' * 64]):
            with self.assertRaisesRegex(RuntimeError, 'repeated hash differs'):
                convert(self.source, self.output, 2, 3, True)
        self.assertFalse((self.output / 'conversion_report.json').exists())


if __name__ == '__main__':
    unittest.main()
