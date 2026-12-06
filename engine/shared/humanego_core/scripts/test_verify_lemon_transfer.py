"""Integrity and failure-isolation tests for downloaded episode verification."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock

from scripts import verify_lemon_transfer as verifier


class TransferVerificationTests(unittest.TestCase):
    def fixture(self, root, names):
        episodes = {}
        for name in names:
            directory = root / 'raw' / name
            directory.mkdir(parents=True)
            files = []
            for filename, content in [('episode.hdf5', b'healthy source'), ('head.mp4', b'video')]:
                path = directory / filename
                path.write_bytes(content)
                files.append(dict(file=filename, bytes=len(content),
                                  sha256=hashlib.sha256(content).hexdigest()))
            episodes[name] = dict(files=files)
        manifest = root / 'manifest.json'
        manifest.write_text(json.dumps(dict(episodes=episodes)))
        return manifest, root / 'raw', root / 'receipt.json'

    def test_bad_episode_does_not_block_good_or_complete_batch(self):
        with tempfile.TemporaryDirectory() as temporary:
            manifest, raw, receipt = self.fixture(Path(temporary), ['bad', 'good'])
            (raw / 'bad/episode.hdf5').write_bytes(b'corrupt source')
            self.assertFalse(verifier.verify(manifest, raw, receipt))
            state = json.loads(receipt.read_text())['episodes']
            self.assertEqual(state['bad']['status'], 'mismatch')
            self.assertEqual(state['good']['status'], 'passed')
            self.assertEqual(state['good']['files_verified'], 2)
            self.assertIn('mismatches', state['bad'])

    def test_unchanged_mismatch_is_not_rehashed_but_repair_is(self):
        with tempfile.TemporaryDirectory() as temporary:
            manifest, raw, receipt = self.fixture(Path(temporary), ['episode'])
            path = raw / 'episode/episode.hdf5'
            path.write_bytes(b'corrupt source')
            self.assertFalse(verifier.verify(manifest, raw, receipt))
            with mock.patch.object(verifier, 'digest', side_effect=AssertionError('Unexpected rehash')):
                self.assertFalse(verifier.verify(manifest, raw, receipt))
            path.write_bytes(b'healthy source')
            self.assertTrue(verifier.verify(manifest, raw, receipt))
            self.assertEqual(json.loads(receipt.read_text())['episodes']['episode']['status'], 'passed')

    def test_file_changed_after_hash_is_never_admitted(self):
        with tempfile.TemporaryDirectory() as temporary:
            manifest, raw, receipt = self.fixture(Path(temporary), ['changing', 'good'])
            original = verifier.digest
            path = raw / 'changing/episode.hdf5'

            def mutate_after_hash(candidate):
                result = original(candidate)
                if candidate == path:
                    candidate.write_bytes(b'corrupt source')
                return result

            with mock.patch.object(verifier, 'digest', side_effect=mutate_after_hash):
                self.assertFalse(verifier.verify(manifest, raw, receipt))
            state = json.loads(receipt.read_text())['episodes']
            self.assertEqual(state['changing']['status'], 'changing')
            self.assertEqual(state['good']['status'], 'passed')

    def test_hash_io_error_is_isolated(self):
        with tempfile.TemporaryDirectory() as temporary:
            manifest, raw, receipt = self.fixture(Path(temporary), ['unreadable', 'good'])
            original = verifier.digest

            def inaccessible(candidate):
                if candidate.parent.name == 'unreadable':
                    raise OSError('Temporarily unavailable')
                return original(candidate)

            with mock.patch.object(verifier, 'digest', side_effect=inaccessible):
                self.assertFalse(verifier.verify(manifest, raw, receipt))
            state = json.loads(receipt.read_text())['episodes']
            self.assertEqual(state['unreadable']['status'], 'error')
            self.assertEqual(state['good']['status'], 'passed')


if __name__ == '__main__':
    unittest.main()
