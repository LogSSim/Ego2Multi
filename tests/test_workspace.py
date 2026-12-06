"""Regression checks for the historical workspace layout."""

import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from ego2multi import workspace


class WorkspaceTests(unittest.TestCase):
    def setUp(self):
        scratch = tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parent)
        self.addCleanup(scratch.cleanup)
        self.root = Path(scratch.name) / 'repo'
        self.destination = Path(scratch.name) / 'stage' / 'workspace'

    def write(self, relative, data=b'test artifact'):
        path = self.root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
        return path

    def set_layout(self, layout):
        self.write('engine/workspace-layout.json', json.dumps(layout).encode())

    def test_deepest_directory_matches_and_binary_files_stay_intact(self):
        self.set_layout({
            'engine/experiments': 'others/humanego',
            'engine/experiments/setting2': 'others/humanego/setting2_old',
            'engine/data': 'data/humanego',
        })
        contents = b'\x00\xff\r\n'
        self.write('engine/experiments/setting2/lemon/script.py', contents)
        self.write('engine/experiments/setting2/lemon/__pycache__/script.cpython-312.pyc')
        self.write('engine/experiments/setting20/script.py')
        self.write('engine/not_mapped/script.py')
        self.write('engine/data/robots/scene.xml')
        self.write('engine/database/ignored.json')

        count = workspace.materialize_workspace(self.root, self.destination)

        self.assertEqual(count, 3)
        expected = {'others/humanego/setting2_old/lemon/script.py', 'others/humanego/setting20/script.py',
                    'data/humanego/robots/scene.xml'}
        actual = {path.relative_to(self.destination).as_posix() for path in self.destination.rglob('*')
                  if path.is_file()}
        self.assertEqual(actual, expected)
        self.assertEqual((self.destination / 'others/humanego/setting2_old/lemon/script.py').read_bytes(), contents)

    def test_existing_destination_is_left_intact(self):
        self.destination.mkdir(parents=True)
        sentinel = self.destination / 'state.json'
        sentinel.write_bytes(b'existing data')

        with self.assertRaises(FileExistsError):
            workspace.materialize_workspace(self.root, self.destination)

        self.assertEqual(sentinel.read_bytes(), b'existing data')

    def test_inside_engine_and_invalid_mappings_are_rejected(self):
        self.set_layout({'engine/experiments': 'others/../outside'})
        with self.assertRaisesRegex(ValueError, 'outside the engine directory'):
            workspace.materialize_workspace(self.root, self.root / 'engine/workspace')

        with self.assertRaisesRegex(ValueError, 'Invalid workspace layout path'):
            workspace.materialize_workspace(self.root, self.destination)
        self.assertFalse(self.destination.exists())

    def test_copy_failure_rolls_back_and_allows_retry(self):
        self.set_layout({'engine/experiments': 'others'})
        self.write('engine/experiments/lemon/script.py')
        with patch.object(workspace.shutil, 'copy2', side_effect=OSError('copy failure')):
            with self.assertRaisesRegex(OSError, 'copy failure'):
                workspace.materialize_workspace(self.root, self.destination)

        self.assertFalse(self.destination.exists())
        self.assertEqual(workspace.materialize_workspace(self.root, self.destination), 1)
        self.assertTrue((self.destination / 'others/lemon/script.py').is_file())
