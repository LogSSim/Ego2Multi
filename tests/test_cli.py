"""Regression checks for the Ego2Multi inventory CLI."""

from contextlib import redirect_stderr, redirect_stdout
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from ego2multi import cli


class CliTests(unittest.TestCase):
    def setUp(self):
        scratch = tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parent)
        self.addCleanup(scratch.cleanup)
        self.root = Path(scratch.name)

    def run_cli(self, *args, environment=None):
        stdout = io.StringIO()
        with patch.dict(os.environ, environment or {}, clear=True), redirect_stdout(stdout):
            status = cli.main(args)
        return status, stdout.getvalue()

    def write(self, rel, contents=''):
        path = self.root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(contents)
        return path

    def put_sources(self, workflow, task):
        entry = cli.WORKFLOWS[workflow]
        for source in (*entry.sources, *entry.task_sources.get(task, ())):
            self.write(source.path)

    def training_fixture(self, task='lemon'):
        self.put_sources('sim-train', task)
        data = f'data/setting2_arx_20261203/{task}/four_arx_r5'
        manifest = json.dumps({'splits': {'train': ['train_000'], 'validation': ['validation_000']}})
        for method, name in (('marker', 'manifest.json'), ('paper', 'dataset.json')):
            self.write(f'{data}/{method}/{name}', manifest)
            for episode in ('train_000', 'validation_000'):
                self.write(f'{data}/{method}/{episode}.h5', 'presence fixture')
        self.write(f'{data}/paper_recipe.json', '{}')
        self.write('runtimes/train/bin/python', '#!/bin/sh\nexit 23\n').chmod(0o700)
        return data

    def test_list_names_and_public_hybrid_scope(self):
        status, out = self.run_cli('list', '--json')
        self.assertEqual(status, 0)
        workflows = {item['workflow']: item for item in json.loads(out)}
        self.assertEqual(tuple(workflows), ('preprocess', 'trajectory', 'scene', 'sim-data', 'sim-train', 'sim-eval', 'hybrid-train'))
        self.assertEqual(workflows['hybrid-train']['tasks'], ['lemon', 'red'])

    def test_plan_preserves_source_order_and_task_scope(self):
        self.put_sources('hybrid-train', 'red')
        status, out = self.run_cli('--root', str(self.root), '--json', 'plan', 'hybrid-train', '--task', 'red')
        self.assertEqual(status, 0)
        report = json.loads(out)
        self.assertEqual([task['task'] for task in report['tasks']], ['red'])
        steps = report['tasks'][0]['sources']
        self.assertEqual([Path(step['path']).name for step in steps],
                         ['prepare_red_hybrid.py', 'finish_red_hybrid.py', 'train_red_hybrid.py'])
        self.assertTrue(all(step['present'] for step in steps))

    def test_hybrid_stack_is_an_error(self):
        stderr = io.StringIO()
        with self.assertRaises(SystemExit) as error, redirect_stderr(stderr):
            cli.main(['plan', 'hybrid-train', '--task', 'stack'])
        self.assertEqual(error.exception.code, 2)
        self.assertIn('supports these tasks: lemon, red', stderr.getvalue())

    def test_doctor_checks_executable_manifest_and_creatable_output(self):
        self.training_fixture()
        output = self.root / 'new' / 'runs'
        status, out = self.run_cli('doctor', '--workflow', 'sim-train', '--task', 'lemon', '--strict', '--json',
                                   '--output-root', str(output), environment={
                                       'EGO2MULTI_ROOT': str(self.root),
                                       'EGO2MULTI_DATA_ROOT': str(self.root / 'data'),
                                       'EGO2MULTI_RUNTIME_ROOT': str(self.root / 'runtimes'),
                                   })
        result = json.loads(out)
        self.assertEqual(status, 0)
        self.assertTrue(result['sources_available'])
        self.assertTrue(result['external_paths_available'])
        self.assertFalse(output.exists())
        states = {item['label']: item['state'] for item in result['external']}
        self.assertEqual(states, {'HumanEgo data directory': 'available', 'Output directory': 'creatable',
                                  'Train Python': 'available', 'lemon Marker data manifest': 'available',
                                  'lemon Marker HDF5 shards': 'available', 'lemon Paper data manifest': 'available',
                                  'lemon Paper HDF5 shards': 'available', 'lemon Paper packing recipe': 'available'})

    def test_doctor_rejects_manifest_only_and_unsafe_episode_names(self):
        data = self.training_fixture('red')
        (self.root / data / 'paper/validation_000.h5').unlink()
        options = ('doctor', '--workflow', 'sim-train', '--task', 'red', '--strict', '--json',
                   '--root', str(self.root), '--data-root', str(self.root / 'data'), '--output-root', str(self.root / 'out'),
                   '--runtime-root', str(self.root / 'runtimes'))
        status, out = self.run_cli(*options)
        checks = {item['label']: item for item in json.loads(out)['external']}
        self.assertEqual(status, 1)
        self.assertEqual(checks['red Paper data manifest']['state'], 'available')
        self.assertEqual(checks['red Paper HDF5 shards']['state'], 'missing')
        self.assertEqual(checks['red Paper HDF5 shards']['files_present'], 1)
        self.write(f'{data}/marker/manifest.json', '{"splits":{"train":["../private"],"validation":["val"]}}')
        status, out = self.run_cli(*options)
        checks = {item['label']: item for item in json.loads(out)['external']}
        self.assertEqual(status, 1)
        self.assertEqual(checks['red Marker HDF5 shards']['state'], 'unusable')

    def test_doctor_evaluation_checks_both_checkpoints(self):
        self.put_sources('sim-eval', 'lemon')
        data = 'data/setting2_arx_20261203/lemon/four_arx_r5'
        self.write(f'{data}/marker_pinch/manifest.json', '{}')
        self.write(f'{data}/paper/dataset.json', '{}')
        self.write('runtimes/sim/bin/python', '#!/bin/sh\nexit 23\n').chmod(0o700)
        output = 'out/setting2_arx_20261203/lemon'
        self.write(f'{output}/marker/policy.pt', 'presence fixture')
        self.write(f'{output}/paper/latest.pt')  # A placeholder must not pass.
        options = ('doctor', '--workflow', 'sim-eval', '--task', 'lemon', '--strict', '--json',
                   '--root', str(self.root), '--data-root', str(self.root / 'data'), '--output-root', str(self.root / 'out'),
                   '--runtime-root', str(self.root / 'runtimes'))
        status, out = self.run_cli(*options)
        checks = {item['label']: item for item in json.loads(out)['external']}
        self.assertEqual(status, 1)
        self.assertEqual(checks['lemon Marker checkpoint']['state'], 'available')
        self.assertEqual(checks['lemon Paper checkpoint']['state'], 'unusable')
        self.write(f'{output}/paper/latest.pt', 'presence fixture')
        self.assertEqual(self.run_cli(*options)[0], 0)

    def test_doctor_non_strict_tolerates_external_paths_absent(self):
        self.put_sources('scene', 'stack')
        args = ('--root', str(self.root), 'doctor', '--workflow', 'scene', '--task', 'stack', '--json')
        status, out = self.run_cli(*args)
        self.assertEqual(status, 0)
        self.assertFalse(json.loads(out)['external_paths_available'])
        self.assertEqual(self.run_cli(*args, '--strict')[0], 1)
        (self.root / cli.WORKFLOWS['scene'].task_sources['stack'][0].path).unlink()
        status, out = self.run_cli(*args)
        self.assertEqual(status, 1)
        self.assertTrue(json.loads(out)['missing_sources'])

    def test_flags_override_environment_and_runtime_root(self):
        interpreter = self.write('selected/python').resolve()
        interpreter.chmod(0o700)
        status, out = self.run_cli('--root', str(self.root), 'plan', 'scene', '--task', 'stack', '--json',
                                   '--sim-python', str(interpreter), environment={
                                       'EGO2MULTI_SIM_PYTHON': str(self.root / 'bogus' / 'bin/python'),
                                       'EGO2MULTI_RUNTIME_ROOT': str(self.root / 'bogus'),
                                   })
        self.assertEqual(status, 0)
        sim = next(check for check in json.loads(out)['external'] if check['label'] == 'Sim Python')
        self.assertEqual((sim['path'], sim['state']), (str(interpreter), 'available'))

    def test_module_entry_point_infers_checkout_root(self):
        self.write('ego2multi/__init__.py')
        self.write('ego2multi/__main__.py', 'from .cli import main\nraise SystemExit(main())\n')
        for module in Path(cli.__file__).parent.glob('*.py'):
            shutil.copyfile(module, self.root / 'ego2multi' / module.name)
        self.put_sources('scene', 'red')
        proc = subprocess.run([sys.executable, '-B', '-m', 'ego2multi', 'doctor', '--workflow', 'scene', '--task', 'red', '--json'],
                              cwd=self.root, capture_output=True, text=True, check=True)
        result = json.loads(proc.stdout)
        self.assertEqual(result['package_root'], str(self.root))
        self.assertTrue(result['sources_available'])


if __name__ == '__main__':
    unittest.main()
