"""CPU regression checks for the batch runner's interpreter paths."""
from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock
import venv

from scripts import process_lemon_marker_batch as runner


RUNNER = Path(__file__).with_name('process_lemon_marker_batch.py').resolve()


class RuntimePathsTest(unittest.TestCase):
    def test_cli_preserves_virtual_environment_interpreters(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            environment = root / 'runtime'
            venv.EnvBuilder(with_pip=False, symlinks=True).create(environment)
            runtime = environment / 'bin/python'
            self.assertTrue(runtime.is_symlink())
            inventory = root / 'inventory.json'
            inventory.write_text(json.dumps(dict(episodes=[dict(
                episode='episode_demo', bytes=1, committed_frames=1)])))
            command = [sys.executable, str(RUNNER), '--inventory', str(inventory),
                       '--raw-root', str(root / 'raw'), '--output', str(root / 'processed'),
                       '--viewer-root', str(root / 'viewer'), '--hand-calibration', str(root / 'hand.json'),
                       '--postprocess-config', str(root / 'config.json'), '--dry-run']
            for option in ('--python', '--convert-python', '--wilor-python', '--sapiens-python'):
                command.extend([option, str(runtime)])
            completed = subprocess.run(command, check=True, capture_output=True, text=True)
            plan = json.loads(completed.stdout)['commands']
            for commands in plan.values():
                for arguments in commands:
                    self.assertEqual(arguments[0], str(runtime.absolute()))
            hand_command = plan['hand'][0]
            for option in ('--wilor-python', '--sapiens-python', '--fit-python'):
                self.assertEqual(hand_command[hand_command.index(option) + 1], str(runtime.absolute()))
            context = subprocess.run([plan['hand'][0][0], '-c', 'import sys; print(sys.prefix)'],
                                     check=True, capture_output=True, text=True)
            self.assertEqual(Path(context.stdout.strip()), environment)
            self.assertNotEqual(runtime.absolute(), runtime.resolve())
            self.assertFalse((root / 'processed').exists())
            self.assertFalse((root / 'viewer').exists())


class PublicationTest(unittest.TestCase):
    def test_status_output_isolated_without_changing_episode_paths(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            args = SimpleNamespace(output=root / 'output', raw_root=root / 'raw',
                viewer_root=root / 'viewer', marker_size_note='test')
            original_paths = runner.paths(args, 'episode_demo')
            args.status_output = root / 'next_status'
            self.assertEqual(runner.paths(args, 'episode_demo'), original_paths)
            runner.publish(args, [dict(episode='episode_demo', committed_frames=1)])
            self.assertTrue((args.status_output / 'batch_status.json').is_file())
            self.assertTrue((args.status_output / 'review/index.json').is_file())
            self.assertFalse((args.output / 'batch_status.json').exists())
            self.assertFalse((args.viewer_root / 'review/index.json').exists())

    def test_rejected_optimization_keeps_both_viewers_but_marks_partial(self):
        for optimization_status, expected in [('passed', 'ready'),
                ('partial_with_infeasible_or_rejected_blocks', 'partial')]:
            with self.subTest(optimization_status=optimization_status), tempfile.TemporaryDirectory() as temporary:
                root = Path(temporary)
                args = SimpleNamespace(output=root / 'output', raw_root=root / 'raw',
                                       viewer_root=root / 'viewer', marker_size_note='test')
                inventory = [dict(episode='episode_demo', committed_frames=73)]
                values = runner.paths(args, 'episode_demo')
                for stage in ('baseline', 'baseline_viewer', 'optimized', 'comparison'):
                    runner.write(values['receipts'] / (stage + '.json'), dict(status='passed'))
                runner.write(values['baseline'] / 'report.json', dict(review_frames=[], unresolved_pose_frames=[]))
                runner.write(values['optimized'] / 'optimization_report.json', dict(
                    status=optimization_status, rejected_blocks=int(expected == 'partial'), changed_frames=5,
                    max_position_change_mm=1., comparisons={kind: {variant: dict(increasing_pairs=0)
                        for variant in ('raw', 'previous', 'optimized')} for kind in ('pick', 'place')}))
                runner.publish(args, inventory)
                result = runner.read(args.viewer_root / 'review/index.json')['episodes'][0]
                self.assertEqual(result['status'], expected)
                self.assertIsNotNone(result['baseline_url'])
                self.assertIsNotNone(result['comparison_url'])
                if expected == 'partial':
                    self.assertIn(optimization_status, result['reason'])
                    self.assertIn('rejected_blocks=1', result['reason'])
                self.assertEqual(runner.read(args.output / 'batch_status.json')['episodes']['episode_demo']['status'], expected)

    def test_main_publishes_after_every_completed_stage(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            inventory = root / 'inventory.json'
            runner.write(inventory, dict(episodes=[dict(episode='episode_demo', bytes=1, committed_frames=1)]))
            source = root / 'raw/episode_demo/episode.hdf5'
            source.parent.mkdir(parents=True)
            source.write_bytes(b'x')
            arguments = [str(RUNNER), '--inventory', str(inventory), '--raw-root', str(root / 'raw'),
                '--output', str(root / 'output'), '--viewer-root', str(root / 'viewer'),
                '--hand-calibration', str(root / 'hand.json'), '--postprocess-config', str(root / 'config.json')]
            events = []
            def completed_stage(*args):
                events.append(('stage', args[2]))
                return True
            def published(*args):
                events.append(('publish', None))
            with mock.patch.object(sys, 'argv', arguments), \
                    mock.patch.object(runner, 'readiness', return_value=dict(status='passed', sha256=runner.digest(source))), \
                    mock.patch.object(runner, 'run_stage', side_effect=completed_stage), \
                    mock.patch.object(runner, 'publish', side_effect=published):
                self.assertEqual(runner.main(), 0)
            for index, stage in enumerate(runner.STAGES):
                self.assertEqual(events[2 * index:2 * index + 2], [('stage', stage), ('publish', None)])


class EarlyReferenceVariantTests(unittest.TestCase):
    def test_variant_preserves_baseline_and_isolates_target_outputs_and_receipts(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            args = SimpleNamespace(output=root / 'output', raw_root=root / 'raw', viewer_root=root / 'viewer')
            previous = runner.paths(args, 'demo')
            args.target_variant = 'early_reference'
            revised = runner.paths(args, 'demo')
            for key in ('converted', 'geometry', 'hand', 'fit', 'baseline', 'baseline_viewer'):
                self.assertEqual(previous[key], revised[key])
            for stage in runner.STAGES:
                old = runner.stage_file(previous, stage, 'receipts', '.json')
                new = runner.stage_file(revised, stage, 'receipts', '.json')
                self.assertEqual(old == new, stage not in runner.TARGET_STAGES)
            for key in ('targets', 'optimized', 'comparison'):
                self.assertNotEqual(previous[key], revised[key])
            runner.write(runner.stage_file(previous, 'targets', 'receipts', '.json'), dict(status='passed'))
            self.assertEqual(runner.inspect_stage(revised, 'targets')['status'], 'pending')

    def test_publish_links_to_variant_comparison(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            args = SimpleNamespace(output=root / 'output', raw_root=root / 'raw',
                viewer_root=root / 'viewer', marker_size_note='test', target_variant='early_reference')
            values = runner.paths(args, 'demo')
            runner.write(runner.stage_file(values, 'baseline_viewer', 'receipts', '.json'), dict(status='passed'))
            runner.write(runner.stage_file(values, 'comparison', 'receipts', '.json'), dict(status='passed'))
            runner.publish(args, [dict(episode='demo', committed_frames=30)])
            result = runner.read(args.viewer_root / 'review/index.json')['episodes'][0]
            self.assertEqual(result['baseline_url'], '../baseline/demo/viewer.html')
            self.assertEqual(result['comparison_url'], '../comparison_early_reference/demo/viewer.html')

    def test_reference_rows_use_record_position_and_precede_closure(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            args = SimpleNamespace(reference_rows=[0, 10, 20], target_variant='early_reference',
                                   output=root / 'output', raw_root=root / 'raw', viewer_root=root / 'viewer')
            values = runner.paths(args, 'demo')
            self.assertEqual(runner.reference_rows(args, values), [0, 10, 20])
            values['converted'].mkdir(parents=True)
            (values['converted'] / 'frames.jsonl').write_text(''.join(
                json.dumps(dict(index=100 + row)) + '\n' for row in range(100)))
            for close_row, expected in ((1, [0]), (10, [0, 2, 5]), (90, [0, 20])):
                runner.write(values['baseline'] / 'report.json', dict(metadata=dict(
                    phase_selection=dict(close_frame_index=100 + close_row))))
                actual = runner.reference_rows(args, values)
                self.assertEqual(actual, expected)
                self.assertTrue(all(0 <= row < close_row for row in actual))

    def test_main_rebuilds_target_command_after_baseline_is_created(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            inventory = root / 'inventory.json'
            runner.write(inventory, dict(episodes=[dict(episode='demo', bytes=1, committed_frames=30)]))
            source = root / 'raw/demo/episode.hdf5'
            source.parent.mkdir(parents=True)
            source.write_bytes(b'x')
            values = runner.paths(SimpleNamespace(output=root / 'output', raw_root=root / 'raw',
                viewer_root=root / 'viewer', target_variant='early_reference'), 'demo')
            values['converted'].mkdir(parents=True)
            (values['converted'] / 'frames.jsonl').write_text(''.join(
                json.dumps(dict(index=row)) + '\n' for row in range(30)))
            arguments = [str(RUNNER), '--inventory', str(inventory), '--raw-root', str(root / 'raw'),
                '--output', str(root / 'output'), '--viewer-root', str(root / 'viewer'),
                '--hand-calibration', str(root / 'hand.json'), '--postprocess-config', str(root / 'config.json'),
                '--target-variant', 'early_reference']
            captured = []
            def completed_stage(*arguments):
                if arguments[2] == 'baseline':
                    runner.write(values['baseline'] / 'report.json', dict(metadata=dict(
                        phase_selection=dict(close_frame_index=10))))
                if arguments[2] == 'targets':
                    command = arguments[5][0]
                    captured.extend(command[command.index('--frames') + 1:command.index('--device')])
                return True
            with mock.patch.object(sys, 'argv', arguments), \
                    mock.patch.object(runner, 'readiness', return_value=dict(status='passed', sha256=runner.digest(source))), \
                    mock.patch.object(runner, 'run_stage', side_effect=completed_stage), \
                    mock.patch.object(runner, 'publish'):
                self.assertEqual(runner.main(), 0)
            self.assertEqual(captured, ['0', '2', '5'])


class AllTransfersGateTests(unittest.TestCase):
    def test_source_failure_is_preserved_and_other_episodes_continue(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            arguments, receipt, row = self.fixture(root)
            second = root / 'raw/second/episode.hdf5'
            second.parent.mkdir(parents=True)
            second.write_bytes(b'x')
            runner.write(receipt, dict(episodes=dict(first=row, second=row)))
            arguments.extend(['--watch', '--stage', 'prepare', '--strict-conversion'])
            executed = []

            def complete_stage(args, name, stage, values, *remaining):
                executed.append((name, stage))
                runner.write(runner.stage_file(values, stage, 'receipts', '.json'), dict(status='passed'))
                return True

            with mock.patch.object(sys, 'argv', arguments), \
                    mock.patch.object(runner, 'verify_source_digest', side_effect=[RuntimeError('bad source'), ['good', 'good']]) as verify, \
                    mock.patch.object(runner, 'run_stage', side_effect=complete_stage):
                self.assertEqual(runner.main(), 0)
                self.assertEqual(verify.call_count, 2)
            self.assertEqual(executed, [('second', 'convert'), ('second', 'geometry')])
            failure = runner.read(root / 'output/episodes/first/source_read_verification.json')
            self.assertEqual(failure['status'], 'failed')
            status = runner.read(root / 'output/batch_status.json')['episodes']['first']
            self.assertEqual(status['status'], 'failed')
            self.assertFalse((root / 'output/episodes/first/receipts/convert.json').exists())

    def fixture(self, root):
        inventory = root / 'inventory.json'
        runner.write(inventory, dict(episodes=[dict(episode=name, bytes=1, committed_frames=1)
                                             for name in ('first', 'second')]))
        receipt = root / 'ready.json'
        source = root / 'raw/first/episode.hdf5'
        source.parent.mkdir(parents=True)
        source.write_bytes(b'x')
        row = dict(status='passed', bytes=1, sha256=runner.digest(source))
        runner.write(receipt, dict(episodes=dict(first=row)))
        arguments = [str(RUNNER), '--inventory', str(inventory), '--raw-root', str(root / 'raw'),
            '--ready-manifest', str(receipt), '--output', str(root / 'output'),
            '--viewer-root', str(root / 'viewer'), '--hand-calibration', str(root / 'hand.json'),
            '--postprocess-config', str(root / 'config.json'), '--require-all-transferred']
        return arguments, receipt, row

    def test_incomplete_full_inventory_blocks_even_an_individually_ready_selection(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            arguments, _, _ = self.fixture(root)
            arguments.extend(['--episode', 'first'])
            with mock.patch.object(sys, 'argv', arguments), mock.patch.object(runner, 'run_stage') as stage:
                self.assertEqual(runner.main(), 2)
            stage.assert_not_called()
            status = runner.read(root / 'output/batch_status.json')['processing_gate']
            self.assertEqual(status['status'], 'waiting_for_all_transfers')
            self.assertEqual(status['verified_episodes'], 1)
            self.assertEqual(status['pending_episodes'], ['second'])

    def test_watch_starts_processing_only_after_every_transfer_is_ready(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            arguments, receipt, row = self.fixture(root)
            arguments.append('--watch')
            events = []

            def complete_transfer(_):
                events.append('wait')
                source = root / 'raw/second/episode.hdf5'
                source.parent.mkdir(parents=True)
                source.write_bytes(b'x')
                runner.write(receipt, dict(episodes=dict(first=row, second=row)))

            def completed_stage(*_):
                events.append('stage')
                return True

            with mock.patch.object(sys, 'argv', arguments), \
                    mock.patch.object(runner.time, 'sleep', side_effect=complete_transfer), \
                    mock.patch.object(runner, 'run_stage', side_effect=completed_stage), \
                    mock.patch.object(runner, 'inspect_stage', return_value=dict(status='passed')), \
                    mock.patch.object(runner, 'publish'):
                self.assertEqual(runner.main(), 0)
            self.assertEqual(events[0], 'wait')
            self.assertEqual(events.count('wait'), 1)
            self.assertEqual(events.count('stage'), 2 * len(runner.STAGES))

    def test_passed_receipt_with_wrong_source_size_does_not_open_gate(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            arguments, receipt, row = self.fixture(root)
            runner.write(receipt, dict(episodes=dict(first=row, second=row)))
            source = root / 'raw/second/episode.hdf5'
            source.parent.mkdir(parents=True)
            source.write_bytes(b'partial')
            with mock.patch.object(sys, 'argv', arguments), mock.patch.object(runner, 'run_stage') as stage, \
                    mock.patch.object(runner, 'publish'):
                self.assertEqual(runner.main(), 2)
            stage.assert_not_called()

    def test_dry_run_prints_commands_while_transfers_are_pending(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            arguments, _, _ = self.fixture(root)
            arguments.append('--dry-run')
            with mock.patch.object(sys, 'argv', arguments), mock.patch.object(runner, 'run_stage') as stage, \
                    mock.patch.object(runner, 'transfer_gate', side_effect=AssertionError('Dry-run must not wait')), \
                    mock.patch('builtins.print') as printed:
                self.assertEqual(runner.main(), 0)
            stage.assert_not_called()
            self.assertEqual(printed.call_count, 2)
            self.assertIn('commands', json.loads(printed.call_args.args[0]))


if __name__ == '__main__':
    unittest.main()
