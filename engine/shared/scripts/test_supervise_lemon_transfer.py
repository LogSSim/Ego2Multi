"""CPU checks for disjoint copying and integrity-gated repair plans."""
import json
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock

from scripts import supervise_lemon_transfer as supervisor


class TransferPlanTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.name = 'episode_demo'
        self.directory = self.root / self.name
        self.directory.mkdir()
        self.path = self.directory / 'episode.hdf5'
        self.path.write_bytes(b'capture')
        self.files = [dict(file='episode.hdf5', bytes=7, mtime_ns=self.path.stat().st_mtime_ns)]
        self.manifest = {self.name: dict(files=self.files)}

    def plan(self, receipt):
        return supervisor.plan_shard([self.name], self.manifest, {self.name: receipt}, self.root)

    def test_verified_and_unverified_completed_files_are_not_recopied(self):
        self.assertEqual(self.plan(dict(status='passed'))['files'], [])
        self.assertEqual(self.plan({})['files'], [])
        self.path.write_bytes(b'bad')
        self.assertEqual(self.plan({})['files'], [self.name + '/episode.hdf5'])
        self.assertFalse(self.plan({})['checksum'])

    def test_only_current_rejected_snapshot_is_repaired(self):
        receipt = dict(status='mismatch', snapshot=supervisor.local_signature(self.directory, self.files),
                       mismatches=[dict(file='episode.hdf5')])
        self.assertTrue(self.plan(receipt)['checksum'])
        self.assertEqual(self.plan(receipt)['files'], [self.name + '/episode.hdf5'])
        os.utime(self.path, ns=(1, 1))
        self.assertEqual(self.plan(receipt)['files'], [])
        self.path.write_bytes(b'partial')
        self.path.unlink()
        self.assertEqual(self.plan(receipt)['files'], [self.name + '/episode.hdf5'])

    def test_completion_requires_every_expected_episode_passed(self):
        self.assertFalse(supervisor.complete(self.manifest, {'unrelated': dict(status='passed')}))
        self.assertFalse(supervisor.complete(self.manifest, {self.name: dict(status='mismatch')}))
        self.assertTrue(supervisor.complete(self.manifest, {self.name: dict(status='passed')}))

    def test_shards_must_partition_all_episodes(self):
        for index in (0, 1):
            (self.root / f'transfer_shard_{index}.txt').write_text(self.name + '/\n')
        with self.assertRaisesRegex(ValueError, 'partition'):
            supervisor.load_shards(self.root, 2, self.manifest)

    def test_checksum_command_preserves_backup_and_remote_path(self):
        args = SimpleNamespace(intake=self.root, host='operator@example', remote_root='/source with & space', root=self.root)
        command = supervisor.command(args, 0, self.root / 'socket with space', dict(checksum=True), 1)
        self.assertIn('--checksum', command)
        self.assertIn('--no-whole-file', command)
        self.assertIn('--backup', command)
        self.assertIn('--protect-args', command)
        self.assertIn('operator@example:/source with & space/', command)
        self.assertNotIn('--delete', command)
        ssh = command[command.index('-e') + 1]
        self.assertIn('ServerAliveInterval=30', ssh)
        self.assertIn('ServerAliveCountMax=3', ssh)
        self.assertIn('ProxyCommand=false', ssh)


class NetworkGateTests(unittest.TestCase):
    def test_tcp_probe_removes_username_and_respects_port(self):
        with mock.patch.object(supervisor.socketlib, 'create_connection') as connect:
            self.assertTrue(supervisor.remote_available('operator@example', 2200))
            connect.assert_called_once_with(('example', 2200), timeout=3.)
        with mock.patch.object(supervisor.socketlib, 'create_connection', side_effect=TimeoutError()):
            self.assertFalse(supervisor.remote_available('operator@example', 22))

    def test_master_process_check_is_replaced_by_bounded_remote_probe(self):
        with mock.patch.object(supervisor.subprocess, 'run', side_effect=[
                supervisor.subprocess.TimeoutExpired('ssh', 8), SimpleNamespace(returncode=0)]) as run:
            self.assertEqual(supervisor.live_sockets([Path('/dead'), Path('/live')], 'operator@example', 2200),
                             [Path('/live')])
            arguments = run.call_args.args[0]
            self.assertEqual(arguments[-2:], ['operator@example', 'true'])
            self.assertIn('2200', arguments)
            self.assertNotIn('check', arguments)
            self.assertIn('ProxyCommand=false', arguments)
            self.assertEqual(run.call_args.kwargs['timeout'], 8)

    def test_unreachable_network_consumes_no_attempt_and_starts_no_copy(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            manifest = root / 'manifest.json'
            manifest.write_text(json.dumps(dict(episodes={'episode_demo': dict(files=[dict(
                file='episode.hdf5', bytes=7, mtime_ns=1)])})))
            (root / 'transfer_shard_0.txt').write_text('episode_demo/\n')
            state_path = root / 'transfer_supervisor_state.json'
            supervisor.save(state_path, dict(attempts={}, events=[], status='failed', error='old failure'))
            arguments = ['supervisor', '--source-manifest', str(manifest), '--root', str(root / 'raw'),
                         '--receipt', str(root / 'receipt.json'), '--intake', str(root),
                         '--host', 'operator@example', '--remote-root', '/captures', '--socket', '/socket',
                         '--shards', '1']
            observed = []

            def stop_after_poll(seconds):
                observed.append(supervisor.read(state_path))
                raise KeyboardInterrupt()

            with mock.patch('sys.argv', arguments), mock.patch.object(supervisor.signal, 'signal'), \
                    mock.patch.object(supervisor, 'external_shards', return_value=set()), \
                    mock.patch.object(supervisor, 'remote_available', return_value=False), \
                    mock.patch.object(supervisor, 'live_sockets') as sockets, \
                    mock.patch.object(supervisor.subprocess, 'Popen') as copy, \
                    mock.patch.object(supervisor.time, 'sleep', side_effect=stop_after_poll):
                with self.assertRaises(KeyboardInterrupt):
                    supervisor.main()
                copy.assert_not_called()
                sockets.assert_not_called()
            self.assertEqual(observed[0]['status'], 'waiting_network')
            self.assertEqual(observed[0]['attempts'], {})
            self.assertNotIn('error', observed[0])
            self.assertEqual(supervisor.read(state_path)['attempts'], {})


class ExternalShardTests(unittest.TestCase):
    def test_changed_rsync_cwd_still_identifies_the_original_relative_plan(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            repo = root / 'repo'
            intake = repo / 'intake'
            destination = repo / 'raw/captures'
            intake.mkdir(parents=True)
            destination.mkdir(parents=True)
            (intake / 'transfer_shard_0.txt').write_text('episode_demo/\n')
            processes = root / 'proc'
            process = processes / '100'
            process.mkdir(parents=True)
            (process / 'cmdline').write_bytes(b'rsync\0--files-from=intake/transfer_shard_0.txt\0')
            (process / 'cwd').symlink_to(destination, target_is_directory=True)
            self.assertEqual(supervisor.external_shards(intake, 2, processes), {0})

    def test_unrelated_relative_plan_is_not_matched_by_filename_alone(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            intake = root / 'repo/intake'
            unrelated = root / 'unrelated/raw'
            intake.mkdir(parents=True)
            unrelated.mkdir(parents=True)
            (intake / 'transfer_shard_0.txt').write_text('episode_demo/\n')
            processes = root / 'proc'
            process = processes / '101'
            process.mkdir(parents=True)
            (process / 'cmdline').write_bytes(b'rsync\0--files-from=intake/transfer_shard_0.txt\0')
            (process / 'cwd').symlink_to(unrelated, target_is_directory=True)
            self.assertEqual(supervisor.external_shards(intake, 2, processes), set())

    def test_absolute_managed_plan_and_non_rsync_process_are_distinguished(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            intake = root / 'intake'
            intake.mkdir()
            plan = intake / 'supervisor_shard_1.txt'
            plan.write_text('episode_demo/episode.hdf5\n')
            processes = root / 'proc'
            for identifier, executable in [('102', 'rsync'), ('103', 'python')]:
                process = processes / identifier
                process.mkdir(parents=True)
                arguments = [executable, '--files-from=' + str(plan)]
                (process / 'cmdline').write_bytes(b'\0'.join(os.fsencode(value) for value in arguments))
                (process / 'cwd').symlink_to(root, target_is_directory=True)
            self.assertEqual(supervisor.external_shards(intake, 2, processes), {1})


if __name__ == '__main__':
    unittest.main()
