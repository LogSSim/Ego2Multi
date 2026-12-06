import json
from pathlib import Path
import tempfile
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from scripts import run_1110_local_pipeline as runner


class LocalPipelineRecoveryTests(unittest.TestCase):
    def test_cpu_postprocess_overlaps_next_gpu_without_two_gpu_calls(self):
        with tempfile.TemporaryDirectory() as directory:
            args = SimpleNamespace(output=Path(directory), prefetch=False, prefetch_depth=2,
                                   prepare_next=False, continue_on_error=True, overlap_postprocess=True)
            rows = [dict(episode=f"episode_{index}") for index in range(3)]
            ready = {row["episode"]: {} for row in rows}
            first_post_started = threading.Event()
            second_gpu_started = threading.Event()
            gpu_active = []
            events = []

            def process(arguments, inventory, row, receipt, state, submit_postprocess):
                self.assertEqual(gpu_active, [])
                gpu_active.append(row["episode"])
                events.append(("gpu", row["episode"]))
                if row["episode"] == "episode_1":
                    self.assertTrue(first_post_started.wait(2))
                    second_gpu_started.set()
                gpu_active.pop()
                submit_postprocess(row, receipt)

            def post(arguments, inventory, row, receipt, state):
                events.append(("post", row["episode"]))
                if row["episode"] == "episode_0":
                    first_post_started.set()
                    self.assertTrue(second_gpu_started.wait(2))

            with patch.object(runner, "process_episode", side_effect=process), \
                    patch.object(runner, "postprocess_episode", side_effect=post):
                runner.run_selected(args, dict(episodes=rows), rows, ready, dict(episodes={}))
            self.assertEqual([name for stage, name in events if stage == "post"], [row["episode"] for row in rows])
            self.assertEqual(len(events), 6)

    def test_phase_issue_preserves_original_logs_and_receipts(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            episode = output / "processing/episodes/episode_bad"
            log = episode / "logs/baseline.log"
            log.parent.mkdir(parents=True)
            original = "ValueError: Phase selection failed: no_complete_first_cycle\n"
            log.write_text(original)
            receipt = episode / "receipts/baseline.json"
            runner.write(receipt, dict(status="failed", fingerprint="old"))
            state = dict(episodes={})
            runner.record_episode_failure(SimpleNamespace(output=output), dict(episode="episode_bad"),
                                          state, RuntimeError("baseline failed"))
            self.assertEqual(state["episodes"]["episode_bad"]["status"], "deferred_phase_review")
            self.assertEqual(log.read_text(), original)
            self.assertEqual(json.loads(receipt.read_text()), dict(status="failed", fingerprint="old"))
            self.assertEqual(len(list((output / "failure_history/episode_bad").glob("*.json"))), 1)

    def test_two_prefetch_workers_do_not_make_gpu_processing_concurrent(self):
        with tempfile.TemporaryDirectory() as directory:
            args = SimpleNamespace(output=Path(directory), prefetch=True, prefetch_depth=2,
                                   prepare_next=True, continue_on_error=True)
            rows = [dict(episode=f"episode_{index}") for index in range(4)]
            ready = {row["episode"]: {} for row in rows}
            events = []

            def process(arguments, inventory, row, receipt, state):
                events.append(row["episode"])
                if row["episode"] == "episode_1":
                    raise RuntimeError("preserved episode failure")

            state = dict(episodes={})
            with patch.object(runner, "prefetch_episode") as prefetch, \
                    patch.object(runner, "process_episode", side_effect=process):
                runner.run_selected(args, dict(episodes=rows), rows, ready, state)
            self.assertEqual(events, [row["episode"] for row in rows])
            self.assertEqual(prefetch.call_count, 4)
            self.assertEqual(state["episodes"]["episode_1"]["status"], "failed")

    def test_prefetch_failure_never_reaches_gpu_and_later_episode_runs(self):
        with tempfile.TemporaryDirectory() as directory:
            args = SimpleNamespace(output=Path(directory), prefetch=True, prefetch_depth=2,
                                   prepare_next=True, continue_on_error=True)
            rows = [dict(episode=f"episode_{index}") for index in range(3)]
            ready = {row["episode"]: {} for row in rows}

            def prefetch(arguments, inventory, row):
                if row["episode"] == "episode_1":
                    raise RuntimeError("source hash mismatch")

            state = dict(episodes={})
            with patch.object(runner, "prefetch_episode", side_effect=prefetch), \
                    patch.object(runner, "process_episode") as process:
                runner.run_selected(args, dict(episodes=rows), rows, ready, state)
            self.assertEqual([call.args[2]["episode"] for call in process.call_args_list], ["episode_0", "episode_2"])
            self.assertEqual(state["episodes"]["episode_1"]["status"], "failed")

    def test_published_episode_uses_report_only_aggregate_status(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            name = "episode_verified"
            source = output / "raw_cache" / name / "episode.hdf5"
            source.parent.mkdir(parents=True)
            source.write_bytes(b"source")
            row = dict(episode=name, bytes=source.stat().st_size, committed_frames=1)
            receipt = dict(sha256=runner.digest(source))
            episode = output / "processing/episodes" / name
            for stage in ("baseline", "optimized_early_reference"):
                runner.write(episode / "receipts" / (stage + ".json"), dict(status="passed"))
            runner.write(episode / "processing_issue.json", dict(status="failed", episode=name, error="old report failure"))
            args = SimpleNamespace(output=output, wait_for_source=False, skip_transfer=True,
                                   prune_cache=False, inventory=output / "inventory.json")
            state = dict(episodes={name: {}}, selected_episodes=[name])
            with patch.object(runner, "run_step") as run_step:
                runner.process_episode(args, dict(episodes=[row]), row, receipt, state)
            aggregate = next(call for call in run_step.call_args_list if call.args[2] == "aggregate_validation")
            self.assertIn("--report-only-status", aggregate.args[3])
            self.assertEqual(aggregate.args[3][-2:], ["--require-episode-validated", name])
            self.assertEqual(state["episodes"][name]["status"], "complete")
            issue = json.loads((episode / "processing_issue.json").read_text())
            self.assertEqual(issue["status"], "resolved")
            self.assertEqual(issue["error"], "old report failure")

    def test_parallel_prepare_keeps_inventory_receipts_and_status_episode_local(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            rows = [dict(episode=f"episode_{index}") for index in range(2)]
            receipts = {}
            for row in rows:
                source = output / "raw_cache" / row["episode"] / "episode.hdf5"
                source.parent.mkdir(parents=True)
                source.write_bytes(row["episode"].encode())
                row["bytes"] = source.stat().st_size
                receipts[row["episode"]] = dict(status="verified", sha256=runner.digest(source))
            ready = output / "trusted.json"
            runner.write(ready, dict(episodes=receipts))
            args = SimpleNamespace(output=output, ready_manifest=ready, prepare_next=True,
                                   inventory=output / "inventory.json")
            barrier = threading.Barrier(2)
            commands = []

            def prepare(command, **kwargs):
                name = command[command.index("--episode") + 1]
                inventory_path = Path(command[command.index("--inventory") + 1])
                ready_path = Path(command[command.index("--ready-manifest") + 1])
                status_path = Path(command[command.index("--status-output") + 1])
                self.assertEqual([row["episode"] for row in runner.read(inventory_path)["episodes"]], [name])
                self.assertEqual(runner.read(ready_path), dict(episodes={name: receipts[name]}))
                self.assertEqual(status_path, output / "prefetch_prepare" / name)
                self.assertEqual(command[command.index("--stage") + 1], "prepare")
                commands.append(name)
                barrier.wait(timeout=2)
                for stage in ("convert", "geometry"):
                    runner.write(output / "processing/episodes" / name / "receipts" / (stage + ".json"),
                                 dict(status="passed", episode=name))

            with patch.object(runner.subprocess, "run", side_effect=prepare), \
                    runner.ThreadPoolExecutor(max_workers=2) as executor:
                futures = [executor.submit(runner.prefetch_episode, args, dict(episodes=rows), row) for row in rows]
                for future in futures:
                    future.result()
            self.assertCountEqual(commands, [row["episode"] for row in rows])
            self.assertFalse((output / "status.json").exists())

    def test_prefetch_sha_mismatch_prevents_cpu_prepare(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            name = "episode_changed"
            source = output / "raw_cache" / name / "episode.hdf5"
            source.parent.mkdir(parents=True)
            source.write_bytes(b"changed")
            ready = output / "trusted.json"
            runner.write(ready, dict(episodes={name: dict(sha256="0" * 64)}))
            args = SimpleNamespace(output=output, ready_manifest=ready, prepare_next=True)
            with patch.object(runner.subprocess, "run") as execute:
                with self.assertRaisesRegex(RuntimeError, "failed two SHA256"):
                    runner.prefetch_episode(args, {}, dict(episode=name, bytes=source.stat().st_size))
            execute.assert_not_called()
            self.assertEqual(source.read_bytes(), b"changed")


if __name__ == "__main__":
    unittest.main()
