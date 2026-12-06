import json
import io
from contextlib import redirect_stdout
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import aggregate_lemon53_validation as audit
from aggregate_lemon53_validation import STAGE_ARTIFACTS, final_sha_check, sha256, stage_identity


class FinalValidationGateTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.base = self.root / "processing/episode_test"
        self.viewer = self.root / "viewer/episode_test"
        self.episode = "episode_test"
        self.source_hash = "a" * 64
        self.row = dict(episode=self.episode, batch="1110", frames=1, base=str(self.base),
                        viewer=str(self.viewer), source_sha256=self.source_hash)
        for stage, (directory, filenames) in STAGE_ARTIFACTS.items():
            artifacts = {}
            for filename in filenames:
                path = self.base / directory / filename
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(b"verified artifact")
                artifacts[str(path)] = sha256(path)
            receipt = dict(status="passed", episode=self.episode,
                           identity=dict(source_sha256=self.source_hash), artifacts_sha256=artifacts)
            self.save(self.base / "receipts" / (stage + ".json"), receipt)
        frame = {key: "frames/0." + key for key in ("cloud", "rgb", "hand_mask", "clean", "mask", "gripper")}
        episode = dict(frames_data=[frame], clean_video="clean.mp4", gripper_video="gripper.mp4", comparison_video="comparison.mp4")
        self.save(self.viewer / "episode.json", episode)
        names = ["validation.json", "viewer.html", "gripper_video_validation.json", "clean.mp4", "gripper.mp4", "comparison.mp4", *frame.values()]
        for filename in names:
            path = self.viewer / filename
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(b"published bytes")
        files = {str(path.relative_to(self.viewer)): dict(sha256=sha256(path)) for path in self.viewer.rglob("*") if path.is_file()}
        self.save(self.viewer / "checksums.json", dict(files=files))

    def tearDown(self):
        self.temporary.cleanup()

    @staticmethod
    def save(path, value):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(value))

    def test_complete_bound_receipts_pass(self):
        self.assertTrue(all(stage_identity(self.base, self.episode, self.source_hash)[0].values()))
        self.assertEqual(final_sha_check([self.row])["status"], "passed")

    def test_missing_stage_receipt_fails(self):
        (self.base / "receipts/geometry.json").unlink()
        self.assertFalse(stage_identity(self.base, self.episode, self.source_hash)[0]["geometry"])
        self.assertEqual(final_sha_check([self.row])["status"], "failed")

    def test_wrong_episode_source_or_status_fails(self):
        path = self.base / "receipts/baseline.json"
        original = json.loads(path.read_text())
        for changes in (dict(episode="episode_other"), dict(status="failed"), dict(identity=dict(source_sha256="b" * 64))):
            with self.subTest(changes=changes):
                self.save(path, dict(original, **changes))
                self.assertFalse(stage_identity(self.base, self.episode, self.source_hash)[0]["baseline"])
                self.assertEqual(final_sha_check([self.row])["status"], "failed")

    def test_missing_required_artifact_checksum_fails(self):
        path = self.base / "receipts/baseline.json"
        value = json.loads(path.read_text())
        value["artifacts_sha256"].pop(str(self.base / "baseline/trajectory.npz"))
        self.save(path, value)
        self.assertEqual(final_sha_check([self.row])["status"], "failed")

    def test_missing_artifact_file_fails_receipt_gate(self):
        (self.base / "baseline/trajectory.npz").unlink()
        self.assertFalse(stage_identity(self.base, self.episode, self.source_hash)[0]["baseline"])

    def test_missing_published_sample_path_fails(self):
        path = self.viewer / "episode.json"
        value = json.loads(path.read_text())
        value["frames_data"][0]["gripper"] = None
        self.save(path, value)
        checksums_path = self.viewer / "checksums.json"
        checksums = json.loads(checksums_path.read_text())
        checksums["files"]["episode.json"]["sha256"] = sha256(path)
        self.save(checksums_path, checksums)
        self.assertEqual(final_sha_check([self.row])["status"], "failed")

    def test_missing_portable_manifest_fails(self):
        (self.viewer / "checksums.json").unlink()
        self.assertEqual(final_sha_check([self.row])["status"], "failed")

    def test_missing_portable_entry_fails(self):
        path = self.viewer / "checksums.json"
        value = json.loads(path.read_text())
        value["files"].pop("gripper.mp4")
        self.save(path, value)
        self.assertEqual(final_sha_check([self.row])["status"], "failed")

    def test_changed_artifact_bytes_fail(self):
        (self.base / "baseline/trajectory.npz").write_bytes(b"changed")
        self.assertEqual(final_sha_check([self.row])["status"], "failed")

    def test_processing_failure_without_stage_receipt_is_not_in_progress(self):
        local = self.root / "local"
        base = local / "processing/episodes" / self.episode
        issue = dict(status="failed", episode=self.episode, reason="Transfer failed")
        self.save(base / "processing_issue.json", issue)
        with patch.object(audit, "LOCAL", local), patch.object(audit, "VIEWER", self.viewer):
            row = audit.check_episode(dict(episode=self.episode, batch="1110", committed_frames=1),
                                      self.source_hash, {}, {}, {}, {})
        self.assertEqual(row["status"], "failed")
        self.assertIn("processing_issue:failed", row["explicit_failures"])
        self.assertEqual(row["processing_issue"], issue)

    def test_report_only_status_still_rejects_inventory_errors(self):
        combined, old, viewer = self.root / "combined", self.root / "old", self.root / "published"
        combined.mkdir()
        viewer.mkdir()
        self.save(old / "intake/inventory.json", dict(episodes=[]))
        self.save(self.root / "our_data/1110_lemon_processed/intake/inventory.json", dict(episodes=[]))
        self.save(old / "intake/remote_checksums.json", dict(files=[]))
        self.save(self.root / "our_data/1110_lemon_processed/intake/ready_manifest.json", dict(episodes={}))
        self.save(combined / "viewer_manifest_1109.json", dict(episodes=[]))
        with patch.multiple(audit, ROOT=self.root, COMBINED=combined, OLD=old, VIEWER=viewer):
            for flags, expected_code in (([], 1), (["--report-only-status"], 1)):
                with self.subTest(flags=flags), patch("sys.argv", ["audit", *flags]), redirect_stdout(io.StringIO()):
                    self.assertEqual(audit.main(), expected_code)
                report = json.loads((combined / "final_validation.json").read_text())
                self.assertEqual(report["status"], "failed")
                self.assertFalse(report["all_53_final_gate_passed"])
                self.assertTrue(report["inventory_errors"])

    def test_report_only_status_isolates_other_episode_failures(self):
        report = dict(status="failed", inventory_errors=[], final_sha=dict(status="not_run"),
                      episodes=[dict(episode="episode_good", status="validated"),
                                dict(episode="episode_bad", status="failed")],
                      all_53_final_gate_passed=False)
        self.assertEqual(audit.report_exit_code(report), 1)
        self.assertEqual(audit.report_exit_code(report, True, "episode_good"), 0)
        self.assertEqual(audit.report_exit_code(report, True, "episode_bad"), 1)
        self.assertEqual(audit.report_exit_code(report, True, "episode_missing"), 1)
        self.assertEqual(report["status"], "failed")
        self.assertFalse(report["all_53_final_gate_passed"])
        report["final_sha"]["status"] = "failed"
        self.assertEqual(audit.report_exit_code(report, True, "episode_good"), 1)

    def test_report_only_status_does_not_swallow_execution_errors(self):
        with patch("sys.argv", ["audit", "--report-only-status"]), \
                patch.object(audit, "read", side_effect=OSError("unreadable inventory")):
            with self.assertRaisesRegex(OSError, "unreadable inventory"):
                audit.main()


if __name__ == "__main__":
    unittest.main()
