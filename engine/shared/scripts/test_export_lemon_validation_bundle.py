import hashlib
import json
from pathlib import Path
import tempfile
import unittest
import zipfile

from scripts import export_lemon_validation_bundle as exporter


class ValidationBundleTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.source = self.root / "source"
        self.index = self.root / "index.json"
        self.output = self.root / "download"
        self.name = "episode_verified"
        episode = self.source / "episodes" / self.name
        geometry = self.root / "geometry/geometry.npz"
        geometry.parent.mkdir()
        geometry.write_bytes(b"verified geometry")
        files = {relative: b"validated action bytes" for relative in exporter.ACTION_FILES}
        files["gripper/head/gripper_geometry.npz"] = b"verified gripper geometry"
        for relative in ("baseline/verification.json", "baseline/independent_validation.json",
                         "optimized/verification.json", "gripper_media_validation.json"):
            files[relative] = b'{"status":"passed"}'
        files["baseline/report.json"] = json.dumps(dict(metadata=dict(gripper_threshold=dict(close_ratio=.85, reopen_ratio=1.), source_files_sha256={
            str(geometry): hashlib.sha256(geometry.read_bytes()).hexdigest()}))).encode()
        hashes = {}
        for relative, data in files.items():
            path = episode / relative
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
            hashes[str(path)] = hashlib.sha256(data).hexdigest()
        (episode / "completion.json").write_text(json.dumps(dict(status="passed", episode=self.name,
            completed_utc="2026-11-10T09:00:00+00:00", artifacts_sha256=hashes)))
        self.row = dict(episode=self.name, frames=2, status="complete", viewer="episodes/episode_verified/viewer.html")
        self.index.write_text(json.dumps(dict(episodes=[self.row, dict(episode="episode_pending", status="pending")])))

    def test_only_completed_episode_is_packaged_with_matching_file_hashes(self):
        manifest = exporter.publish(self.source, self.index, self.output)
        self.assertEqual((manifest["ready"], manifest["expected"], manifest["total_frames"]), (1, 2, 2))
        self.assertEqual(manifest['excluded_episodes'], [dict(episode='episode_pending', status='pending')])
        with zipfile.ZipFile(self.output / "actions_latest.zip") as archive:
            self.assertFalse(any("episode_pending" in name for name in archive.namelist()))
            self.assertIn("episodes/episode_verified/geometry/geometry.npz", archive.namelist())
            for line in archive.read("SHA256SUMS").decode().splitlines():
                expected, name = line.split("  ", 1)
                self.assertEqual(hashlib.sha256(archive.read(name)).hexdigest(), expected)

    def test_artifact_tampering_preserves_previous_good_download(self):
        exporter.publish(self.source, self.index, self.output)
        previous = (self.output / "actions_latest.zip").read_bytes()
        data = self.source / "episodes" / self.name / exporter.ACTION_FILES[0]
        data.write_bytes(b"corrupted after validation")
        self.row["visual_review"] = dict(notes=["new review triggers export"])
        self.index.write_text(json.dumps(dict(episodes=[self.row])))
        with self.assertRaisesRegex(ValueError, "does not match completion receipt"):
            exporter.publish(self.source, self.index, self.output)
        self.assertEqual((self.output / "actions_latest.zip").read_bytes(), previous)

    def test_complete_index_cannot_bypass_failed_completion(self):
        path = self.source / "episodes" / self.name / "completion.json"
        receipt = json.loads(path.read_text())
        receipt["status"] = "failed"
        path.write_text(json.dumps(receipt))
        with self.assertRaisesRegex(ValueError, "matching passed completion"):
            exporter.publish(self.source, self.index, self.output)
        self.assertFalse((self.output / "actions_latest.zip").exists())

    def test_wrong_threshold_cannot_be_labeled_as_another_variant(self):
        with self.assertRaisesRegex(ValueError, "threshold does not match"):
            exporter.publish(self.source, self.index, self.output, close=.90,
                             viewer_url="http://127.0.0.1:8916/")
        self.assertFalse((self.output / "actions_latest.zip").exists())

    def test_unchanged_completed_set_keeps_download_stable(self):
        first = exporter.publish(self.source, self.index, self.output)
        archive = self.output / "actions_latest.zip"
        previous_mtime = archive.stat().st_mtime_ns
        second = exporter.publish(self.source, self.index, self.output)
        self.assertEqual(first, second)
        self.assertEqual(archive.stat().st_mtime_ns, previous_mtime)

    def test_exclusion_evidence_is_packed_and_updates_without_new_completed_data(self):
        review = self.index.parent / 'review_exclusions.json'
        evidence = dict(episodes={'episode_pending': dict(status='source_version_mismatch', expected_sha256='old')})
        review.write_text(json.dumps(evidence))
        first = exporter.publish(self.source, self.index, self.output)
        with zipfile.ZipFile(self.output / 'actions_latest.zip') as archive:
            self.assertEqual(json.loads(archive.read('review_exclusions.json')), evidence)
        evidence['episodes']['episode_pending']['observed_sha256'] = 'current'
        review.write_text(json.dumps(evidence))
        second = exporter.publish(self.source, self.index, self.output)
        self.assertNotEqual(first['signature'], second['signature'])
        self.assertEqual(first['ready'], second['ready'])


if __name__ == "__main__":
    unittest.main()
