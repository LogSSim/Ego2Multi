import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import publish_1110_local_head_review as publisher


class CachePruningTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.local = self.root / "local_processing"
        self.name = "episode_example"
        self.base = self.local / "processing/episodes" / self.name
        self.source_hash = hashlib.sha256(b"source").hexdigest()
        self.head_qa = self.local / "qa.json"
        self.viewer_root = self.root / "viewer"
        self.viewer = self.viewer_root / "episodes" / self.name
        self.viewer.mkdir(parents=True)
        (self.viewer / "cloud.bin").write_bytes(b"cloud")
        publisher.write(self.head_qa, dict(status="passed"))
        publisher.write(self.root / "our_data/1110_lemon_processed/intake/ready_manifest.json",
                        dict(episodes={self.name: dict(sha256=self.source_hash)}))
        publisher.write(self.viewer / "checksums.json", dict(files={"cloud.bin": dict(bytes=5,
                        sha256=hashlib.sha256(b"cloud").hexdigest())}))
        publisher.write(self.base / "review_publication.json", dict(status="passed", episode=self.name,
                        source_hdf5_sha256=self.source_hash, head_qa=str(self.head_qa),
                        head_qa_sha256=publisher.digest(self.head_qa), viewer=str(self.viewer)))
        self.candidates = [self.local / "raw_cache" / self.name,
                           self.base / "converted" / self.name / "frames",
                           self.base / "hand/grasp" / self.name / "frames"]
        for directory in self.candidates:
            directory.mkdir(parents=True)
            (directory / "cache.bin").write_bytes(b"cache")
        self.metadata = self.base / "converted" / self.name / "metadata.json"
        publisher.write(self.metadata, dict(source="retained"))
        self.addCleanup(patch.stopall)
        patch.object(publisher, "ROOT", self.root).start()
        patch.object(publisher, "LOCAL", self.local).start()
        patch.object(publisher, "VIEWER", self.viewer_root).start()

    def test_only_verified_temporary_copies_are_pruned(self):
        publisher.prune_cache(self.name)
        self.assertTrue(all(not directory.exists() for directory in self.candidates))
        self.assertTrue(self.metadata.is_file())
        self.assertTrue((self.viewer / "cloud.bin").is_file())
        receipt = json.loads((self.base / "cache_pruning.json").read_text())
        self.assertEqual(len(receipt["removed"]), 3)

    def test_changed_publication_keeps_all_input_caches(self):
        (self.viewer / "cloud.bin").write_bytes(b"wrong")
        with self.assertRaises(ValueError):
            publisher.prune_cache(self.name)
        self.assertTrue(all(directory.is_dir() for directory in self.candidates))

    def test_failed_head_audit_keeps_all_input_caches(self):
        publisher.write(self.head_qa, dict(status="failed"))
        with self.assertRaises(ValueError):
            publisher.prune_cache(self.name)
        self.assertTrue(all(directory.is_dir() for directory in self.candidates))

    def test_link_in_later_cache_prevents_any_pruning(self):
        outside = self.root / "retained.bin"
        outside.write_bytes(b"retained")
        (self.candidates[-1] / "link").symlink_to(outside)
        with self.assertRaises(ValueError):
            publisher.prune_cache(self.name)
        self.assertTrue(all(directory.is_dir() for directory in self.candidates))
        self.assertEqual(outside.read_bytes(), b"retained")

    def test_changed_passed_receipt_keeps_all_input_caches(self):
        publisher.write(self.head_qa, dict(status="passed", changed=True))
        with self.assertRaises(ValueError):
            publisher.prune_cache(self.name)
        self.assertTrue(all(directory.is_dir() for directory in self.candidates))


if __name__ == "__main__":
    unittest.main()
