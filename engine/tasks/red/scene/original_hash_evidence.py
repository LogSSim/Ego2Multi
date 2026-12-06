"""Resolve a recorded source checksum using verified, independent source rereads."""
import json
from pathlib import Path
import re


def original_hashes(out, episode, entry, recorded):
    proof_path=out/"transfer"/f"{episode}.source_hash_recheck.json"
    if not proof_path.is_file():
        return recorded
    proof=json.loads(proof_path.read_text())
    original="episode.hdf5"
    source=entry["files"][original]
    digest=proof["buffered_sha256"]
    if (
        proof["episode"]!=episode
        or Path(proof["source_path"]).parts[-2:]!=(episode,original)
        or proof["bytes"]!=source["bytes"]
        or proof["mtime_ns"]!=source["mtime_ns"]
        or proof["recorded_sha256"]!=recorded[original]
        or not re.fullmatch("[0-9a-f]{64}",digest)
        or digest!=proof["direct_sha256"]
        or digest!=proof["source_block_scan_sha256"]
        or digest!=proof["h20_block_scan_sha256"]
        or proof["block_count"]!=(source["bytes"]+4194303)//4194304
    ):
        raise ValueError(f"Incorrect source checksum evidence: {proof_path}")
    return dict(recorded,**{original:digest})
