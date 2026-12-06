#!/usr/bin/env python3
"""Read-only integrity probes for the 1110 source and in-memory codecs."""
from pathlib import Path
import hashlib
import io
import json
import os
import time
import zipfile
import zlib


def emit(kind, **values):
    print(json.dumps(dict(kind=kind, **values)), flush=True)


def checksum(path):
    result = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            result.update(block)
    return result.hexdigest()


root = Path("/home/operator/Ego/Process_Ego/1110_lemon")
source = Path("/home/operator/Ego/collect_data/policy_data/1110-lemon/episode_20261110_111920_919354_f2abf4/episode.hdf5")
receipt = json.loads((root / "intake/ready_manifest.json").read_text())["episodes"][source.parent.name]
emit("identity", pid=os.getpid(), source=str(source), receipt=receipt, zlib=zlib.ZLIB_RUNTIME_VERSION)
for attempt in range(5):
    before = source.stat()
    started = time.monotonic()
    value = checksum(source)
    after = source.stat()
    emit("source_sha256", attempt=attempt, sha256=value, size=after.st_size,
         metadata_unchanged=(before.st_size == after.st_size and before.st_mtime_ns == after.st_mtime_ns),
         mtime_ns=after.st_mtime_ns, seconds=time.monotonic() - started)

processing = root / "repo/our_data/1110_lemon_processed/processing"
archives = list(processing.glob("shard_*/episodes/*/converted/*/frames/000000.npz"))[:8]
for archive in archives:
    blob = archive.read_bytes()
    for attempt in range(3):
        try:
            with zipfile.ZipFile(io.BytesIO(blob)) as handle:
                bad = handle.testzip()
            error = None
        except Exception as exception:
            bad, error = None, repr(exception)
        emit("saved_npz_repeat", archive=str(archive), attempt=attempt,
             bytes_sha256=hashlib.sha256(blob).hexdigest(), first_bad=bad, error=error)

block = os.urandom(16 * 1024 * 1024)
expected = hashlib.sha256(block).hexdigest()
emit("memory_initial", bytes=len(block), sha256=expected)
for attempt in range(20):
    current = hashlib.sha256(block).hexdigest()
    compressed = zlib.compress(block, 1)
    try:
        decoded = zlib.decompress(compressed)
        observed = hashlib.sha256(decoded).hexdigest()
        error = None
    except Exception as exception:
        observed, error = None, repr(exception)
    emit("memory_zlib", attempt=attempt, input_sha256=current, input_unchanged=current == expected,
         roundtrip_sha256=observed, exact=observed == expected,
         compressed_sha256=hashlib.sha256(compressed).hexdigest(), error=error)
