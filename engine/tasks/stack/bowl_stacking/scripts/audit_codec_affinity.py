#!/usr/bin/env python3
"""Repeated fixed-buffer decompression on a small selection of CPU cores."""
import argparse
import hashlib
import io
import json
import os
from pathlib import Path
import struct
import sys
import zipfile
import zlib

parser = argparse.ArgumentParser()
parser.add_argument("--fixture", type=Path, required=True)
parser.add_argument("--label", required=True)
parser.add_argument("--loops", type=int, default=40)
parser.add_argument("--cores", default="auto,0,8,16,24")
args = parser.parse_args()
blob = args.fixture.read_bytes()
with zipfile.ZipFile(io.BytesIO(blob)) as archive:
    members = archive.infolist()
compressed = []
for member in members:
    start = member.header_offset
    local = struct.unpack_from("<IHHHHHIIIHH", blob, start)
    offset = start + 30 + local[-2] + local[-1]
    compressed.append((member.filename, blob[offset:offset + member.compress_size], member.CRC))
allowed = os.sched_getaffinity(0)
print(json.dumps(dict(kind="environment", label=args.label, python=sys.executable, zlib=zlib.ZLIB_RUNTIME_VERSION,
                      fixture_sha256=hashlib.sha256(blob).hexdigest(), cores=sorted(allowed))), flush=True)
for core_name in args.cores.split(","):
    if core_name == "auto":
        os.sched_setaffinity(0, allowed)
    elif int(core_name) in allowed:
        os.sched_setaffinity(0, {int(core_name)})
    else:
        continue
    failures = []
    hashes = {name: set() for name, payload, crc in compressed}
    for attempt in range(args.loops):
        for name, payload, crc in compressed:
            try:
                result = zlib.decompress(payload, -15)
                output_hash = hashlib.sha256(result).hexdigest()
                hashes[name].add(output_hash)
                actual_crc = zlib.crc32(result)
                if actual_crc != crc:
                    failures.append(dict(attempt=attempt, name=name, expected_crc=crc, actual_crc=actual_crc,
                                         decoded_sha256=output_hash))
            except Exception as error:
                failures.append(dict(attempt=attempt, name=name, error=repr(error)))
    print(json.dumps(dict(kind="fixed_buffer_decompress", label=args.label, core=core_name,
                          loops=args.loops, failures=failures, output_hashes={name:sorted(values) for name,values in hashes.items()},
                          fixture_sha256_after=hashlib.sha256(blob).hexdigest())), flush=True)
