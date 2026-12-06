#!/usr/bin/env python3
import argparse
import hashlib
import io
import json
import os
from pathlib import Path
import zipfile

parser = argparse.ArgumentParser()
parser.add_argument("--fixture", type=Path, required=True)
parser.add_argument("--label", required=True)
parser.add_argument("--numpy", action="store_true")
parser.add_argument("--loops", type=int, default=40)
args = parser.parse_args()
blob = args.fixture.read_bytes()
allowed = os.sched_getaffinity(0)
for core in [None, 0, 8, 16, 24]:
    os.sched_setaffinity(0, allowed if core is None else {core})
    failures = []
    hashes = set()
    for attempt in range(args.loops):
        try:
            checksum = hashlib.sha256()
            if args.numpy:
                import numpy as np
                with np.load(io.BytesIO(blob), allow_pickle=False) as archive:
                    for name in archive.files:
                        checksum.update(archive[name].tobytes())
            else:
                with zipfile.ZipFile(io.BytesIO(blob)) as archive:
                    for member in archive.infolist():
                        with archive.open(member) as stream:
                            for chunk in iter(lambda:stream.read(262144),b""):
                                checksum.update(chunk)
            hashes.add(checksum.hexdigest())
        except Exception as error:
            failures.append(dict(attempt=attempt,error=repr(error)))
    print(json.dumps(dict(label=args.label,core=core,loops=args.loops,failures=failures,output_hashes=sorted(hashes),
                          buffer_sha256=hashlib.sha256(blob).hexdigest())),flush=True)
