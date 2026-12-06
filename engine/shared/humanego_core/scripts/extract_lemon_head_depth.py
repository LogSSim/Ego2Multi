#!/usr/bin/env python3
"""Read a trusted capture and stream only measured policy-resolution head depth."""
from __future__ import annotations

import argparse
import hashlib
import io
import json
from pathlib import Path
import sys

import cv2
import numpy as np


def resize_depth(depth, output_hw=(180, 320)):
    value = cv2.resize(np.asarray(depth, np.float32), tuple(reversed(output_hw)), interpolation=cv2.INTER_NEAREST)
    return np.where(np.isfinite(value) & (value > .05) & (value < 5.), value, 0.).astype(np.float32)


def main():
    import h5py
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--sha256', required=True)
    parser.add_argument('--frames', type=int, required=True)
    args = parser.parse_args()
    before = args.source.stat()
    with args.source.open('rb') as stream:
        observed = hashlib.file_digest(stream, 'sha256').hexdigest() if hasattr(hashlib, 'file_digest') else None
    if observed is None:
        digest = hashlib.sha256()
        with args.source.open('rb') as stream:
            for block in iter(lambda: stream.read(8 << 20), b''): digest.update(block)
        observed = digest.hexdigest()
    if observed != args.sha256:
        raise ValueError('Capture differs from the trusted source: ' + str(args.source))
    with h5py.File(args.source, 'r') as capture:
        assert int(capture.attrs['schema_version']) == 2
        assert int(capture.attrs['committed_frames']) == args.frames
        records = [json.loads(row.decode() if isinstance(row, bytes) else str(row)) for row in capture['frames']]
        depth = np.empty((args.frames, 180, 320), np.float32)
        source = capture['data/head_depth_m']
        assert source.shape == (args.frames, 720, 1280)
        for index in range(args.frames):
            depth[index] = resize_depth(source[index])
            np.testing.assert_array_equal(depth[index], resize_depth(source[index]))
    after = args.source.stat()
    assert (before.st_size,before.st_mtime_ns) == (after.st_size,after.st_mtime_ns)
    metadata = dict(source=str(args.source), source_sha256=observed, source_bytes=after.st_size,
        source_mtime_ns=after.st_mtime_ns, measured_depth_read_twice=True, interpolation='INTER_NEAREST',
        units='metres optical Z', invalid=0., output_hw=[180,320])
    buffer = io.BytesIO()
    np.savez_compressed(buffer, depth=depth, frame_index=np.asarray([row['index'] for row in records],np.int64),
        head_image_timestamp_ns=np.asarray([row['head']['image_timestamp_ns'] for row in records],np.int64),
        metadata_json=np.asarray(json.dumps(metadata)))
    sys.stdout.buffer.write(buffer.getvalue())


if __name__ == '__main__': main()
