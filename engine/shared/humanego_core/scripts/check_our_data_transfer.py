#!/usr/bin/env python3
"""Read-only capture/transfer audit; uses only the Python standard library.

`scan ROOT` emits a SHA256 source inventory plus capture/NPZ-header checks.
`verify ROOT MANIFEST` hashes the local tree against that source inventory.
The scan implementation can be sent to a remote `python3 -` through SSH stdin.
"""
from __future__ import annotations

import argparse
import ast
import collections
import concurrent.futures
import datetime
import hashlib
import json
import math
import re
import struct
import sys
import time
import zipfile
from pathlib import Path


EXPECTED = {
    'realsense_rgb.npy': ((480, 640, 3), '|u1'),
    'realsense_depth_raw.npy': ((480, 640), '<u2'),
    'zed_left_rgb.npy': ((720, 1280, 3), '|u1'),
    'zed_right_rgb.npy': ((720, 1280, 3), '|u1'),
    'zed_depth_m.npy': ((720, 1280), '<f4'),
}


def utc_now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def stats(values):
    values = sorted(values)
    if not values:
        return {'count': 0}
    return {'count': len(values), 'min': values[0], 'median': values[len(values) // 2],
            'max': values[-1], 'mean': sum(values) / len(values)}


def npy_schema(stream):
    magic = stream.read(8)
    if magic[:6] != b'\x93NUMPY':
        raise ValueError('Invalid NPY magic')
    major = magic[6]
    if major == 1:
        n = struct.unpack('<H', stream.read(2))[0]
        prefix = 10
    elif major in (2, 3):
        n = struct.unpack('<I', stream.read(4))[0]
        prefix = 12
    else:
        raise ValueError(f'Unsupported NPY version {tuple(magic[6:])}')
    if n > 65536:
        raise ValueError('Unexpected large NPY header')
    header = ast.literal_eval(stream.read(n).decode('utf-8' if major == 3 else 'latin1').strip())
    shape, descr = tuple(header['shape']), header['descr']
    match = re.fullmatch(r'[<>=|]([uifb])(\d+)', descr)
    if not match:
        raise ValueError(f'Unexpected dtype {descr}')
    size = math.prod(shape) * int(match.group(2)) + prefix + n
    return {'shape': list(shape), 'dtype': descr, 'fortran_order': header['fortran_order'],
            'expected_npy_bytes': size}


def npz_check(path):
    schema = {}
    with zipfile.ZipFile(path) as archive:
        infos = archive.infolist()
        names = [entry.filename for entry in infos]
        if len(names) != len(set(names)) or set(names) != set(EXPECTED):
            raise ValueError(f'Unexpected NPZ member set: {names}')
        for entry in infos:
            with archive.open(entry) as stream:
                item = npy_schema(stream)
            expected_shape, expected_dtype = EXPECTED[entry.filename]
            if tuple(item['shape']) != expected_shape or item['dtype'] != expected_dtype:
                raise ValueError(f'Unexpected {entry.filename} schema {item}')
            if item['fortran_order'] or item['expected_npy_bytes'] != entry.file_size:
                raise ValueError(f'Unexpected {entry.filename} storage size/layout')
            item['zip_compression'] = entry.compress_type
            item['npy_bytes'] = entry.file_size
            schema[entry.filename] = item
    return schema


def episode_check(root, path):
    metadata = json.loads((path / 'metadata.json').read_text())
    records = [json.loads(line) for line in (path / 'frames.jsonl').read_text().splitlines() if line.strip()]
    files = sorted((path / 'frames').glob('*.npz'))
    errors, warnings = [], []
    n = len(records)
    if metadata.get('saved_pairs') != n or n != len(files):
        errors.append('metadata saved_pairs / JSONL rows / frame files disagree')
    if [row['index'] for row in records] != list(range(n)):
        errors.append('Frame indices are not consecutive zero-based')
    if [row['file'] for row in records] != [f'frames/{i:06d}.npz' for i in range(n)]:
        errors.append('Frame file references do not match consecutive indices')
    if {path / row['file'] for row in records} != set(files):
        errors.append('Frame manifest and NPZ files disagree')
    if metadata.get('status') != 'completed' or metadata.get('error') is not None:
        warnings.append('Capture metadata not cleanly completed')
    series = {}
    for camera, fields in {
        'zed': ('host_monotonic_ns', 'host_unix_ns', 'image_timestamp_ns'),
        'realsense': ('host_monotonic_ns', 'host_unix_ns', 'color_timestamp_ms',
                      'depth_timestamp_ms', 'color_frame_number', 'depth_frame_number'),
    }.items():
        for field in fields:
            values = [row[camera][field] for row in records]
            deltas = [b - a for a, b in zip(values, values[1:])]
            good = all(delta > 0 for delta in deltas)
            series[f'{camera}.{field}'] = {'strictly_increasing': good, 'delta': stats(deltas)}
            if not good:
                errors.append(f'{camera}.{field} not strictly increasing')
    skew = [row['pair_received_skew_ms'] for row in records]
    skew_errors = [abs(row['realsense']['host_monotonic_ns'] - row['zed']['host_monotonic_ns']) / 1e6 - row['pair_received_skew_ms'] for row in records]
    if any(abs(error) > 1e-9 for error in skew_errors):
        errors.append('Pair receipt skew does not match host monotonic timestamps')
    max_skew = metadata.get('settings', {}).get('max_skew_ms')
    if max_skew is not None and any(value > max_skew for value in skew):
        errors.append('Pair receipt skew exceeds configured threshold')
    if skew and abs(max(skew) - metadata.get('max_pair_received_skew_ms', max(skew))) > 1e-9:
        errors.append('Metadata maximum skew differs from manifest')
    schema_counts = collections.Counter()
    for frame in files:
        try:
            schema = npz_check(frame)
            schema_counts[json.dumps(schema, sort_keys=True)] += 1
        except Exception as exc:
            errors.append(f'{frame.name}: {exc}')
    return {
        'episode_relative_path': str(path.relative_to(root)), 'session_id': metadata.get('session_id'),
        'metadata_saved_pairs': metadata.get('saved_pairs'), 'manifest_rows': n,
        'frame_files': len(files), 'capture_status': metadata.get('status'),
        'pair_received_skew_ms': stats(skew), 'max_skew_configured_ms': max_skew,
        'duration_zed_seconds': (records[-1]['zed']['image_timestamp_ns'] - records[0]['zed']['image_timestamp_ns']) / 1e9 if n else None,
        'timestamp_series': series, 'npz_header_schemas': [
            {'schema': json.loads(schema), 'frame_count': count} for schema, count in schema_counts.items()],
        'all_npz_headers_checked': len(files), 'errors': errors, 'warnings': warnings,
        'status': 'passed' if not errors else 'failed',
    }


def scan(root):
    started = time.monotonic()
    root = root.resolve()
    paths = sorted(path for path in root.rglob('*') if path.is_file())
    symlinks = sorted(str(path.relative_to(root)) for path in root.rglob('*') if path.is_symlink())
    inventory = []
    for i, path in enumerate(paths):
        before = path.stat()
        checksum = digest(path)
        after = path.stat()
        if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
            raise RuntimeError(f'Source mutated while hashing {path}')
        inventory.append({'path': str(path.relative_to(root)), 'bytes': before.st_size,
                          'mtime_ns': before.st_mtime_ns, 'sha256': checksum})
        if i and i % 500 == 0:
            print(f'Source hashed {i}/{len(paths)} files', file=sys.stderr, flush=True)
    episodes = [episode_check(root, path.parent) for path in sorted(root.rglob('metadata.json'))
                if (path.parent / 'frames.jsonl').is_file()]
    stable_paths = sorted(str(path.relative_to(root)) for path in root.rglob('*') if path.is_file())
    errors = []
    if stable_paths != sorted(row['path'] for row in inventory):
        errors.append('Source file list changed during scan')
    if any((root / row['path']).stat().st_size != row['bytes'] or
           (root / row['path']).stat().st_mtime_ns != row['mtime_ns'] for row in inventory):
        errors.append('Source file size/mtime changed after hashing')
    if symlinks:
        errors.append('Source contains symlinks')
    if any(episode['status'] != 'passed' for episode in episodes):
        errors.append('One or more capture structural checks failed')
    return {'schema_version': 1, 'status': 'passed' if not errors else 'failed',
            'generated_utc': utc_now(), 'root': str(root), 'hash_algorithm': 'sha256',
            'file_count': len(inventory), 'total_bytes': sum(row['bytes'] for row in inventory),
            'episode_count': len(episodes), 'frame_count': sum(ep['frame_files'] for ep in episodes),
            'files': inventory, 'episodes': episodes, 'symlinks': symlinks, 'errors': errors,
            'elapsed_seconds': time.monotonic() - started,
            'npz_validation': 'Every ZIP central directory and every NPY header/shape/dtype/storage length checked; SHA256 covers complete archives. Array values are not assessed by this transfer audit.'}


def verify(root, manifest, workers=2):
    started = time.monotonic()
    root = root.resolve()
    source = json.loads(manifest.read_text())
    expected = {row['path']: row for row in source['files']}
    actual = {str(path.relative_to(root)) for path in root.rglob('*') if path.is_file()}
    missing, extra = sorted(set(expected) - actual), sorted(actual - set(expected))
    def check(item):
        rel, row = item
        path = root / rel
        if not path.is_file():
            return {'path': rel, 'status': 'missing'}
        st = path.stat()
        checksum = digest(path)
        after = path.stat()
        good = st.st_size == row['bytes'] and checksum == row['sha256']
        good = good and (st.st_size, st.st_mtime_ns) == (after.st_size, after.st_mtime_ns)
        return {'path': rel, 'bytes': st.st_size, 'sha256': checksum,
                'status': 'passed' if good else 'failed'}
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as executor:
        checks = list(executor.map(check, expected.items()))
    failures = [row for row in checks if row['status'] != 'passed']
    return {'schema_version': 1,
            'status': 'passed' if source['status'] == 'passed' and not (missing or extra or failures) else 'failed',
            'generated_utc': utc_now(), 'source_root': source['root'], 'local_root': str(root),
            'source_manifest': str(manifest.resolve()), 'source_manifest_sha256': digest(manifest),
            'source_manifest_status': source['status'], 'file_count': len(expected),
            'total_bytes': source['total_bytes'], 'episode_count': source['episode_count'],
            'frame_count': source['frame_count'], 'missing': missing, 'extra': extra,
            'failures': failures, 'files': checks, 'elapsed_seconds': time.monotonic() - started,
            'all_file_bytes_checked_against_remote_sha256': not (missing or extra or failures)}


def postcheck(root, source):
    """Recheck a source snapshot's names/sizes/mtimes without rehashing it."""
    started = time.monotonic()
    root = root.resolve()
    expected = {row['path']: row for row in source['files']}
    actual = {str(path.relative_to(root)): path.stat() for path in root.rglob('*') if path.is_file()}
    missing, extra = sorted(set(expected) - set(actual)), sorted(set(actual) - set(expected))
    changed = []
    for rel in sorted(set(expected) & set(actual)):
        before, after = expected[rel], actual[rel]
        if before['bytes'] != after.st_size or before['mtime_ns'] != after.st_mtime_ns:
            changed.append(dict(path=rel, expected_bytes=before['bytes'], actual_bytes=after.st_size,
                                expected_mtime_ns=before['mtime_ns'], actual_mtime_ns=after.st_mtime_ns))
    symlinks = sorted(str(path.relative_to(root)) for path in root.rglob('*') if path.is_symlink())
    episodes = sorted(str(path.parent.relative_to(root)) for path in root.rglob('metadata.json')
                      if (path.parent / 'frames.jsonl').is_file())
    return dict(schema_version=1, status='passed' if not (missing or extra or changed or symlinks) else 'changed',
                generated_utc=utc_now(), root=str(root), expected_file_count=len(expected), actual_file_count=len(actual),
                expected_episode_count=source['episode_count'], actual_episode_count=len(episodes),
                expected_total_bytes=source['total_bytes'], actual_total_bytes=sum(st.st_size for st in actual.values()),
                missing=missing, extra=extra, changed=changed, symlinks=symlinks, episode_relative_paths=episodes,
                full_file_sha256_recomputed=False, elapsed_seconds=time.monotonic()-started,
                method='Compare every current source relative path, size and nanosecond mtime with the initial full SHA256 source inventory.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest='mode', required=True)
    scanner = subparsers.add_parser('scan')
    scanner.add_argument('root', type=Path)
    checker = subparsers.add_parser('verify')
    checker.add_argument('root', type=Path)
    checker.add_argument('manifest', type=Path)
    checker.add_argument('--workers', type=int, default=2)
    post = subparsers.add_parser('postcheck')
    post.add_argument('root', type=Path)
    post.add_argument('manifest', type=Path)
    for subparser in (scanner, checker, post):
        subparser.add_argument('--output', type=Path)
    args = parser.parse_args()
    if args.mode == 'scan':
        result = scan(args.root)
    elif args.mode == 'postcheck':
        result = postcheck(args.root, json.loads(args.manifest.read_text()))
    else:
        result = verify(args.root, args.manifest, args.workers)
    encoded = json.dumps(result, ensure_ascii=False, indent=2) + '\n'
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(encoded)
        print(json.dumps({key: result[key] for key in ('status', 'episode_count', 'frame_count', 'file_count', 'total_bytes', 'elapsed_seconds') if key in result}, ensure_ascii=False))
    else:
        print(encoded, end='')
    return 0 if result['status'] == 'passed' else 1


if __name__ == '__main__':
    raise SystemExit(main())
