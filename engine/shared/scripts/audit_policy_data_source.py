#!/usr/bin/env python3
"""Audit a local capture without changing it or decoding model predictions.

Hash complete file bytes, verify every NPZ member's NPY header and ZIP CRC,
validate capture frame indices/timestamps, and preserve an existing capture
manifest as provenance. Uses one process and reads each archive once from disk.
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import io
import json
import time
import zipfile
from pathlib import Path

from check_our_data_transfer import EXPECTED, npy_schema, stats, utc_now


def write_json(path, value):
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2) + '\n')
    temporary.replace(path)


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def transfer_history(out):
    """Link existing transfer/repair receipts without erasing failed history."""
    receipts = []
    for name in ('verification_first_pass.json', 'repair_hash_check.json', 'repair_results.json',
                 'verification.json', 'transfer_status.json', 'source_postcheck.json'):
        path = out / name
        if path.is_file():
            data = path.read_bytes()
            receipt = dict(path=str(path), bytes=len(data), sha256=sha256(data))
            if name != 'source_postcheck.json':
                receipt['record'] = json.loads(data)
            receipts.append(receipt)
    return receipts


def archive_check(data, required):
    schemas, crcs = {}, {}
    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        entries = archive.infolist()
        names = [entry.filename for entry in entries]
        if len(names) != len(set(names)) or set(names) != set(required):
            raise ValueError(f'Unexpected NPZ member set: {names}; expected {required}')
        for entry in entries:
            with archive.open(entry) as stream:
                item = npy_schema(stream)
                # Reading to EOF makes zipfile verify the member CRC. The NPY
                # header alone does not prove that a payload is intact.
                while stream.read(1024 * 1024):
                    pass
            expected_shape, expected_dtype = EXPECTED[entry.filename]
            if tuple(item['shape']) != expected_shape or item['dtype'] != expected_dtype:
                raise ValueError(f'Unexpected {entry.filename} schema: {item}')
            if item['fortran_order'] or item['expected_npy_bytes'] != entry.file_size:
                raise ValueError(f'Unexpected {entry.filename} storage size/layout')
            item['zip_compression'] = entry.compress_type
            item['npy_bytes'] = entry.file_size
            schemas[entry.filename] = item
            crcs[entry.filename] = f'{entry.CRC:08x}'
    return schemas, crcs


def camera_summary(episodes):
    counts = collections.Counter()
    for ep in episodes:
        metadata = ep['metadata']
        item = dict(cameras=metadata.get('cameras'), color_order=metadata.get('color_order'),
                    coordinate_system=metadata.get('coordinate_system'), pairing=metadata.get('pairing'))
        counts[json.dumps(item, sort_keys=True)] += 1
    return [dict(descriptor=json.loads(item), episode_count=count) for item, count in counts.items()]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--out-root', type=Path, required=True)
    parser.add_argument('--baseline-root', type=Path)
    args = parser.parse_args()
    started = time.monotonic()
    root, out = args.root.resolve(), args.out_root.resolve()
    out.mkdir(parents=True, exist_ok=True)
    manifest_path = out / 'source_manifest.json'
    preserved = out / 'source_manifest.capture_original.json'
    if manifest_path.is_file() and not preserved.exists():
        # This is only the provenance JSON; no raw capture bytes are copied.
        preserved.write_bytes(manifest_path.read_bytes())
    reference = json.loads(preserved.read_text()) if preserved.is_file() else None
    expected = {row['path']: row for row in reference['files']} if reference else {}
    errors, warnings = [], []
    symlinks = sorted(str(path.relative_to(root)) for path in root.rglob('*') if path.is_symlink())
    if symlinks:
        errors.append('Source contains symlinks')
    paths = sorted(path for path in root.rglob('*') if path.is_file() and not path.is_symlink())
    initial = {str(path.relative_to(root)): (path.stat().st_size, path.stat().st_mtime_ns) for path in paths}
    episodes, path_requirements = [], {}
    for metadata_path in sorted(root.rglob('metadata.json')):
        if metadata_path.is_symlink():
            continue
        directory = metadata_path.parent
        ep_errors, ep_warnings = [], []
        metadata = json.loads(metadata_path.read_text())
        rows = [json.loads(line) for line in (directory / 'frames.jsonl').read_text().splitlines() if line.strip()]
        frame_paths = sorted((directory / 'frames').glob('*.npz'))
        n = len(rows)
        if metadata.get('saved_pairs') != n or n != len(frame_paths):
            ep_errors.append('metadata saved_pairs / JSONL rows / frame files disagree')
        if [row['index'] for row in rows] != list(range(n)):
            ep_errors.append('Frame indices are not consecutive zero-based')
        if [row['file'] for row in rows] != [f'frames/{i:06d}.npz' for i in range(n)]:
            ep_errors.append('Frame references do not match consecutive indices')
        if set(directory / row['file'] for row in rows) != set(frame_paths):
            ep_errors.append('Frame manifest and NPZ file set disagree')
        if metadata.get('session_id') != directory.name:
            ep_errors.append('Session ID does not match episode directory name')
        if metadata.get('status') != 'completed' or metadata.get('error') is not None:
            ep_errors.append('Capture is not cleanly completed')
        if metadata.get('color_order') != 'RGB':
            ep_errors.append('Expected RGB color order')
        camera_names = sorted(metadata['cameras'])
        required = [name for name in EXPECTED if name.startswith('zed_') and 'zed' in camera_names
                    or name.startswith('realsense_') and 'realsense' in camera_names]
        series = {}
        camera_fields = {'zed': ('host_monotonic_ns', 'host_unix_ns', 'image_timestamp_ns'),
                         'realsense': ('host_monotonic_ns', 'host_unix_ns', 'color_timestamp_ms',
                                       'depth_timestamp_ms', 'color_frame_number', 'depth_frame_number')}
        for camera in camera_names:
            for field in camera_fields.get(camera, ()):
                try:
                    values = [row[camera][field] for row in rows]
                    deltas = [b - a for a, b in zip(values, values[1:])]
                    good = all(delta > 0 for delta in deltas)
                    series[f'{camera}.{field}'] = dict(strictly_increasing=good, delta=stats(deltas))
                    if not good:
                        ep_errors.append(f'{camera}.{field} is not strictly increasing')
                except (KeyError, TypeError) as exc:
                    ep_errors.append(f'{camera}.{field} missing/invalid: {exc}')
        zed_times = [row['zed']['image_timestamp_ns'] for row in rows]
        gap_rows = [i for i in range(1, n) if zed_times[i] - zed_times[i - 1] > 100_000_000]
        if gap_rows:
            ep_warnings.append(f'{len(gap_rows)} ZED frame gaps exceed 100 ms; break training windows there')
        episode = dict(episode_relative_path=str(directory.relative_to(root)), session_id=metadata['session_id'],
                       saved_pairs=metadata.get('saved_pairs'), metadata_saved_pairs=metadata.get('saved_pairs'),
                       manifest_rows=n, frame_files=len(frame_paths), capture_status=metadata.get('status'),
                       metadata=metadata, timestamp_series=series, gap_gt_100ms_rows=gap_rows,
                       duration_zed_seconds=(zed_times[-1] - zed_times[0]) / 1e9 if n else None,
                       required_npz_members=required, npz_headers_checked=0, npz_crc_checked=0,
                       npz_members_crc_checked=0, schemas=collections.Counter(), errors=ep_errors, warnings=ep_warnings)
        episodes.append(episode)
        for path in frame_paths:
            path_requirements[str(path.relative_to(root))] = episode
    print(json.dumps(dict(stage='inventory', episodes=len(episodes), frames=sum(ep['frame_files'] for ep in episodes),
                          files=len(paths), bytes=sum(size for size, _ in initial.values()))), flush=True)
    inventory, reference_mismatches, archive_failures = [], [], []
    for index, path in enumerate(paths, 1):
        rel = str(path.relative_to(root))
        data = path.read_bytes()
        checksum = sha256(data)
        before_size, before_mtime = initial[rel]
        after = path.stat()
        if (before_size, before_mtime) != (after.st_size, after.st_mtime_ns):
            errors.append(f'Source changed while reading: {rel}')
        item = dict(path=rel, bytes=len(data), mtime_ns=before_mtime, sha256=checksum)
        if rel in expected:
            prior = expected[rel]
            if len(data) != prior.get('bytes', prior.get('size')) or checksum != prior['sha256']:
                reference_mismatches.append(rel)
        if rel in path_requirements:
            ep = path_requirements[rel]
            try:
                schema, crcs = archive_check(data, ep['required_npz_members'])
                ep['schemas'][json.dumps(schema, sort_keys=True)] += 1
                ep['npz_headers_checked'] += 1
                ep['npz_crc_checked'] += 1
                ep['npz_members_crc_checked'] += len(crcs)
                item['npz_member_crc32'] = crcs
            except Exception as exc:
                failure = dict(path=rel, error=repr(exc))
                archive_failures.append(failure)
                ep['errors'].append(f'{path.name}: {exc}')
        inventory.append(item)
        if index % 100 == 0:
            print(json.dumps(dict(stage='hash_crc', files=index, total=len(paths), elapsed_seconds=round(time.monotonic()-started, 1))), flush=True)
    current = {str(path.relative_to(root)): (path.stat().st_size, path.stat().st_mtime_ns)
               for path in root.rglob('*') if path.is_file() and not path.is_symlink()}
    changed = sorted(set(initial) ^ set(current)) + [rel for rel in initial.keys() & current.keys() if initial[rel] != current[rel]]
    if changed:
        errors.append('Source names, sizes or modification times changed during audit')
    missing_reference = sorted(set(expected) - set(initial))
    extra_reference = sorted(set(initial) - set(expected)) if reference else []
    if reference and (missing_reference or extra_reference or reference_mismatches):
        errors.append('Local bytes do not match the preserved capture manifest')
    for ep in episodes:
        ep['npz_header_schemas'] = [dict(schema=json.loads(schema), frame_count=count) for schema, count in ep.pop('schemas').items()]
        ep['status'] = 'passed' if not ep['errors'] else 'failed'
    if any(ep['status'] != 'passed' for ep in episodes):
        errors.append('One or more episode checks failed')
    baseline = []
    if args.baseline_root:
        baseline = [dict(metadata=json.loads(path.read_text())) for path in sorted(args.baseline_root.rglob('metadata.json'))]
    cameras = camera_summary(episodes)
    baseline_cameras = camera_summary(baseline)
    new_serials = sorted({str(ep['metadata']['cameras']['zed']['serial']) for ep in episodes})
    old_serials = sorted({str(ep['metadata']['cameras']['zed']['serial']) for ep in baseline})
    if baseline and new_serials != old_serials:
        warnings.append('ZED serial differs from baseline: do not reuse its camera-to-robot extrinsic without a matching calibration')
    manifest_episodes = [{key: value for key, value in ep.items() if key != 'metadata'} for ep in episodes]
    provenance = dict(path=str(preserved) if reference else None, sha256=sha256(preserved.read_bytes()) if reference else None,
                      source_host=reference.get('source_host') if reference else None,
                      source_path=reference.get('source_path') if reference else None,
                      captured_at=reference.get('captured_at') if reference else None,
                      status='passed' if reference and not (missing_reference or extra_reference or reference_mismatches) else 'not_provided' if not reference else 'failed',
                      missing=missing_reference, extra=extra_reference, byte_or_sha_mismatches=reference_mismatches)
    provenance['local_transfer_receipts'] = transfer_history(out)
    status = 'passed' if not errors else 'failed'
    manifest = dict(schema_version=2, status=status, generated_utc=utc_now(), root=str(root), hash_algorithm='sha256',
                    file_count=len(inventory), total_bytes=sum(row['bytes'] for row in inventory),
                    episode_count=len(episodes), frame_count=sum(ep['frame_files'] for ep in episodes),
                    files=inventory, episodes=manifest_episodes, symlinks=symlinks, errors=errors, warnings=warnings,
                    source_provenance=provenance, elapsed_seconds=time.monotonic()-started,
                    npz_validation='Complete archive SHA256, every ZIP member CRC read to EOF, every NPY shape/dtype/layout/storage size. Numeric array values are not assessed.')
    write_json(manifest_path, manifest)
    audit = dict(schema_version=1, status=status, generated_utc=utc_now(), raw_root=str(root),
                 source_manifest=str(manifest_path), source_manifest_sha256=sha256(manifest_path.read_bytes()),
                 episode_count=manifest['episode_count'], frame_count=manifest['frame_count'],
                 file_count=manifest['file_count'], total_bytes=manifest['total_bytes'],
                 all_files_sha256_checked=len(inventory), all_frames_npz_headers_checked=sum(ep['npz_headers_checked'] for ep in episodes),
                 all_frames_npz_crc_checked=sum(ep['npz_crc_checked'] for ep in episodes),
                 all_npz_members_crc_checked=sum(ep['npz_members_crc_checked'] for ep in episodes),
                 archive_failures=archive_failures, source_provenance=provenance, source_changes=changed,
                 camera_inventory=cameras, baseline_camera_inventory=baseline_cameras,
                 zed_serials=new_serials, baseline_zed_serials=old_serials,
                 camera_to_robot_extrinsics_verified=False,
                 extrinsic_note='Camera serial or intrinsic agreement cannot establish camera-to-robot extrinsic validity. This audit does not apply an extrinsic.',
                 episodes=manifest_episodes, errors=errors, warnings=warnings, elapsed_seconds=time.monotonic()-started)
    write_json(out / 'source_audit.json', audit)
    print(json.dumps({key: value for key, value in audit.items() if key not in ('episodes', 'camera_inventory', 'baseline_camera_inventory')}, indent=2), flush=True)
    if errors:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
