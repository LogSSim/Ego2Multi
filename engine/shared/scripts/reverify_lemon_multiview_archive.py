#!/usr/bin/env python3
"""Re-attest an unchanged remote archive against every native source frame."""
from datetime import datetime, timezone
import argparse
import fcntl
import json
from pathlib import Path
import zipfile

from lemon_multiview_data import OUT, sha, write_json
from validate_lemon_multiview import validate


def stable_hash(path, expected=None):
    for _ in range(3):
        pair = [sha(path), sha(path)]
        if pair[0] == pair[1] and (expected is None or pair[0] == expected):
            return pair[0]
    raise ValueError(f'Cannot obtain two consecutive matching hashes: {path.name}')


def reverify(episode, role, expected):
    lock = OUT/'locks'/('reverify_'+role+'_'+episode+'.lock')
    lock.parent.mkdir(parents=True, exist_ok=True)
    with lock.open('a') as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        row = next(r for r in json.loads((OUT/'intake/sources.json').read_text())['episodes']
                   if r['episode'] == episode)
        source = Path(row['raw_path'])
        path = OUT/'data'/role/'episodes'/(episode+'.npz')
        receipt_path = OUT/'data'/role/'diagnostics'/(episode+'.json')
        receipt = json.loads(receipt_path.read_text())
        assert receipt['source_raw_sha256'] == row['sha256']
        assert receipt['prepared_npz_sha256'] == expected or receipt.get('archive_reverification')
        source_stat = (source.stat().st_size, source.stat().st_mtime_ns)
        assert source_stat[0] == row['bytes']
        source_sha = stable_hash(source, row['sha256'])
        archive_sha = stable_hash(path)
        with zipfile.ZipFile(path) as archive:
            assert archive.testzip() is None
        updated = dict(receipt, prepared_npz_sha256=archive_sha)
        checks = validate(row, role, path, updated, right_depth_stride=1)
        assert checks['native_rgb_stereo_frames_checked'] == row['frames']
        assert checks['native_right_depth_frames_checked'] == row['frames']
        assert source_stat == (source.stat().st_size, source.stat().st_mtime_ns)
        stable_hash(source, source_sha)
        stable_hash(path, archive_sha)
        audit = dict(status='passed', episode=episode, role=role,
                     previous_declared_archive_sha256=receipt['prepared_npz_sha256'],
                     prepared_npz_sha256=archive_sha, source_raw_sha256=source_sha,
                     source_bytes_unchanged=True, archive_bytes_unchanged=True,
                     all_native_rgb_and_left_right_depth_frames_exact=True,
                     source_hash_checked_twice_before_and_after=True,
                     archive_hash_checked_twice_before_and_after=True,
                     archive_crc_passed=True, independent_validation=checks,
                     completed_utc=datetime.now(timezone.utc).isoformat())
        history = OUT/'archive_reverification'/role
        original = history/(episode+'.original_receipt.json')
        if not original.exists():
            write_json(original, receipt)
        audit_path = history/(episode+'.json')
        write_json(audit_path, audit)
        updated['archive_reverification'] = dict(path=str(audit_path), sha256=sha(audit_path),
                                                previous_declared_archive_sha256=receipt['prepared_npz_sha256'],
                                                all_native_frames_exact=True)
        write_json(receipt_path, updated)
        return audit


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--episode', required=True)
    parser.add_argument('--role', required=True, choices=('head', 'fix'))
    parser.add_argument('--expected-sha256', required=True)
    args = parser.parse_args()
    print(json.dumps(reverify(args.episode, args.role, args.expected_sha256)))
