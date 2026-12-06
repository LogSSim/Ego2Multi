"""Verify downloaded episode bytes before admitting them to batch processing."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import time


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False) + '\n')
    temporary.replace(path)


def snapshot(directory, files):
    values = []
    for item in files:
        path = directory / item['file']
        stat = path.stat()
        if not path.is_file() or stat.st_size != item['bytes']:
            return None
        values.append(dict(file=item['file'], bytes=stat.st_size, mtime_ns=stat.st_mtime_ns,
                           ctime_ns=stat.st_ctime_ns, device=stat.st_dev, inode=stat.st_ino))
    return values


def verify(source_manifest, root, receipt):
    expected = json.loads(source_manifest.read_text())
    state = json.loads(receipt.read_text()) if receipt.exists() else dict(episodes={})
    for name, episode in expected['episodes'].items():
        directory = root / name
        previous = state['episodes'].get(name, {})
        if previous.get('status') == 'passed':
            continue
        files = episode['files']
        identity = hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest()
        try:
            before = snapshot(directory, files)
        except OSError:
            continue
        if before is None:
            continue
        if (previous.get('status') == 'mismatch' and previous.get('manifest_sha256') == identity
                and previous.get('snapshot') == before):
            continue
        result = dict(manifest_sha256=identity, snapshot=before, checked_unix_s=time.time())
        try:
            mismatches = []
            for item in files:
                actual = digest(directory / item['file'])
                if actual != item['sha256']:
                    mismatches.append(dict(file=item['file'], expected_sha256=item['sha256'],
                                           actual_sha256=actual))
            if snapshot(directory, files) != before:
                result.update(status='changing', error='Downloaded files changed during hashing')
            elif mismatches:
                result.update(status='mismatch', mismatches=mismatches)
            else:
                hdf = next(item for item in files if item['file'] == 'episode.hdf5')
                result.update(status='passed', sha256=hdf['sha256'], bytes=hdf['bytes'],
                              files_verified=len(files))
        except (OSError, ValueError, StopIteration) as error:
            result.update(status='error', error=repr(error))
        state['episodes'][name] = result
        save(receipt, state)
        passed = sum(row.get('status') == 'passed' for key, row in state['episodes'].items()
                     if key in expected['episodes'])
        print(f'Verification {result["status"]} ({passed}/{len(expected["episodes"])} passed): {name}', flush=True)
    return all(state['episodes'].get(name, {}).get('status') == 'passed' for name in expected['episodes'])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-manifest', type=Path, required=True)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--receipt', type=Path, required=True)
    parser.add_argument('--watch', action='store_true')
    args = parser.parse_args()
    while True:
        if args.source_manifest.exists() and args.source_manifest.stat().st_size:
            if verify(args.source_manifest, args.root, args.receipt):
                break
        if not args.watch:
            break
        time.sleep(20)


if __name__ == '__main__':
    main()
