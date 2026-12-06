#!/usr/bin/env python3
"""Parallel, resumable raw transfer with pinned source hashes and no GPU work."""
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import threading
import time

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'our_data/1111_lemon_stereo'
LOCK = threading.RLock()


def now():
    return datetime.now(timezone.utc).isoformat()


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + '.partial')
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')
    tmp.replace(path)


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(16 << 20), b''):
            h.update(block)
    return h.hexdigest()


def run():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--control-socket', default='/tmp/humanego1111-deploy-control.sock')
    args = parser.parse_args()
    handle = (OUT / 'transfer.lock').open('a')
    fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
    source = json.loads((OUT / 'intake/sources.json').read_text())
    report = dict(status='running', pid=os.getpid(), workers=args.workers,
                  started_utc=now(), episodes={}, failed=[])

    def update(name, **data):
        with LOCK:
            report['episodes'].setdefault(name, {}).update(data, updated_utc=now())
            report['verified'] = sum(v.get('status') == 'verified' for v in report['episodes'].values())
            report['updated_utc'] = now()
            write(OUT / 'transfer_status.json', report)

    def process(row):
        name = row['episode']
        destination = Path(row['raw_path'])
        receipt = OUT / 'intake/verified_sources' / (name + '.json')
        if receipt.exists():
            old = json.loads(receipt.read_text())
            if (old.get('sha256') == row['sha256'] and destination.is_file()
                    and destination.stat().st_size == row['bytes']
                    and destination.stat().st_mtime_ns == old.get('mtime_ns')):
                update(name, status='verified', source=str(destination), reused=True)
                return old
        started = time.monotonic()
        for attempt in range(1, 4):
            if not destination.exists() or destination.stat().st_size != row['bytes']:
                if shutil.disk_usage(OUT).free < row['bytes'] + (15 << 30):
                    raise RuntimeError('Insufficient disk space for ' + name)
                destination.parent.mkdir(parents=True, exist_ok=True)
                ssh = ['ssh', '-S', args.control_socket, '-o', 'BatchMode=yes',
                       '-o', 'ConnectTimeout=12', '-o', 'ServerAliveInterval=15',
                       '-o', 'ServerAliveCountMax=3']
                cmd = ['rsync', '-az', '--compress-choice=zstd', '--compress-level=3',
                       '--partial', '--timeout=120', '--stats', '-e', shlex.join(ssh),
                       source['source_host'] + ':' + row['remote_path'], str(destination)]
                update(name, status='transferring', attempt=attempt, source=str(destination))
                log = OUT / 'logs/transfer' / (name + '.log')
                log.parent.mkdir(parents=True, exist_ok=True)
                with log.open('a') as f:
                    f.write(json.dumps(dict(time=now(), command=cmd)) + '\n'); f.flush()
                    completed = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, cwd=ROOT)
                if completed.returncode:
                    if attempt == 3:
                        raise RuntimeError('rsync failed; see ' + str(log))
                    time.sleep(2)
                    continue
            update(name, status='verifying_sha256', attempt=attempt)
            observed = [digest(destination), digest(destination)]
            if observed == [row['sha256']] * 2 and destination.stat().st_size == row['bytes']:
                data = dict(row, status='verified', observed_sha256=observed,
                            completed_utc=now(), elapsed_s=time.monotonic() - started,
                            mtime_ns=destination.stat().st_mtime_ns)
                write(receipt, data)
                update(name, status='verified', elapsed_s=data['elapsed_s'], source=str(destination))
                print(json.dumps(dict(episode=name, status='verified', seconds=round(data['elapsed_s'], 2))), flush=True)
                return data
            # Never overwrite previously retained input when its identity differs.
            if row['raw_size_verified']:
                update(name, status='retrying_existing_source_hash', observed_sha256=observed)
                if attempt == 3:
                    raise RuntimeError('Existing raw failed bounded repeated SHA256 checks: ' + name)
                continue
            failed = destination.with_name(f'episode.failed_attempt_{attempt}.hdf5')
            destination.replace(failed)
            update(name, status='retrying_hash_mismatch', observed_sha256=observed, retained_bad_file=str(failed))
        raise RuntimeError('Source failed bounded SHA256 verification: ' + name)

    rows = sorted(source['episodes'], key=lambda r: (not r['raw_size_verified'], r['bytes']))
    write(OUT / 'transfer_status.json', report)
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        pending = {pool.submit(process, row): row['episode'] for row in rows}
        for future in as_completed(pending):
            try:
                future.result()
            except Exception as error:
                update(pending[future], status='failed', error=repr(error))
                with LOCK:
                    report['failed'].append(dict(episode=pending[future], error=repr(error)))
                    write(OUT / 'transfer_status.json', report)
                print(json.dumps(report['failed'][-1]), flush=True)
    report.update(status='complete' if not report['failed'] else 'partial', completed_utc=now())
    write(OUT / 'transfer_status.json', report)
    assert report['status'] == 'complete'


if __name__ == '__main__':
    run()
