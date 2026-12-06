#!/usr/bin/env python3
"""Read-only source hashing and local receipts for the existing 1109 transfer."""
import hashlib
import json
import os
from pathlib import Path
import shlex
import subprocess
import time
from datetime import datetime, timezone

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / 'our_data/policy_data/1109_10_demos'
OUT = ROOT / 'our_data/1109_10_demos_processed/intake'
META = ROOT / 'our_data/policy_data/1109_10_demos_inventory.json'
SOURCE = '/home/operator/Ego/collect_data/policy_data/1109_10_demos'
EXPECTED = ('episode.hdf5', 'fix_left_rgb.mp4', 'fix_right_rgb.mp4',
            'head_left_rgb.mp4', 'head_right_rgb.mp4')


def now():
    return datetime.now(timezone.utc).isoformat()


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f'.{os.getpid()}.tmp')
    tmp.write_text(json.dumps(value, indent=2) + '\n')
    tmp.replace(path)


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(8 << 20), b''):
            h.update(block)
    return h.hexdigest()


def fetch_checksums():
    remote_code = '''import hashlib,json,pathlib,sys
root=pathlib.Path(sys.argv[1])
names=("episode.hdf5","fix_left_rgb.mp4","fix_right_rgb.mp4","head_left_rgb.mp4","head_right_rgb.mp4")
paths=sorted(p/n for p in root.iterdir() if p.is_dir() for n in names)
items=[]
for p in paths:
 s=p.stat()
 items.append(dict(path=str(p.relative_to(root)),bytes=s.st_size,mtime_ns=s.st_mtime_ns))
print(json.dumps(dict(kind="inventory",files=items)),flush=True)
for p,item in zip(paths,items):
 h=hashlib.sha256()
 with p.open("rb") as stream:
  for b in iter(lambda: stream.read(8<<20),b""): h.update(b)
 after=p.stat()
 if after.st_size!=item["bytes"] or after.st_mtime_ns!=item["mtime_ns"]: raise RuntimeError("Source changed during hash: "+str(p))
 print(json.dumps(dict(kind="checksum",**item,sha256=h.hexdigest())),flush=True)
'''
    env = dict(os.environ, DISPLAY=':99', SSH_ASKPASS='/tmp/askpass_humanego.sh',
               SSH_ASKPASS_REQUIRE='force')
    command = ['ssh', '-o', 'ConnectTimeout=12', 'operator@example.invalid',
               'python3 - ' + shlex.quote(SOURCE)]
    metadata = json.loads(META.read_text())
    frames = {r['id']: r['frames'] for r in metadata['episodes']}
    manifest = dict(source_host='example.invalid', source_root=SOURCE,
                    created_utc=now(), status='hashing', files=[])
    with (OUT / 'remote_checksum_stderr.log').open('a') as errors:
        proc = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                stderr=errors, text=True, env=env, start_new_session=True)
        proc.stdin.write(remote_code)
        proc.stdin.close()
        by_path = {}
        for line in proc.stdout:
            row = json.loads(line)
            if row['kind'] == 'inventory':
                manifest['files'] = row['files']
                by_path = {x['path']: x for x in manifest['files']}
                if len(by_path) != 50:
                    raise ValueError(f'Expected 50 source files, found {len(by_path)}')
                episodes = []
                for name in sorted(frames):
                    source = by_path[name + '/episode.hdf5']
                    episodes.append(dict(episode=name, bytes=source['bytes'],
                                         committed_frames=frames[name]))
                write(OUT / 'inventory.json', dict(source_root=SOURCE,
                      episodes=episodes, total_frames=sum(frames.values())))
            else:
                by_path[row['path']].update(sha256=row['sha256'])
                print('remote hashed', row['path'], flush=True)
            write(OUT / 'remote_checksums.json', manifest)
        code = proc.wait()
    if code or any('sha256' not in r for r in manifest['files']):
        raise RuntimeError(f'Remote checksum pass failed, SSH exit {code}')
    manifest.update(status='complete', completed_utc=now())
    write(OUT / 'remote_checksums.json', manifest)
    return manifest


def verify(manifest):
    by_episode = {}
    for item in manifest['files']:
        episode, filename = item['path'].split('/')
        by_episode.setdefault(episode, {})[filename] = item
    verified, failures = {}, {}
    while True:
        for episode, files in by_episode.items():
            directory = RAW / episode
            signatures = {}
            ready = True
            for filename, record in files.items():
                path = directory / filename
                if not path.is_file() or path.stat().st_size != record['bytes']:
                    ready = False
                    break
                stat = path.stat()
                signatures[filename] = [stat.st_size, stat.st_mtime_ns]
            if not ready or verified.get(episode) == signatures:
                continue
            if failures.get(episode, {}).get('signatures') == signatures:
                continue
            print('local verifying', episode, flush=True)
            actual = {}
            ok = True
            for filename, expected in files.items():
                path = directory / filename
                sha = digest(path)
                stat = path.stat()
                actual[filename] = dict(sha256=sha, bytes=stat.st_size,
                                        mtime_ns=stat.st_mtime_ns)
                if ([stat.st_size, stat.st_mtime_ns] != signatures[filename]
                        or sha != expected['sha256']):
                    ok = False
            if ok:
                hdf = actual['episode.hdf5']
                receipt = dict(status='passed', episode=episode,
                    sha256=hdf['sha256'], bytes=hdf['bytes'], files=actual,
                    source_root=SOURCE, verified_utc=now(),
                    remote_checksums=str(OUT / 'remote_checksums.json'))
                write(directory / '.transfer_verified.json', receipt)
                verified[episode] = signatures
                failures.pop(episode, None)
                print('verified', episode, flush=True)
            else:
                failures[episode] = dict(signatures=signatures, files=actual)
                print('hash mismatch or file changed', episode, flush=True)
        pending = sorted(set(by_episode) - set(verified))
        write(OUT / 'transfer_progress.json', dict(updated_utc=now(),
            status='complete' if not pending else 'waiting_for_transfers',
            verified_episodes=sorted(verified), pending_episodes=pending,
            failures=failures, total_episodes=len(by_episode)))
        if not pending:
            print('All 10 episodes and 50 files verified', flush=True)
            return
        time.sleep(30)


if __name__ == '__main__':
    OUT.mkdir(parents=True, exist_ok=True)
    manifest_path = OUT / 'remote_checksums.json'
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
    if manifest.get('status') != 'complete':
        manifest = fetch_checksums()
    verify(manifest)
