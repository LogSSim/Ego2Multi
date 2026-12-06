"""Resume disjoint capture copies and repair only independently rejected files."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import shlex
import signal
import socket as socketlib
import subprocess
import time


def read(path, default=None):
    return json.loads(path.read_text()) if path.exists() else default


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f'.{os.getpid()}.tmp')
    temporary.write_text(json.dumps(value, indent=2) + '\n')
    temporary.replace(path)


def local_signature(root, files):
    result = []
    try:
        for item in files:
            path = root / item['file']
            stat = path.stat()
            if not path.is_file() or stat.st_size != item['bytes']:
                return None
            result.append(dict(file=item['file'], bytes=stat.st_size, mtime_ns=stat.st_mtime_ns,
                               ctime_ns=stat.st_ctime_ns, device=stat.st_dev, inode=stat.st_ino))
    except OSError:
        return None
    return result


def plan_shard(names, manifest, receipts, root):
    files, checksum = [], False
    for name in names:
        episode = manifest[name]
        receipt = receipts.get(name, {})
        if receipt.get('status') == 'passed':
            continue
        snapshot = local_signature(root / name, episode['files'])
        rejected = set()
        if receipt.get('status') == 'mismatch' and receipt.get('snapshot') == snapshot:
            rejected = {item['file'] for item in receipt.get('mismatches', [])}
        for item in episode['files']:
            path = root / name / item['file']
            try:
                stat = path.stat()
                present = path.is_file() and stat.st_size == item['bytes']
                copied = present and stat.st_mtime_ns == item['mtime_ns']
            except OSError:
                present = False
                copied = False
            if item['file'] in rejected:
                checksum = True
                files.append(name + '/' + item['file'])
            elif not present or (not copied and receipt.get('status') != 'mismatch'):
                files.append(name + '/' + item['file'])
    return dict(files=files, checksum=checksum)


def complete(manifest, receipts):
    return all(receipts.get(name, {}).get('status') == 'passed' for name in manifest)


def validate_manifest(manifest):
    for name, episode in manifest.items():
        if Path(name).name != name or name in ('', '.', '..') or '\\' in name or '\n' in name:
            raise ValueError('Unsafe episode name')
        for item in episode['files']:
            path = PurePosixPath(item['file'])
            if path.is_absolute() or '..' in path.parts or '\\' in item['file'] or '\n' in item['file']:
                raise ValueError('Unsafe capture filename')
    if not manifest:
        raise ValueError('Empty source manifest')


def load_shards(intake, count, manifest):
    shards = []
    for index in range(count):
        path = intake / f'transfer_shard_{index}.txt'
        names = [line.rstrip('/') for line in path.read_text().splitlines() if line]
        shards.append(names)
    flattened = [name for shard in shards for name in shard]
    if len(flattened) != len(set(flattened)) or set(flattened) != set(manifest):
        raise ValueError('Shard files must partition the source episodes exactly')
    return shards


def external_shards(intake, count, proc_root=Path('/proc')):
    originals = {(intake / f'transfer_shard_{index}.txt').resolve(): index for index in range(count)}
    managed = {(intake / f'supervisor_shard_{index}.txt').resolve(): index for index in range(count)}
    expected = originals | managed
    active = set()
    for proc in proc_root.iterdir():
        if not proc.name.isdigit():
            continue
        try:
            parts = [os.fsdecode(part) for part in (proc / 'cmdline').read_bytes().split(b'\0') if part]
            if not parts or Path(parts[0]).name != 'rsync':
                continue
            cwd = (proc / 'cwd').resolve()
            for argument in parts:
                if argument.startswith('--files-from='):
                    path = Path(argument.split('=', 1)[1])
                    candidates = ({path.resolve()} if path.is_absolute() else
                                  {(parent / path).resolve() for parent in (cwd, *cwd.parents)})
                    active.update(expected[candidate] for candidate in candidates if candidate in expected)
        except (OSError, ValueError):
            continue
    return active


def remote_available(host, port, timeout=3.):
    hostname = host.rsplit('@', 1)[-1].removeprefix('[').removesuffix(']')
    try:
        with socketlib.create_connection((hostname, port), timeout=timeout):
            return True
    except OSError:
        return False


def live_sockets(sockets, host, port=22):
    available = []
    for socket in sockets:
        try:
            if subprocess.run(['ssh', '-S', str(socket), '-p', str(port), '-o', 'BatchMode=yes',
                               '-o', 'ProxyCommand=false',
                               '-o', 'StrictHostKeyChecking=yes', '-o', 'ConnectTimeout=3',
                               '-o', 'ServerAliveInterval=3', '-o', 'ServerAliveCountMax=2', host, 'true'],
                              stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                              timeout=8).returncode == 0:
                available.append(socket)
        except (OSError, subprocess.TimeoutExpired):
            continue
    return available


def command(args, index, socket, plan, attempt):
    ssh = shlex.join(['ssh', '-S', str(socket), '-p', str(getattr(args, 'port', 22)),
                      '-o', 'BatchMode=yes', '-o', 'ProxyCommand=false',
                      '-o', 'StrictHostKeyChecking=yes', '-o', 'ConnectTimeout=12',
                      '-o', 'ServerAliveInterval=30', '-o', 'ServerAliveCountMax=3'])
    result = ['rsync', '-azr', '--protect-args', '--modify-window=-1', '--compress-choice=zstd',
              '--compress-level=3', '--partial', '--timeout=180', '--info=progress2', '--stats',
              '--backup', '--backup-dir=' + str(args.intake / 'quarantine' / f'shard_{index}_attempt_{attempt}_{time.time_ns()}'),
              '--files-from=' + str(args.intake / f'supervisor_shard_{index}.txt'), '-e', ssh]
    if plan['checksum']:
        result.extend(['--checksum', '--no-whole-file'])
    result.extend([args.host + ':' + args.remote_root.rstrip('/') + '/', str(args.root) + '/'])
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-manifest', type=Path, required=True)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--receipt', type=Path, required=True)
    parser.add_argument('--intake', type=Path, required=True)
    parser.add_argument('--host', required=True)
    parser.add_argument('--port', type=int, default=22)
    parser.add_argument('--remote-root', required=True)
    parser.add_argument('--socket', action='append', type=Path, required=True)
    parser.add_argument('--shards', type=int, default=8)
    parser.add_argument('--max-attempts', type=int, default=6)
    parser.add_argument('--poll-seconds', type=float, default=20.)
    args = parser.parse_args()
    for key in ('source_manifest', 'root', 'receipt', 'intake'):
        setattr(args, key, getattr(args, key).resolve())
    if args.shards < 1 or args.max_attempts < 1 or not 0 < args.poll_seconds <= 60 or not 1 <= args.port <= 65535:
        parser.error('Invalid shard, retry or poll settings')
    if args.host.startswith('-') or any(character.isspace() for character in args.host) or not args.remote_root.startswith('/') or '\n' in args.remote_root:
        parser.error('Require an SSH host and absolute remote source root')
    manifest = read(args.source_manifest)['episodes']
    validate_manifest(manifest)
    shards = load_shards(args.intake, args.shards, manifest)
    state_path = args.intake / 'transfer_supervisor_state.json'
    state = read(state_path, dict(attempts={}, events=[]))
    children = {}
    last_attempt = {}
    signal.signal(signal.SIGTERM, lambda *_: (_ for _ in ()).throw(KeyboardInterrupt()))
    try:
        while True:
            receipts = read(args.receipt, dict(episodes={}))['episodes']
            for index, child in list(children.items()):
                result = child.poll()
                if result is not None:
                    state['events'].append(dict(shard=index, exit_code=result, ended_unix_s=time.time()))
                    print(f'Shard {index} exited {result}', flush=True)
                    del children[index]
            external = external_shards(args.intake, args.shards)
            if complete(manifest, receipts) and not children and not external:
                state.pop('error', None)
                state.update(status='passed', completed_unix_s=time.time(), verified_episodes=len(manifest))
                save(state_path, state)
                print('All source files independently SHA256 verified.', flush=True)
                return 0
            if not remote_available(args.host, args.port):
                if state.get('status') != 'waiting_network':
                    print('Remote SSH port unreachable; waiting without consuming transfer retries.', flush=True)
                state.pop('error', None)
                state.update(status='waiting_network', updated_unix_s=time.time(),
                             verified_episodes=sum(receipts.get(name, {}).get('status') == 'passed' for name in manifest),
                             total_episodes=len(manifest))
                save(state_path, state)
                time.sleep(args.poll_seconds)
                continue
            available = live_sockets(args.socket, args.host, args.port)
            for index, names in enumerate(shards):
                if index in children or index in external or time.monotonic() - last_attempt.get(index, 0) < args.poll_seconds:
                    continue
                plan = plan_shard(names, manifest, receipts, args.root)
                if not plan['files']:
                    continue
                if not available:
                    print('Awaiting an existing authenticated SSH master.', flush=True)
                    break
                identity = str(index) + ':' + hashlib.sha256(json.dumps(plan, sort_keys=True).encode()).hexdigest()
                attempt = state['attempts'].get(identity, 0) + 1
                if attempt > args.max_attempts:
                    raise RuntimeError(f'Shard {index} exceeded retries for the same file plan')
                state['attempts'][identity] = attempt
                (args.intake / f'supervisor_shard_{index}.txt').write_text('\n'.join(plan['files']) + '\n')
                log_path = args.intake / f'rsync_shard_{index}.log'
                with log_path.open('ab') as stream:
                    child = subprocess.Popen(command(args, index, available[index % len(available)], plan, attempt),
                                             stdin=subprocess.DEVNULL, stdout=stream, stderr=stream,
                                             start_new_session=True)
                children[index] = child
                last_attempt[index] = time.monotonic()
                state['events'].append(dict(shard=index, pid=child.pid, files=plan['files'], checksum=plan['checksum'],
                                            attempt=attempt, started_unix_s=time.time()))
                print(f'Shard {index}: {len(plan["files"])} files, checksum={plan["checksum"]}, attempt={attempt}', flush=True)
            state.pop('error', None)
            state.update(status='running' if available or children else 'waiting_ssh', updated_unix_s=time.time(),
                         verified_episodes=sum(receipts.get(name, {}).get('status') == 'passed' for name in manifest),
                         total_episodes=len(manifest))
            save(state_path, state)
            time.sleep(args.poll_seconds)
    except BaseException as error:
        state.update(status='interrupted' if isinstance(error, KeyboardInterrupt) else 'failed',
                     error=repr(error), updated_unix_s=time.time())
        save(state_path, state)
        raise
    finally:
        for child in children.values():
            if child.poll() is None:
                child.terminate()
        for child in children.values():
            try:
                child.wait(timeout=15)
            except subprocess.TimeoutExpired:
                child.kill()
                child.wait()


if __name__ == '__main__':
    raise SystemExit(main())
