#!/usr/bin/env python3
"""Resume exact-byte policy_data copying over four existing SSH masters.

NPZ spatial prediction is a reversible transport encoding only. Both endpoints
check the original SHA256; all saved local files retain their original bytes.
Remote mode writes only stdout and reads only the requested captured files.
"""
from pathlib import Path
import argparse
import concurrent.futures
import ctypes
import hashlib
import json
import os
import select
import struct
import subprocess
import sys
import threading
import time

from lossless_npz_transport import UnsupportedNPZ, encode_transform, decode_transform

MAGIC = b'HEGONPZ1'
ROOT = Path(__file__).resolve().parents[1]


def digest(data):
    return hashlib.sha256(data).hexdigest()


def file_digest(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def safe_path(root, relative):
    relative = Path(relative)
    if relative.is_absolute() or '..' in relative.parts:
        raise ValueError('Unsafe captured relative path')
    path = root / relative
    if not path.resolve().is_relative_to(root.resolve()):
        raise ValueError('Captured path leaves root')
    return path


def zstd_compressor():
    # Remote system has libzstd, but need not have a Python zstandard package.
    library = ctypes.CDLL('libzstd.so.1')
    library.ZSTD_compressBound.argtypes = [ctypes.c_size_t]
    library.ZSTD_compressBound.restype = ctypes.c_size_t
    library.ZSTD_compress.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
    library.ZSTD_compress.restype = ctypes.c_size_t
    library.ZSTD_isError.argtypes = [ctypes.c_size_t]
    library.ZSTD_isError.restype = ctypes.c_uint

    def compress(data, level=9):
        target = ctypes.create_string_buffer(library.ZSTD_compressBound(len(data)))
        length = library.ZSTD_compress(target, len(target), data, len(data), level)
        if library.ZSTD_isError(length):
            raise ValueError('libzstd compression failed')
        return target.raw[:length]
    return compress


def emit(stream, header, packed=b''):
    header = json.dumps(header, separators=(',', ':')).encode()
    stream.write(struct.pack('<I', len(header)))
    stream.write(header)
    stream.write(packed)
    stream.flush()


def send(source_root):
    request = json.load(sys.stdin)
    compress = zstd_compressor()
    stream = sys.stdout.buffer
    stream.write(MAGIC)
    for row in request:
        path = safe_path(source_root, row['path'])
        data = path.read_bytes()
        if len(data) != row['bytes'] or digest(data) != row['sha256']:
            raise ValueError('Source differs from manifest: ' + row['path'])
        transformed = path.suffix == '.npz' and not row.get('force_raw', False)
        try:
            encoded = encode_transform(data) if transformed else data
        except UnsupportedNPZ:
            transformed, encoded = False, data
        packed = compress(encoded)
        emit(stream, dict(path=row['path'], bytes=len(data), packed_bytes=len(packed),
                          sha256=row['sha256'], transformed=transformed), packed)
    emit(stream, dict(end=True, files=len(request)))


def exact(stream, count):
    chunks, remaining = [], count
    while remaining:
        if not select.select([stream.fileno()], [], [], 120)[0]:
            raise TimeoutError('No incoming transport bytes for 120 seconds')
        block = os.read(stream.fileno(), min(remaining, 1024 * 1024))
        if not block:
            raise EOFError(f'Transfer interrupted with {remaining} bytes remaining')
        chunks.append(block)
        remaining -= len(block)
    return b''.join(chunks)


def receive_shard(index, rows, destination, socket_dir, remote_script, log_dir, on_saved):
    import zstandard
    pending = list(rows)
    suffix = '' if index == 0 else str(index)
    ssh = ['ssh', '-S', str(socket_dir / ('ssh' + suffix + '.sock')),
           '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=15', 'operator@example.invalid',
           'python3', str(remote_script), '--send', '--source-root', '/home/operator/Ego/collect_data/policy_data']
    consecutive_failures = 0
    while pending:
        if not pending:
            return
        process = None
        try:
            with (log_dir / f'lossless_shard_{index}.stderr.log').open('ab') as log:
                process = subprocess.Popen(ssh, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=log, bufsize=0)
                request = memoryview(json.dumps(pending).encode())
                while request:
                    if not select.select([], [process.stdin.fileno()], [], 120)[1]:
                        raise TimeoutError('Unable to send transfer request for 120 seconds')
                    sent = os.write(process.stdin.fileno(), request[:65536])
                    if not sent:
                        raise BrokenPipeError('Remote transfer request pipe closed')
                    request = request[sent:]
                process.stdin.close()
                if exact(process.stdout, len(MAGIC)) != MAGIC:
                    raise ValueError('Unexpected transfer stream signature')
                completed = 0
                while True:
                    length, = struct.unpack('<I', exact(process.stdout, 4))
                    if not 0 < length < 65536:
                        raise ValueError('Invalid transfer header length')
                    header = json.loads(exact(process.stdout, length))
                    if header.get('end'):
                        if completed != len(pending) or header['files'] != len(pending):
                            raise ValueError('Incomplete shard stream')
                        break
                    row = pending[completed]
                    if any(header[key] != row[key] for key in ('path', 'bytes', 'sha256')):
                        raise ValueError('Unexpected captured file identity')
                    if not 0 < header['packed_bytes'] <= row['bytes'] * 2 + 1048576:
                        raise ValueError('Invalid packed size')
                    packed = exact(process.stdout, header['packed_bytes'])
                    encoded = zstandard.ZstdDecompressor().decompress(packed, max_output_size=row['bytes'])
                    data = decode_transform(encoded) if header['transformed'] else encoded
                    if len(data) != row['bytes'] or digest(data) != row['sha256']:
                        # A transform rejected by the original-byte checksum
                        # must be retried as untouched bytes, never accepted.
                        row['force_raw'] = True
                        print('Retrying original bytes after restored SHA mismatch: ' + row['path'], flush=True)
                        raise ValueError('Restored captured bytes failed SHA256: ' + row['path'])
                    target = safe_path(destination, row['path'])
                    target.parent.mkdir(parents=True, exist_ok=True)
                    temporary = target.with_name('.' + target.name + '.lossless-part')
                    try:
                        with temporary.open('wb') as stream:
                            stream.write(data)
                        os.utime(temporary, ns=(row['mtime_ns'], row['mtime_ns']))
                        temporary.replace(target)
                    finally:
                        temporary.unlink(missing_ok=True)
                    on_saved(index, row, header['packed_bytes'])
                    completed += 1
                    consecutive_failures = 0
                if process.wait(timeout=30) != 0:
                    raise RuntimeError('Remote transfer returned failure')
                return
        except Exception:
            consecutive_failures += 1
            if process is not None:
                process.kill()
                process.wait()
            # Atomic final names and SHA gating make a repeated request safe.
            pending = [r for r in pending if not ((destination / r['path']).is_file()
                and (destination / r['path']).stat().st_size == r['bytes']
                and file_digest(destination / r['path']) == r['sha256'])]
            if consecutive_failures == 3:
                raise
            time.sleep(10)


def receive(root, socket_dir, remote_script, raw_files=()):
    manifest = json.loads((root / 'transfer_source_manifest.json').read_text())
    assert manifest['status'] == 'passed'
    destination = root / 'raw/policy_data'
    log_dir = root / 'logs/transfers'
    log_dir.mkdir(parents=True, exist_ok=True)
    expected = {r['path']: r for r in manifest['files']}
    assert set(raw_files) <= set(expected), 'Raw fallback file is outside captured manifest'
    for name in raw_files:
        expected[name]['force_raw'] = True
    shards = []
    for i in range(4):
        names = (log_dir / f'files_{i}.txt').read_text().splitlines()
        shards.append([expected[name] for name in names])
    names = [r['path'] for shard in shards for r in shard]
    assert len(names) == len(set(names)) == len(expected) and set(names) == set(expected)
    ready, pending = [], []
    for shard in shards:
        selected = []
        for row in shard:
            path = destination / row['path']
            path.with_name('.' + path.name + '.lossless-part').unlink(missing_ok=True)
            if path.is_file() and path.stat().st_size == row['bytes'] and file_digest(path) == row['sha256']:
                ready.append(row)
            else:
                selected.append(row)
        pending.append(selected)
    # A resumed run can have only one historical shard left. Spread its
    # remaining disjoint files across all four authenticated connections.
    remaining = [row for shard in pending for row in shard]
    pending = [remaining[i::4] for i in range(4)]
    lock = threading.Lock()
    status_path = root / 'transfer_status.json'
    status = dict(status='running', pid=os.getpid(), total_files=len(expected),
                  total_bytes=manifest['total_bytes'], completed_files=len(ready),
                  completed_bytes=sum(r['bytes'] for r in ready),
                  newly_transferred_bytes=0, transport_bytes=0,
                  original_byte_fallback_files=[],
                  started_unix=time.time(), source_root=manifest['root'],
                  codec='SHA-verified reversible NPZ horizontal integer prediction + depth byte shuffle + zstd9',
                  shards={str(i): dict(pending_files=len(v), completed_files=0) for i, v in enumerate(pending)})

    def write_status():
        status['updated_unix'] = time.time()
        temporary = status_path.with_suffix('.tmp')
        temporary.write_text(json.dumps(status, indent=2) + '\n')
        temporary.replace(status_path)

    def on_saved(index, row, packed_bytes):
        with lock:
            status['completed_files'] += 1
            status['completed_bytes'] += row['bytes']
            status['newly_transferred_bytes'] += row['bytes']
            status['transport_bytes'] += packed_bytes
            if row.get('force_raw'):
                status['original_byte_fallback_files'].append(row['path'])
            status['shards'][str(index)]['completed_files'] += 1
            status['shards'][str(index)]['last_file'] = row['path']
            write_status()

    write_status()
    print(f'SHA verified {len(ready)}/{len(expected)} existing files; requesting {sum(map(len, pending))} remaining files', flush=True)
    errors = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        futures = {pool.submit(receive_shard, i, rows, destination, socket_dir, remote_script, log_dir, on_saved): i
                   for i, rows in enumerate(pending)}
        for future in concurrent.futures.as_completed(futures):
            index = futures[future]
            try:
                future.result()
                print(f'Shard {index} completed', flush=True)
            except Exception as error:
                errors.append(dict(shard=index, error=repr(error)))
                print(f'Shard {index} failed: {error!r}', flush=True)
    status['errors'] = errors
    status['status'] = 'failed' if errors else 'passed'
    if not errors:
        assert status['completed_files'] == len(expected) and status['completed_bytes'] == manifest['total_bytes']
    write_status()
    print(json.dumps(status, indent=2), flush=True)
    if errors:
        raise RuntimeError('Transfer shard failed; see transfer_status.json and stderr logs')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--send', action='store_true')
    parser.add_argument('--source-root', type=Path)
    parser.add_argument('--root', type=Path, default=ROOT / 'our_data')
    parser.add_argument('--socket-dir', type=Path, default=Path('/tmp/humanego-policy-inspect'))
    parser.add_argument('--remote-script', type=Path, default=Path('/tmp/humanego-policy-transfer/transfer_our_data_lossless.py'))
    parser.add_argument('--raw-file', action='append', default=[], help='Manifest relative path to transfer without NPZ prediction')
    args = parser.parse_args()
    if args.send:
        send(args.source_root)
    else:
        receive(args.root.resolve(), args.socket_dir, args.remote_script, args.raw_file)


if __name__ == '__main__':
    main()
