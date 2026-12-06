"""Stream completed capture directories losslessly with per-file SHA-256."""
import concurrent.futures
import ctypes as ct
import hashlib
import io
import json
import os
from pathlib import Path
import re
import shlex
import subprocess
import sys
import tarfile
import time

SOURCE = Path('/home/operator/Ego/collect_data/policy_data/stack_bowls')
DEST = Path('/opt/ego2multi/workspace/data/humanego/stack_bowls_20261130')
SERVER_SCRIPT = '/opt/ego2multi/workspace/code/HumanEgo/stack_bowls_20261130/transfer.py'
INPUTS = (
    'episode.hdf5', 'fix_left_rgb.mp4', 'fix_right_rgb.mp4',
    'head_left_rgb.mp4', 'head_right_rgb.mp4',
)
BLOCK = 1024 * 1024
MANIFEST = 'transfer_sha256.json'
YODO_SSH = [
    'ssh', '-T', '-S', '/tmp/humanego-stack-bowls-20261130-capture_host.sock',
    '-o', 'BatchMode=yes', '-o', 'StrictHostKeyChecking=yes',
    'operator@example.invalid',
]
H20_OPTIONS = [
    '-F', '/dev/null',
    '-i', '/home/operator/Documents/Codex/2026-10-09/fuw/outputs/ssh_h20_20261010/id_ed25519',
    '-o', 'IdentitiesOnly=yes', '-o', 'ForwardAgent=no',
    '-o', 'StrictHostKeyChecking=yes',
    '-o', 'UserKnownHostsFile=/home/operator/.codex/skills/root/references/known_hosts',
    '-o', 'GlobalKnownHostsFile=/dev/null', '-o', 'UpdateHostKeys=no',
    '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=10',
    '-o', 'ServerAliveInterval=30', '-o', 'ServerAliveCountMax=3',
]
H20_SSH = ['ssh', '-T', '-p', '10774', *H20_OPTIONS, 'operator@example.invalid']


def episode_id(value):
    if not re.fullmatch(r'episode_20261130_\d{6}_\d{6}_[0-9a-f]{6}', value):
        raise ValueError(f'Unexpected capture name {value}')
    return value


class HashReading:
    def __init__(self, stream):
        self.stream = stream
        self.digest = hashlib.sha256()

    def read(self, length):
        block = self.stream.read(length)
        self.digest.update(block)
        return block


def send(name):
    folder = SOURCE / episode_id(name)
    if set(p.name for p in folder.iterdir()) != set(INPUTS):
        raise ValueError(f'Unexpected source contents in {folder}')
    entries = {}
    with tarfile.open(fileobj=sys.stdout.buffer, mode='w|', bufsize=BLOCK, copybufsize=BLOCK) as archive:
        for filename in INPUTS:
            path = folder / filename
            if path.is_symlink() or not path.is_file():
                raise ValueError(f'Unexpected source file {path}')
            before = path.stat()
            info = archive.gettarinfo(str(path), arcname=filename)
            with path.open('rb') as original:
                reader = HashReading(original)
                archive.addfile(info, reader)
            after = path.stat()
            if (after.st_size, after.st_mtime_ns) != (before.st_size, before.st_mtime_ns):
                raise RuntimeError(f'Capture changed during copy: {path}')
            entries[filename] = dict(bytes=before.st_size, mtime_ns=before.st_mtime_ns,
                                     sha256=reader.digest.hexdigest())
        data = json.dumps(dict(episode=name, files=entries), indent=2).encode() + b'\n'
        info = tarfile.TarInfo(MANIFEST)
        info.size = len(data)
        archive.addfile(info, io.BytesIO(data))


class Buffer(ct.Structure):
    _fields_ = [('pointer', ct.c_void_p), ('size', ct.c_size_t), ('pos', ct.c_size_t)]


class ZstdInput:
    def __init__(self, stream):
        self.stream = stream
        lib = self.lib = ct.CDLL('libzstd.so.1')
        lib.ZSTD_createDStream.restype = ct.c_void_p
        lib.ZSTD_freeDStream.argtypes = [ct.c_void_p]
        lib.ZSTD_initDStream.argtypes = [ct.c_void_p]
        lib.ZSTD_initDStream.restype = ct.c_size_t
        lib.ZSTD_decompressStream.argtypes = [ct.c_void_p, ct.POINTER(Buffer), ct.POINTER(Buffer)]
        lib.ZSTD_decompressStream.restype = ct.c_size_t
        lib.ZSTD_isError.argtypes = [ct.c_size_t]
        lib.ZSTD_isError.restype = ct.c_uint
        lib.ZSTD_getErrorName.argtypes = [ct.c_size_t]
        lib.ZSTD_getErrorName.restype = ct.c_char_p
        self.context = lib.ZSTD_createDStream()
        if not self.context:
            raise MemoryError('Could not allocate Zstandard decoder')
        self.remaining = self.check(lib.ZSTD_initDStream(self.context))
        self.source = Buffer()
        self.input_memory = None

    def check(self, status):
        if self.lib.ZSTD_isError(status):
            raise ValueError(self.lib.ZSTD_getErrorName(status).decode())
        return status

    def read(self, length):
        output_memory = ct.create_string_buffer(length)
        output = Buffer(ct.addressof(output_memory), length, 0)
        while output.pos < output.size:
            if self.source.pos == self.source.size:
                block = self.stream.read(BLOCK)
                if not block:
                    if self.remaining:
                        raise EOFError('Incomplete Zstandard frame')
                    break
                self.input_memory = ct.create_string_buffer(block)
                self.source = Buffer(ct.addressof(self.input_memory), len(block), 0)
            self.remaining = self.check(self.lib.ZSTD_decompressStream(
                self.context, ct.byref(output), ct.byref(self.source)))
        return output_memory.raw[:output.pos]

    def close(self):
        self.lib.ZSTD_freeDStream(self.context)


def receive(name, attempt):
    name = episode_id(name)
    suffix = re.fullmatch(r'[0-9a-f]{24}', attempt)
    if suffix is None or DEST.resolve() != DEST:
        raise ValueError('Invalid capture staging path')
    target = DEST / name
    stage = DEST / f'.{name}.{attempt}.partial'
    stage.mkdir()
    actual = {}
    manifest = None
    reader = ZstdInput(sys.stdin.buffer)
    try:
        with tarfile.open(fileobj=reader, mode='r|', bufsize=BLOCK) as archive:
            for member in archive:
                filename = member.name
                if not member.isfile():
                    raise ValueError(f'Unexpected archive member {filename}')
                with archive.extractfile(member) as stream:
                    if filename == MANIFEST:
                        if manifest is not None or member.size > 16384:
                            raise ValueError('Unexpected capture manifest')
                        manifest = json.load(stream)
                        continue
                    if filename not in INPUTS or filename in actual:
                        raise ValueError(f'Unexpected archive member {filename}')
                    written = 0
                    digest = hashlib.sha256()
                    with (stage / filename).open('xb') as destination:
                        for block in iter(lambda: stream.read(BLOCK), b''):
                            destination.write(block)
                            digest.update(block)
                            written += len(block)
                    actual[filename] = dict(bytes=written, sha256=digest.hexdigest())
        while reader.read(BLOCK):
            pass
        if manifest is None or manifest['episode'] != name or set(actual) != set(INPUTS):
            raise RuntimeError(f'Incomplete capture {name}')
        for filename, row in actual.items():
            expected = manifest['files'][filename]
            if any(expected[k] != value for k, value in row.items()):
                raise RuntimeError(f'Capture checksum mismatch in {name}/{filename}')
            os.utime(stage / filename, ns=(expected['mtime_ns'], expected['mtime_ns']))
        (stage / MANIFEST).write_text(json.dumps(manifest, indent=2) + '\n')
        stage.rename(target)
        print(json.dumps(dict(episode=name, bytes=sum(x['bytes'] for x in actual.values()),
                              files=len(actual), sha256_verified=True)), flush=True)
    finally:
        reader.close()
        if stage.exists():
            for child in stage.iterdir():
                child.unlink()
            stage.rmdir()


def relay(workers):
    source_listing = subprocess.check_output([
        *YODO_SSH, f'cd {shlex.quote(str(SOURCE))} && printf "%s\\n" episode_20261130_*'
    ], text=True).splitlines()
    episodes = [episode_id(value) for value in sorted(source_listing)]
    if len(episodes) != 50 or len(set(episodes)) != 50:
        raise ValueError(f'Expected the 50 identified captures, found {len(episodes)}')
    ready = set(subprocess.check_output([
        *H20_SSH,
        ' && '.join((
            f'test "$(realpath -m -- {DEST})" = {DEST}',
            f'mkdir -p -- {DEST}',
            f'find {DEST} -mindepth 2 -maxdepth 2 -type f -name {MANIFEST} -printf "%h\\n"',
        )),
    ], text=True).splitlines())
    print(f'{len(ready)}/{len(episodes)} captures already received', flush=True)
    payload = Path(__file__).read_text()
    sender = shlex.join(['python3', '-c', payload, 'send'])
    order = episodes[:2] + episodes[24:26] + episodes[-2:] + episodes[2:24] + episodes[26:-2]

    def one(name):
        if str(DEST / name) in ready:
            return
        for retry in range(3):
            started = time.monotonic()
            attempt = os.urandom(12).hex()
            src = subprocess.Popen([*YODO_SSH, f'set -o pipefail; {sender} {name} | zstd -q -T2 -3'],
                                   stdin=subprocess.DEVNULL, stdout=subprocess.PIPE)
            try:
                dst = subprocess.run([
                    *H20_SSH, shlex.join(['python3', SERVER_SCRIPT, 'receive', name, attempt])
                ], stdin=src.stdout, stdout=subprocess.PIPE, text=True)
            finally:
                src.stdout.close()
                source_code = src.wait()
            if source_code == 0 and dst.returncode == 0:
                row = json.loads(dst.stdout)
                row['seconds'] = round(time.monotonic() - started, 2)
                print(json.dumps(row), flush=True)
                return
            if subprocess.run([*H20_SSH, f'test -f {DEST / name / MANIFEST}']).returncode == 0:
                print(json.dumps(dict(episode=name, recovered_verified_receipt=True)), flush=True)
                return
            print(f'{name} attempt {retry + 1} failed: capture_host={source_code} H20={dst.returncode}', flush=True)
            time.sleep(3 * (retry + 1))
        raise RuntimeError(f'All transfer attempts failed for {name}')

    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(one, episode): episode for episode in order}
        failures = []
        for future in concurrent.futures.as_completed(futures):
            try:
                future.result()
            except Exception as error:
                failures.append((futures[future], str(error)))
    if failures:
        raise RuntimeError(failures)
    print('Transfer complete: 50 captures with verified SHA-256 manifests', flush=True)


if __name__ == '__main__':
    mode, *arguments = sys.argv[1:]
    if mode == 'send':
        send(*arguments)
    elif mode == 'receive':
        receive(*arguments)
    elif mode == 'relay':
        relay(int(arguments[0]))
