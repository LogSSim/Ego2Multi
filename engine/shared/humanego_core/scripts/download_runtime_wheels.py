from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
import argparse
import hashlib
import json
import os
import time
import urllib.request

from packaging.tags import sys_tags
from packaging.utils import parse_wheel_filename


def metadata(package, version):
    with urllib.request.urlopen(f'https://pypi.org/pypi/{package}/{version}/json', timeout=60) as response:
        return json.load(response)


def select_wheel(info):
    supported = {tag: index for index, tag in enumerate(sys_tags())}
    candidates = []
    for entry in info['urls']:
        if entry['packagetype'] != 'bdist_wheel':
            continue
        tags = parse_wheel_filename(entry['filename'])[3]
        ranks = [supported[tag] for tag in tags if tag in supported]
        if ranks:
            candidates.append((min(ranks), entry))
    if not candidates:
        raise ValueError('No compatible wheel for ' + info['info']['name'])
    return min(candidates, key=lambda item: item[0])[1]


def sha256(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(8 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def download(entry, output, workers):
    destination = output / entry['filename']
    expected_sha = entry['digests']['sha256']
    if destination.is_file() and sha256(destination) == expected_sha:
        return
    parts = output / (entry['filename'] + '.parts')
    parts.mkdir(exist_ok=True)
    size = entry['size']
    chunk_size = 8 << 20
    ranges = [(index, start, min(size, start + chunk_size) - 1)
              for index, start in enumerate(range(0, size, chunk_size))]

    def part_download(item):
        index, start, end = item
        part = parts / f'{index:05d}'
        if part.is_file() and part.stat().st_size == end - start + 1:
            return
        for attempt in range(4):
            try:
                request = urllib.request.Request(entry['url'], headers={
                    'Range': f'bytes={start}-{end}', 'Accept-Encoding': 'identity'})
                with urllib.request.urlopen(request, timeout=120) as response:
                    if response.status != 206 or response.headers.get('Content-Range') != f'bytes {start}-{end}/{size}':
                        raise ValueError('Range not honored')
                    temporary = part.with_suffix('.partial')
                    with temporary.open('wb') as stream:
                        while block := response.read(1 << 20):
                            stream.write(block)
                if temporary.stat().st_size != end - start + 1:
                    raise ValueError('Part size mismatch')
                temporary.replace(part)
                return
            except Exception:
                if attempt == 3:
                    raise
                time.sleep(2 * (attempt + 1))

    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(part_download, item) for item in ranges]
        for count, future in enumerate(as_completed(futures), start=1):
            future.result()
            print(json.dumps(dict(file=entry['filename'], parts_done=count, parts_total=len(ranges))), flush=True)
    temporary = destination.with_suffix('.partial')
    with temporary.open('wb') as stream:
        for index, _, _ in ranges:
            with (parts / f'{index:05d}').open('rb') as source:
                while block := source.read(8 << 20):
                    stream.write(block)
    if temporary.stat().st_size != size or sha256(temporary) != expected_sha:
        raise RuntimeError('Final wheel SHA256 mismatch: ' + entry['filename'])
    temporary.replace(destination)
    print(json.dumps(dict(file=entry['filename'], status='verified', sha256=expected_sha)), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=16)
    parser.add_argument('packages', nargs='+')
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    manifest = []
    for spec in args.packages:
        package, version = spec.split('==')
        entry = select_wheel(metadata(package, version))
        manifest.append(entry)
        (args.output / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
        download(entry, args.output, args.workers)


if __name__ == '__main__':
    main()
