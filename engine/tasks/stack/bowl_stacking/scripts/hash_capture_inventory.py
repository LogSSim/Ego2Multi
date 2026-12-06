from pathlib import Path
from datetime import datetime, timezone
import argparse
import hashlib
import json
import os


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f'.{os.getpid()}.tmp')
    temporary.write_text(json.dumps(value, indent=2) + '\n')
    temporary.replace(path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--inventory', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    inventory = json.loads(args.inventory.read_text())
    manifest = dict(source_root=str(args.source), status='hashing', episodes={}, files=[])
    ready = dict(source_root=str(args.source), episodes={})
    for row in inventory['episodes']:
        name = row['episode']
        directory = args.source / name
        results = {}
        for entry in row['files']:
            path = directory / entry['file']
            before = path.stat()
            if before.st_size != entry['bytes'] or before.st_mtime_ns != entry['mtime_ns']:
                raise RuntimeError('Source changed before hashing: ' + str(path))
            digest = hashlib.sha256()
            with path.open('rb') as stream:
                for block in iter(lambda: stream.read(8 << 20), b''):
                    digest.update(block)
            after = path.stat()
            if before.st_size != after.st_size or before.st_mtime_ns != after.st_mtime_ns:
                raise RuntimeError('Source changed while hashing: ' + str(path))
            result = dict(path=str(path), file=entry['file'], bytes=after.st_size,
                          mtime_ns=after.st_mtime_ns, sha256=digest.hexdigest())
            results[entry['file']] = result
            manifest['files'].append(result)
        receipt = dict(status='verified', sha256=results['episode.hdf5']['sha256'],
                       bytes=results['episode.hdf5']['bytes'], committed_frames=row['committed_frames'],
                       files=results, verified_utc=datetime.now(timezone.utc).isoformat())
        manifest['episodes'][name] = receipt
        ready['episodes'][name] = receipt
        write(args.output / 'source_checksums.json', manifest)
        write(args.output / 'ready_manifest.json', ready)
        print(json.dumps(dict(episode=name, verified=len(ready['episodes']), total=len(inventory['episodes']))), flush=True)
    manifest['status'] = 'complete'
    ready['status'] = 'complete'
    write(args.output / 'source_checksums.json', manifest)
    write(args.output / 'ready_manifest.json', ready)


if __name__ == '__main__':
    main()
