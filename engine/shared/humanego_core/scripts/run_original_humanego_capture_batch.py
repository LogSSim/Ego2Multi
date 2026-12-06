from pathlib import Path
from datetime import datetime, timezone
import argparse
import hashlib
import json
import os
import subprocess
import sys
import time


def write(path, value):
    temporary = path.with_name(path.name + f'.{os.getpid()}.tmp')
    temporary.write_text(json.dumps(value, indent=2) + '\n')
    temporary.replace(path)


def finished(output, count, source_sha):
    report_path = output / 'report.json'
    metadata_path = output / 'metadata.json'
    if not report_path.is_file() or not metadata_path.is_file():
        return False
    report = json.loads(report_path.read_text())
    metadata = json.loads(metadata_path.read_text())
    if report.get('status') != 'complete' or report.get('frames_processed') != count:
        return False
    if source_sha not in json.dumps(metadata.get('source_identity', metadata)):
        raise RuntimeError('Completed removal source hash mismatch: ' + str(output))
    if not (output / 'comparison.mp4').is_file():
        return False
    required = ['rgb_original.png', 'mask_arm.png', 'mask_arm_dilated.png', 'rgb_WoArm.png', 'comparison.png', 'quality.json']
    return all((output / 'frames' / f'{index:06d}' / filename).is_file()
               for index in range(count) for filename in required)


def verify_source(path, expected):
    results = []
    for attempt in range(3):
        current = []
        for repeat in range(2):
            digest = hashlib.sha256()
            with path.open('rb') as stream:
                for block in iter(lambda: stream.read(16 * 1024 * 1024), b''):
                    digest.update(block)
            current.append(digest.hexdigest())
        results.append(current)
        if all(value == expected for value in current):
            return results
    raise RuntimeError('Repeated source hash verification failed: ' + str(path) + ': ' + json.dumps(results))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--inventory', type=Path, required=True)
    parser.add_argument('--ready-manifest', type=Path, required=True)
    parser.add_argument('--adapter', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--camera', choices=['head', 'fix'], default='head')
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    status_path = args.output.parent / ('status_original_humanego_' + args.camera + '.json')
    rows = json.loads(args.inventory.read_text())['episodes']
    records = []
    for row in rows:
        name, count = row['episode'], row['committed_frames']
        while True:
            ready = json.loads(args.ready_manifest.read_text()).get('episodes', {}) if args.ready_manifest.is_file() else {}
            receipt = ready.get(name)
            if receipt and receipt.get('status') == 'verified':
                break
            write(status_path, dict(status='waiting_for_source_hash', current=name, finished=records, pid=os.getpid()))
            time.sleep(15)
        source_sha = receipt['sha256']
        output = args.output / name / args.camera
        if finished(output, count, source_sha):
            records.append(dict(episode=name, frames=count, reused=True, source_sha256=source_sha))
            continue
        command = [sys.executable, str(args.adapter), '--source-episode', str(args.source / name),
                   '--output', str(output), '--camera', args.camera, '--device', 'cuda', '--resume']
        write(status_path, dict(status='running', current=name, finished=records, pid=os.getpid(),
                               gpu=os.environ.get('CUDA_VISIBLE_DEVICES'), command=command))
        attempts = []
        for attempt in range(3):
            before = verify_source(args.source / name / 'episode.hdf5', source_sha)
            print(json.dumps(dict(event='start', episode=name, attempt=attempt)), flush=True)
            result = subprocess.run(command, cwd=args.adapter.parent.parent)
            after = verify_source(args.source / name / 'episode.hdf5', source_sha)
            error = None
            try:
                complete = not result.returncode and finished(output, count, source_sha)
            except RuntimeError as exception:
                complete = False
                error = str(exception)
            attempts.append(dict(attempt=attempt, returncode=result.returncode,
                                 before=before, after=after, error=error))
            if complete:
                break
            quarantine = args.output.parent / 'quarantine_original_humanego' / name
            quarantine.mkdir(parents=True, exist_ok=True)
            isolated = quarantine / (args.camera + '_' + datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%f'))
            if output.exists():
                output.rename(isolated)
            write(quarantine / 'retry_receipt.json', dict(source_sha256=source_sha, attempts=attempts))
        else:
            write(status_path, dict(status='failed', current=name, finished=records,
                                    attempts=attempts, pid=os.getpid()))
            raise RuntimeError('Original HumanEgo removal failed for ' + name)
        records.append(dict(episode=name, frames=count, reused=False, source_sha256=source_sha))
        write(output / 'source_verification.json', dict(status='passed', source_sha256=source_sha,
                                                      frames=count, adapter=str(args.adapter), attempts=attempts))
        print(json.dumps(dict(event='complete', episode=name, frames=count)), flush=True)
    write(status_path, dict(status='complete', finished=records, pid=os.getpid(),
                           completed_utc=datetime.now(timezone.utc).isoformat()))


if __name__ == '__main__':
    main()
