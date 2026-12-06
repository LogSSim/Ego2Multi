#!/usr/bin/env python3
"""Upload only approved scalar ICT losses/metrics through a durable sidecar."""
from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
from pathlib import Path
import signal
import time
import uuid

from sync_our_data_act_swanlab import atomic_json, upload_snapshot, finish_with_receipt, now


def add_metrics(payload, prefix, metrics):
    for name in ['position_mm_mean', 'position_mm_p95', 'rotation_deg_mean', 'rotation_deg_p95']:
        payload[prefix+'/'+name] = metrics['all'][name]
    payload[prefix+'/grasp_f1'] = metrics['all']['grasp']['f1']
    payload[prefix+'/grasp_accuracy'] = metrics['all']['grasp']['accuracy']
    payload[prefix+'/first_position_mm'] = metrics['first']['position_mm_mean']
    payload[prefix+'/last_position_mm'] = metrics['last']['position_mm_mean']


def row_payload(row):
    payload = dict(epoch=row['epoch'], **{'optimizer/updates':row['optimizer_updates'],
                    'learning_rate':row['learning_rate'], 'timing/epoch_seconds':row['epoch_seconds']})
    for prefix, field in [('train', 'train'), ('validation_flow', 'validation_flow')]:
        for name, value in row[field].items():
            payload[prefix+'/'+name] = value
    if 'validation' in row:
        add_metrics(payload, 'validation', row['validation'])
        add_metrics(payload, 'hold_current', row['hold_current'])
        payload['validation/selection_score'] = row['selection_score']
    return payload


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--name', default='ICT-fix-left-6D-ours-2000ep-20261118')
    parser.add_argument('--project', default='HumanEgo')
    args = parser.parse_args()
    args.run = args.run.resolve()
    lock = (args.run/'swanlab.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    source = json.loads((args.run/'config.json').read_text())
    config = {key: value for key, value in source.items() if key != 'source_sha256'}
    counts = json.loads((args.run/'dataset.json').read_text())
    config['dataset_counts'] = {key: {field: value[field] for field in ['episodes', 'frames', 'windows']}
                                for key, value in counts.items()}
    config_hash = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()
    receipt_path = args.run/'swanlab_receipt.json'
    receipt = json.loads(receipt_path.read_text()) if receipt_path.exists() else dict(
        cloud_run_id=uuid.uuid4().hex, last_epoch=0, created_utc=now())
    if receipt.get('config_sha256') not in (None, config_hash):
        raise ValueError('Cloud run configuration differs from receipt')
    receipt.update(config_sha256=config_hash, project=args.project, name=args.name, status='starting')
    atomic_json(receipt_path, receipt)
    import swanlab
    settings = swanlab.Settings(interactive=False, _env_file=None,
        probe={key: False for key in ('hardware', 'runtime', 'requirements', 'conda', 'git', 'swanlab', 'monitor')},
        terminal={'proxy_type':'none'})
    run = swanlab.init(mode='online', project=args.project, public=False,
        name=args.name, id=receipt['cloud_run_id'], resume='allow', config=config,
        settings=settings, log_dir=str(args.run/'swanlab_logs'),
        description=('HumanEgo ICT with full geometric object SE3; '
                     + ', '.join(source['camera_names'])
                     + '; older ours labels. Epoch scalars only.'))
    receipt.update(status='running', url=run.url, cloud_run_id=run.id,
                   sdk_version=swanlab.__version__, updated_utc=now())
    atomic_json(receipt_path, receipt)
    print(json.dumps(dict(url=run.url, status='running')), flush=True)
    stop = {'requested':False}
    def request_stop(_signum, _frame):
        stop['requested'] = True
    signal.signal(signal.SIGINT, request_stop)
    signal.signal(signal.SIGTERM, request_stop)
    offset, last_epoch = 0, 0
    try:
        while not stop['requested']:
            history = args.run/'epochs.jsonl'
            if history.exists():
                with history.open('rb') as stream:
                    stream.seek(offset)
                    while True:
                        start = stream.tell()
                        line = stream.readline()
                        if not line or not line.endswith(b'\n'):
                            offset = start
                            break
                        row = json.loads(line)
                        if row['epoch'] != last_epoch+1:
                            raise ValueError('Training history is not a contiguous epoch sequence')
                        run.log(row_payload(row), step=row['epoch'])
                        last_epoch = row['epoch']
                        receipt.update(last_epoch=last_epoch, updated_utc=now())
                        atomic_json(receipt_path, receipt)
                        offset = stream.tell()
            receipt.update(upload_stats=upload_snapshot(run), updated_utc=now())
            atomic_json(receipt_path, receipt)
            status_path = args.run/'status.json'
            status = json.loads(status_path.read_text()) if status_path.exists() else {}
            if status.get('status') == 'complete' and last_epoch == source['epochs']:
                result = json.loads((args.run/'metrics.json').read_text())
                payload = {'final/best_epoch':result['best_epoch']}
                add_metrics(payload, 'test', result['test'])
                add_metrics(payload, 'hold_current_test', result['hold_current_test'])
                run.log(payload, step=last_epoch)
                finish_with_receipt(run, receipt, receipt_path)
                receipt['status'] = 'complete' if receipt['sdk_finish_confirmed'] else 'finish_unconfirmed'
                atomic_json(receipt_path, receipt)
                return
            if status.get('status') == 'failed':
                finish_with_receipt(run, receipt, receipt_path, state='crashed', error='local training failed')
                receipt['status'] = 'training_failed'
                atomic_json(receipt_path, receipt)
                return
            time.sleep(10)
        finish_with_receipt(run, receipt, receipt_path, state='aborted')
        receipt['status'] = 'paused_after_sync'
        atomic_json(receipt_path, receipt)
    except BaseException:
        receipt.update(status='logger_failed', updated_utc=now())
        atomic_json(receipt_path, receipt)
        raise


if __name__ == '__main__':
    main()
