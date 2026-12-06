#!/usr/bin/env python3
"""Preflight then supervise the new first-cycle RGB-D ACT training run."""
from __future__ import annotations

import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
from datetime import datetime, timezone

from prepare_postprocessed_act_rgbd import BASE, ROOT, VERSION, sha, write_json

DATA = BASE / 'prepared_post_first_cycle_v2_dual_rgbd'
RUN = BASE / 'nn_v5_post_first_cycle_v2_humanego_dual_rgbd_2000'


def main():
    report = json.loads((DATA / 'preparation_report.json').read_text())
    if report['status'] != 'passed' or report['target_version'] != VERSION:
        raise ValueError('Data preparation must have passed for this target version')
    RUN.mkdir(exist_ok=True)
    lock = (RUN / 'supervisor.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    if (RUN / 'last.pt').exists() or (RUN / 'status.json').exists():
        raise FileExistsError('Run already started; use its recorded trainer command with --resume')
    split = json.loads((DATA / 'split.json').read_text())
    counts = [len(split[key]) for key in ('train', 'validation', 'test')]
    command = [sys.executable, '-u', str(ROOT / 'scripts/train_our_data_act_rgb_standard.py'),
        '--source', str(DATA / 'episodes'), '--epochs', '2000', '--batch-size', '128',
        '--workers', '2', '--device', 'cuda:0', '--target-version', VERSION,
        '--use-depth', '--camera-names', 'zed_left', 'zed_right',
        '--split-counts', *map(str, counts), '--split-file', str(DATA / 'split.json'),
        '--checkpoint-every', '20', '--backbone-weights',
        '/home/operator/.cache/torch/hub/checkpoints/resnet18-f37072fd.pth']
    train_command = command + ['--output', str(RUN)]
    preflight_command = command + ['--output', str(RUN / 'preflight'),
        '--check-only', '--benchmark-batches', '128']
    job = dict(phase='preflight', supervisor_pid=os.getpid(), target_version=VERSION,
        data_directory=str(DATA), run_directory=str(RUN), epochs=2000, batch_size=128,
        split_counts=counts, preparation_report_sha256=sha(DATA / 'preparation_report.json'),
        training_command=train_command, preflight_command=preflight_command,
        started_utc=datetime.now(timezone.utc).isoformat())
    (RUN / 'supervisor.pid').write_text(str(os.getpid())+'\n')
    write_json(RUN / 'job.json',job)
    environment=os.environ.copy()
    environment.update(OMP_NUM_THREADS='4',OPENBLAS_NUM_THREADS='1',PYTHONUNBUFFERED='1')
    try:
        with (RUN / 'preflight.log').open('w') as log:
            subprocess.run(preflight_command,cwd=ROOT,env=environment,
                stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,check=True)
        checked=json.loads((RUN / 'preflight/verification.json').read_text())
        assert checked['passed'] and checked['depth_loaded']
        assert checked['benchmarks'][0]['passed']
        expected={row['episode']:row['prepared_npz_sha256'] for row in report['episodes']}
        assert json.loads((RUN / 'preflight/input_sha256.json').read_text()) == expected
        with (RUN / 'training.log').open('a') as log:
            process=subprocess.Popen(train_command,cwd=ROOT,env=environment,
                stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT)
            (RUN / 'training.pid').write_text(str(process.pid)+'\n')
            job.update(phase='training',training_pid=process.pid)
            write_json(RUN / 'job.json',job)
            code=process.wait()
        if code:
            raise subprocess.CalledProcessError(code,train_command)
        assert json.loads((RUN / 'status.json').read_text())['status']=='complete'
        job.update(phase='complete',exit_code=0,completed_utc=datetime.now(timezone.utc).isoformat())
    except Exception as error:
        job.update(phase='failed',error=str(error),exit_code=getattr(error,'returncode',1),
            stopped_utc=datetime.now(timezone.utc).isoformat())
        write_json(RUN / 'job.json',job)
        raise
    write_json(RUN / 'job.json',job)


if __name__=='__main__':main()
