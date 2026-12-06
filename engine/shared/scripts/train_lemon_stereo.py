#!/usr/bin/env python3
"""Wait for verified datasets, then train the two 2000-epoch ACTs with SwanLab."""
from __future__ import annotations

from datetime import datetime, timezone
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor

from lemon_multiview_data import ROOT, OUT, VERSION, write_json

TRAINER = ROOT / 'scripts/train_our_data_act_rgb_standard.py'
LOGGER = ROOT / 'scripts/sync_our_data_act_swanlab.py'
LOGGER_PYTHON = ROOT / 'our_data/robot_act_20261014/swanlab_logging/.venv/bin/python'


def now():
    return datetime.now(timezone.utc).isoformat()


def base_command(role):
    data = OUT / 'train' / role
    return [sys.executable, '-u', str(TRAINER), '--source', str(data/'episodes'),
            '--epochs', '2000', '--batch-size', '64', '--workers', '2',
            '--device', 'cuda:0', '--target-version', VERSION, '--use-depth',
            '--allow-offline-observations', '--camera-names', role+'_left', role+'_right',
            '--split-counts', '38', '5', '5', '--split-file', str(data/'split.json'),
            '--checkpoint-every', '10', '--backbone-weights',
            str(ROOT.parents[1]/'.cache/torch/hub/checkpoints/resnet18-f37072fd.pth')]


def plot(run, role):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    history = [json.loads(s) for s in (run/'epochs.jsonl').read_text().splitlines()]
    validation = [r for r in history if 'validation' in r]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), constrained_layout=True)
    axes[0].plot([r['epoch'] for r in history], [r['train']['l1'] for r in history])
    axes[0].set(xlabel='Epoch', ylabel='Action L1')
    axes[1].plot([r['epoch'] for r in validation], [r['validation']['all']['position_mm_mean'] for r in validation])
    axes[1].set(xlabel='Epoch', ylabel='Validation position error (mm)')
    fig.suptitle(role.upper()+' stereo RGB-D, marker actions, close 0.90')
    fig.savefig(run/'learning_curves.png', dpi=160)
    plt.close(fig)


def train_one(role, batch):
    run = OUT/'train'/role/'runs'/(role+'_stereo_rgbd_marker_2000ep')
    run.mkdir(parents=True, exist_ok=True)
    status_file = run/'job.json'
    command = base_command(role)
    command[command.index('--batch-size')+1] = str(batch)
    command += ['--output', str(run)]
    if (run/'last.pt').exists():
        command.append('--resume')
    previous = json.loads((run/'status.json').read_text()) if (run/'status.json').exists() else {}
    if previous.get('status') == 'complete':
        return dict(role=role, status='complete', run=str(run), reused=True)
    state = dict(phase='training', role=role, epochs=2000, swanlab_step_unit='epoch',
                 batch_size=batch, supervisor_pid=os.getpid(), started_utc=now(), command=command,
                 camera_names=[role+'_left', role+'_right'], state_dim=28, action_dim=10)
    write_json(status_file, state)
    environment = dict(os.environ, OMP_NUM_THREADS='4', OPENBLAS_NUM_THREADS='1', PYTHONUNBUFFERED='1')
    logger = None
    launches = 0
    last_launch = -1000.
    with (run/'training.log').open('a') as log:
        process = subprocess.Popen(command, cwd=ROOT, env=environment, stdout=log, stderr=subprocess.STDOUT)
        state['training_pid'] = process.pid
        write_json(status_file, state)
        while process.poll() is None:
            if ((run/'config.json').exists() and (logger is None or logger.poll() is not None)
                    and launches < 3 and time.monotonic()-last_launch > 60):
                logger_command = [str(LOGGER_PYTHON), '-u', str(LOGGER), '--run', str(run),
                                  '--project', 'HumanEgo', '--name',
                                  'ACT-lemon-close090-'+role+'-stereo-RGBD-marker-2000ep-20261111',
                                  '--poll-seconds', '5']
                with (run/'swanlab.log').open('a') as logger_log:
                    logger = subprocess.Popen(logger_command, cwd=ROOT, env=environment,
                                              stdout=logger_log, stderr=subprocess.STDOUT)
                launches += 1
                last_launch = time.monotonic()
                state.update(swanlab_pid=logger.pid, swanlab_command=logger_command, logger_launches=launches)
                write_json(status_file, state)
            time.sleep(5)
    if process.returncode:
        state.update(phase='failed', exit_code=process.returncode, stopped_utc=now())
        write_json(status_file, state)
        raise subprocess.CalledProcessError(process.returncode, command)
    assert json.loads((run/'status.json').read_text())['status'] == 'complete'
    plot(run, role)
    state.update(phase='complete', exit_code=0, completed_utc=now())
    write_json(status_file, state)
    if logger is not None:
        try:
            logger.wait(timeout=180)
        except subprocess.TimeoutExpired:
            pass
    return state


def main():
    handle = (OUT/'training.lock').open('a')
    fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
    state = dict(phase='waiting_for_verified_data', pid=os.getpid(), epochs=2000,
                 roles=['head','fix'], data_priority=True, started_utc=now())
    write_json(OUT/'training_status.json', state)
    while not (OUT/'data_complete.json').exists():
        time.sleep(10)
    for role in ('head', 'fix'):
        report = json.loads((OUT/'train'/role/'preparation_report.json').read_text())
        assert report['status'] == 'passed' and len(report['episodes']) == 48 and report['total_frames'] == 7579
    state.update(phase='preflight', preflight_started_utc=now())
    write_json(OUT/'training_status.json', state)
    environment = dict(os.environ, OMP_NUM_THREADS='4', OPENBLAS_NUM_THREADS='1', PYTHONUNBUFFERED='1')
    benchmarks = {}
    for role in ('head','fix'):
        preflight = OUT/'train'/role/'preflight'
        command = base_command(role)+['--output',str(preflight),'--check-only','--benchmark-batches','32','64']
        with (OUT/('preflight_'+role+'.log')).open('a') as log:
            subprocess.run(command, cwd=ROOT, env=environment, stdout=log, stderr=subprocess.STDOUT, check=True)
        check = json.loads((preflight/'verification.json').read_text())
        assert check['passed'] and check['depth_loaded'] and check['gradient_l1']['camera_extrinsic_input'] > 0
        assert check['gradient_l1']['depth_encoder'] > 0
        # Two runs share the 24-GiB GPU; leave room for both AdamW states,
        # CUDA workspaces, the display server and allocator fragmentation.
        safe = [r for r in check['benchmarks'] if r['passed'] and r['peak_cuda_allocated_bytes'] < 8*2**30]
        assert safe, 'No safe concurrent batch size passed preflight'
        benchmarks[role] = max(r['batch_size'] for r in safe)
    state.update(phase='training', batches=benchmarks, training_started_utc=now(), concurrent_runs=2)
    write_json(OUT/'training_status.json', state)
    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(lambda role: train_one(role, benchmarks[role]), ['head','fix']))
    state.update(phase='complete', completed_utc=now(), runs=results)
    write_json(OUT/'training_status.json', state)


if __name__ == '__main__':
    try:
        main()
    except Exception as error:
        status_path = OUT/'training_status.json'
        state = json.loads(status_path.read_text()) if status_path.exists() else {}
        state.update(phase='failed', error=repr(error), stopped_utc=now())
        write_json(status_path, state)
        raise
