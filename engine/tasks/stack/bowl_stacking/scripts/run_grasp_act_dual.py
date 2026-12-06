#!/usr/bin/env python3
"""Prepare/check and concurrently supervise the two local grasp ACT runs."""
from __future__ import annotations

import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from datetime import datetime, timezone

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / 'our_data/policy_data/act_training'
PYTHON = Path('/home/operator/anaconda3/envs/humanego/bin/python')
LOGGER_PYTHON = ROOT / 'our_data/robot_act_20261014/swanlab_logging/.venv/bin/python'
WEIGHTS = Path('/home/operator/.cache/torch/hub/checkpoints/resnet18-f37072fd.pth')
TRAINER = ROOT / 'scripts/train_our_data_act_rgb_standard.py'


def write(path, value):
    value = dict(value, updated_utc=datetime.now(timezone.utc).isoformat())
    tmp = path.with_name(path.name + '.tmp')
    tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False) + '\n')
    tmp.replace(path)


def read(path):
    return json.loads(path.read_text())


def launch(command, log, env):
    with log.open('ab') as stream:
        return subprocess.Popen(command, cwd=ROOT, env=env, stdin=subprocess.DEVNULL,
                                stdout=stream, stderr=subprocess.STDOUT)


def training_command(output, depth, check=False):
    command = [str(PYTHON), '-u', str(TRAINER), '--source', str(BASE/'prepared_act/episodes'),
               '--output', str(output), '--epochs', '2000', '--batch-size', '64',
               '--workers', '2', '--device', 'cuda:0', '--target-version', 'nn_v5',
               '--split-counts', '48', '1', '1', '--checkpoint-every', '20',
               '--backbone-weights', str(WEIGHTS)]
    if depth:
        command.append('--use-depth')
    if check:
        command += ['--check-only', '--benchmark-batches', '64']
    elif (output/'last.pt').is_file():
        command.append('--resume')
    return command


def main():
    BASE.mkdir(parents=True, exist_ok=True)
    lock = (BASE/'supervisor.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    (BASE/'supervisor.pid').write_text(str(os.getpid()) + '\n')
    env = os.environ.copy()
    env.update(PYTHONUNBUFFERED='1', OMP_NUM_THREADS='4', OPENBLAS_NUM_THREADS='1')
    job = dict(phase='waiting_for_preparation', supervisor_pid=os.getpid(),
               epochs_each=2000, split_counts=[48, 1, 1], simultaneous=True,
               source_version='nn_v5_smoothed', horizon=8, runs={})
    write(BASE/'job.json', job)
    while not all((BASE/name).is_file() for name in ['preparation_report.json', 'contract_qa.json']):
        time.sleep(5)
    for name in ['preparation_report.json', 'contract_qa.json']:
        assert read(BASE/name)['status'] == 'passed', name
    modes = [('rgb', False), ('rgbd', True)]
    job['phase'] = 'preflight'
    write(BASE/'job.json', job)
    for mode, depth in modes:
        preflight = BASE/f'preflight_{mode}'
        preflight.mkdir(exist_ok=True)
        result = subprocess.run(training_command(preflight, depth, check=True), cwd=ROOT,
                                env=env, stdout=(BASE/f'preflight_{mode}.log').open('w'),
                                stderr=subprocess.STDOUT)
        assert result.returncode == 0, f'{mode} preflight failed; inspect log'
        checked = read(preflight/'verification.json')
        assert checked['passed'] and checked['depth_loaded'] == depth
        assert checked['benchmarks'][0]['passed']
    for filename in ['split.json', 'normalization.json', 'dataset.json']:
        assert read(BASE/'preflight_rgb'/filename) == read(BASE/'preflight_rgbd'/filename), filename
    children, loggers = {}, {}
    # Start both trainers before waiting on either process.
    for mode, depth in modes:
        run = BASE/f'nn_v5_zed_{mode}_official_2000'
        run.mkdir(exist_ok=True)
        if (run/'status.json').exists() and read(run/'status.json').get('status') == 'complete':
            job['runs'][mode] = dict(phase='complete', directory=str(run), pid=None)
            continue
        command = training_command(run, depth)
        proc = launch(command, run/'training.log', env)
        children[mode] = proc
        (run/'training.pid').write_text(str(proc.pid) + '\n')
        job['runs'][mode] = dict(phase='training', directory=str(run), pid=proc.pid,
                                command=command, use_depth=depth)
        write(run/'job.json', dict(phase='training', pid=proc.pid, target_epochs=2000))
    job['phase'] = 'training'
    write(BASE/'job.json', job)
    while children:
        for mode, proc in list(children.items()):
            run = Path(job['runs'][mode]['directory'])
            status = read(run/'status.json') if (run/'status.json').is_file() else {}
            job['runs'][mode]['training_status'] = status
            if mode not in loggers and all((run/n).is_file() for n in ['epochs.jsonl', 'config.json', 'dataset.json']):
                command = [str(LOGGER_PYTHON), '-u', str(ROOT/'scripts/sync_our_data_act_swanlab.py'),
                           '--run', str(run), '--project', 'HumanEgo',
                           '--name', f'ACT-grasp-nn_v5-ZED-{mode.upper()}-2000-20261026']
                logger = launch(command, run/'swanlab.log', env)
                loggers[mode] = logger
                (run/'swanlab.pid').write_text(str(logger.pid) + '\n')
            code = proc.poll()
            if code is None:
                continue
            complete = code == 0 and status.get('status') == 'complete' and status.get('epoch') == 2000
            job['runs'][mode].update(phase='complete' if complete else 'failed', exit_code=code)
            write(run/'job.json', dict(phase='complete' if complete else 'failed',
                                      training_completed=complete, exit_code=code))
            if complete:
                plotted = subprocess.run([str(PYTHON), str(ROOT/'scripts/plot_our_data_act_results.py'),
                                          '--run', str(run), '--require-complete'], cwd=ROOT, env=env,
                                         stdout=(run/'plots.log').open('w'), stderr=subprocess.STDOUT)
                job['runs'][mode]['plots_exit_code'] = plotted.returncode
            children.pop(mode)
        write(BASE/'job.json', job)
        if children:
            time.sleep(15)
    job['phase'] = 'complete' if all(v['phase'] == 'complete' for v in job['runs'].values()) else 'failed'
    write(BASE/'job.json', job)
    return 0 if job['phase'] == 'complete' else 1


if __name__ == '__main__':
    try:
        raise SystemExit(main())
    except Exception as error:
        write(BASE/'supervisor_error.json', dict(phase='failed', error_type=type(error).__name__,
                                               message=str(error), pid=os.getpid()))
        raise
