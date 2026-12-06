#!/usr/bin/env python3
"""Preflight and supervise the local 2000-epoch fix_robot ACT and SwanLab."""
from datetime import datetime, timezone
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from lemon_multiview_data import ROOT, OUT, write_json

DATA = OUT / 'train/fix_robot'
RUN = DATA / 'runs/fix_robot'
TRAINER = ROOT / 'scripts/train_our_data_act_rgb_standard.py'
LOGGER = ROOT / 'scripts/sync_our_data_act_swanlab.py'
LOGGER_PYTHON = ROOT / 'our_data/robot_act_20261014/swanlab_logging/.venv/bin/python'


def now():
    return datetime.now(timezone.utc).isoformat()


def command(output, check=False):
    result = [sys.executable, '-u', str(TRAINER), '--source', str(DATA/'episodes'),
        '--output', str(output), '--epochs', '2000', '--batch-size', '64', '--workers', '2',
        '--device', 'cuda:0', '--target-version', 'lemon_close090_robot', '--use-depth',
        '--allow-offline-observations', '--camera-names', 'fix_left', 'fix_right',
        '--split-counts', '38', '5', '5', '--split-file', str(DATA/'split.json'),
        '--checkpoint-every', '10', '--backbone-weights',
        str(ROOT.parents[1]/'.cache/torch/hub/checkpoints/resnet18-f37072fd.pth')]
    if check:
        result += ['--check-only', '--benchmark-batches', '64']
    elif (output/'last.pt').is_file():
        result.append('--resume')
    return result


def launch(arguments, log, environment):
    with log.open('ab') as stream:
        return subprocess.Popen(arguments, cwd=ROOT, env=environment, stdin=subprocess.DEVNULL,
                                stdout=stream, stderr=subprocess.STDOUT)


def main():
    RUN.mkdir(parents=True, exist_ok=True)
    lock = (RUN/'supervisor.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    (RUN/'supervisor.pid').write_text(str(os.getpid()) + '\n')
    prepared = json.loads((DATA/'preparation_report.json').read_text())
    assert prepared['status'] == 'passed' and prepared['total_frames'] == 7579
    assert len(prepared['episodes']) == 48 and prepared['action_encoding'] == 'absolute_base_flange'
    environment = dict(os.environ, OMP_NUM_THREADS='4', OPENBLAS_NUM_THREADS='1', PYTHONUNBUFFERED='1')
    job = dict(name='fix_robot', phase='preflight', supervisor_pid=os.getpid(), started_utc=now(),
        epochs=2000, swanlab_step_unit='epoch', batch_size=64, state_dim=28, action_dim=10,
        camera_names=['fix_left', 'fix_right'], action_encoding='absolute_base_flange',
        input_reference_frame='robot_base', output_reference_frame='robot_base',
        visual_preprocessing_id=prepared['visual_preprocessing_id'],
        calibration_sha256=prepared['calibration_sha256'], actual_robot_commands_sent=False)
    write_json(RUN/'job.json', job)
    preflight = DATA/'preflight'
    preflight.mkdir(exist_ok=True)
    with (preflight/'preflight.log').open('a') as log:
        subprocess.run(command(preflight, check=True), cwd=ROOT, env=environment,
                       stdout=log, stderr=subprocess.STDOUT, check=True)
    verification = json.loads((preflight/'verification.json').read_text())
    assert verification['passed'] and verification['depth_loaded']
    assert verification['gradient_l1']['depth_encoder'] > 0
    assert verification['gradient_l1']['camera_extrinsic_input'] > 0
    assert all(row['passed'] for row in verification['benchmarks'])
    config = json.loads((preflight/'config.json').read_text())
    assert config['output_reference_frame'] == 'robot_base' and config['action_encoding'] == 'absolute_base_flange'
    assert config['state_dim'] == 28 and config['use_depth'] and config['use_camera_extrinsics']
    train_command = command(RUN)
    process = launch(train_command, RUN/'training.log', environment)
    job.update(phase='training', training_pid=process.pid, command=train_command, training_started_utc=now())
    write_json(RUN/'job.json', job)
    logger = None
    launches, last_launch = 0, -1000.
    while process.poll() is None:
        if ((RUN/'config.json').is_file() and (logger is None or logger.poll() is not None)
                and launches < 3 and time.monotonic() - last_launch > 60):
            logger_command = [str(LOGGER_PYTHON), '-u', str(LOGGER), '--run', str(RUN),
                '--project', 'HumanEgo', '--name', 'fix_robot', '--poll-seconds', '5']
            logger = launch(logger_command, RUN/'swanlab.log', environment)
            launches += 1
            last_launch = time.monotonic()
            job.update(swanlab_pid=logger.pid, swanlab_command=logger_command, logger_launches=launches)
            write_json(RUN/'job.json', job)
        time.sleep(5)
    if process.returncode:
        if logger is not None and logger.poll() is None:
            logger.terminate()
        raise subprocess.CalledProcessError(process.returncode, train_command)
    status = json.loads((RUN/'status.json').read_text())
    assert status['status'] == 'complete' and status['epoch'] == 2000
    job.update(phase='complete', completed_utc=now(), best_epoch=status['best_epoch'])
    write_json(RUN/'job.json', job)
    if logger is not None:
        try:
            logger.wait(timeout=180)
        except subprocess.TimeoutExpired:
            pass


if __name__ == '__main__':
    try:
        main()
    except Exception as error:
        path = RUN/'job.json'
        job = json.loads(path.read_text()) if path.exists() else {}
        job.update(phase='failed', error=repr(error), stopped_utc=now())
        write_json(path, job)
        raise
