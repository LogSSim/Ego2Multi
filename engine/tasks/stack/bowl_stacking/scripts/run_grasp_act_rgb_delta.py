#!/usr/bin/env python3
"""Preflight and supervise the local RGB delta-action ACT experiment."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import fcntl
import json
import os
from pathlib import Path
import subprocess
import time

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / 'our_data/policy_data/act_training'
RUN = BASE / 'nn_v5_zed_rgb_delta_official_2000'
PYTHON = Path('/home/operator/anaconda3/envs/humanego/bin/python')
LOGGER_PYTHON = ROOT / 'our_data/robot_act_20261014/swanlab_logging/.venv/bin/python'
TRAINER = ROOT / 'scripts/train_our_data_act_rgb_delta.py'
LOGGER = ROOT / 'scripts/sync_our_data_act_swanlab.py'
WEIGHTS = Path('/home/operator/.cache/torch/hub/checkpoints/resnet18-f37072fd.pth')
TARGET = 2000


def now():
    return datetime.now(timezone.utc).isoformat()


def read(path):
    try:
        return json.loads(path.read_text())
    except (FileNotFoundError, json.JSONDecodeError):
        return {}


def write(path, value):
    temporary = path.with_name(path.name + '.tmp')
    temporary.write_text(json.dumps(dict(value, updated_utc=now()), indent=2,
                                    ensure_ascii=False, allow_nan=False) + '\n')
    temporary.replace(path)


def launch(command, log, env):
    with log.open('ab') as stream:
        return subprocess.Popen(command, cwd=ROOT, env=env, stdin=subprocess.DEVNULL,
                                stdout=stream, stderr=subprocess.STDOUT)


def command(output, pose_only=False, check=False, resume=False):
    result = [str(PYTHON), '-u', str(TRAINER), '--source', str(BASE/'prepared_act/episodes'),
              '--output', str(output), '--epochs', str(TARGET), '--batch-size', '64',
              '--workers', '2', '--device', 'cuda:0', '--target-version', 'nn_v5',
              '--split-counts', '48', '1', '1', '--checkpoint-every', '20',
              '--backbone-weights', str(WEIGHTS)]
    if pose_only:
        result.append('--pose-only-state')
    if check:
        result += ['--check-only', '--benchmark-batches', '64']
    if resume:
        result.append('--resume')
    return result


def active_training():
    for proc in Path('/proc').iterdir():
        if not proc.name.isdigit():
            continue
        try:
            argv = (proc/'cmdline').read_bytes().split(b'\0')
            if str(TRAINER).encode() in argv and str(RUN).encode() in argv:
                return True
        except (OSError, ProcessLookupError):
            continue
    return False


def completed():
    status = read(RUN/'status.json')
    return (status.get('status') == 'complete' and status.get('epoch') == TARGET
            and all((RUN/name).is_file() for name in ['metrics.json', 'last.pt', 'best.pt'])
            and read(RUN/'metrics.json').get('test_evaluations_this_run') == 1)


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument('--pose-only-state', action='store_true')
    args = parser.parse_args()
    BASE.mkdir(parents=True, exist_ok=True)
    lock = (BASE/'rgb_delta_supervisor.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    if active_training():
        raise RuntimeError('An RGB delta trainer is already active; refusing a second writer')
    RUN.mkdir(parents=True, exist_ok=True)
    (RUN/'supervisor.pid').write_text(str(os.getpid())+'\n')
    env = dict(os.environ, PYTHONUNBUFFERED='1', OMP_NUM_THREADS='4', OPENBLAS_NUM_THREADS='1')
    job = dict(phase='preflight', supervisor_pid=os.getpid(), directory=str(RUN),
               target_epochs=TARGET, use_depth=False, use_camera_extrinsics=False,
               state_dim=9 if args.pose_only_state else 10, recoveries=[])
    write(RUN/'job.json', job)
    if not completed():
        preflight = BASE/'preflight_rgb_delta'
        preflight.mkdir(exist_ok=True)
        with (preflight/'preflight.log').open('w') as stream:
            result = subprocess.run(command(preflight, args.pose_only_state, check=True),
                                    cwd=ROOT, env=env, stdout=stream, stderr=subprocess.STDOUT)
        if result.returncode:
            raise RuntimeError('Delta preflight failed; inspect preflight_rgb_delta/preflight.log')
        verified, config = read(preflight/'verification.json'), read(preflight/'config.json')
        assert verified['passed'] and verified['depth_loaded'] is False
        assert verified['benchmarks'] and all(row['passed'] for row in verified['benchmarks'])
        assert config['state_dim'] == job['state_dim'] and config['use_camera_extrinsics'] is False
        assert read(preflight/'split.json') == read(BASE/'nn_v5_zed_rgb_official_2000/split.json')
        job['preflight'] = dict(passed=True, directory=str(preflight))
    training = None
    if not completed():
        train_command = command(RUN, args.pose_only_state, resume=(RUN/'last.pt').is_file())
        training = launch(train_command, RUN/'training.log', env)
        job.update(phase='training', training_pid=training.pid, command=train_command)
        (RUN/'training.pid').write_text(str(training.pid)+'\n')
        write(RUN/'job.json', job)
    logger, logger_attempts, last_logger_launch = None, 0, -1000.
    receipt_path = BASE/'swanlab_logging/runs'/RUN.name/'sync_receipt.json'
    training_done, plots_done, finished_at = completed(), False, None
    while True:
        status = read(RUN/'status.json')
        job['training_status'] = status
        if training is not None and training.poll() is not None:
            code = training.returncode
            if code == 0 and completed():
                training_done = True
                job.update(phase='complete', training_completed=True, training_exit_code=code)
                training = None
            else:
                tail = (RUN/'training.log').read_text(errors='replace')[-65536:]
                if ('CUDA error: an illegal memory access was encountered' in tail
                        and len(job['recoveries']) < 2 and (RUN/'last.pt').is_file()):
                    recovery = dict(attempt=len(job['recoveries'])+1, utc=now(),
                                    reason='CUDA illegal memory access', prior_exit_code=code,
                                    prior_status=status)
                    job['recoveries'].append(recovery)
                    # Resume validates source, data, split and normalization and
                    # restores optimizer/RNG; the previous checkpoint is retained.
                    write(RUN/f'recovery_{recovery["attempt"]}.json', recovery)
                    if logger is not None and logger.poll() is None:
                        logger.terminate()
                        try:
                            logger.wait(timeout=30)
                        except subprocess.TimeoutExpired:
                            logger.kill()
                            logger.wait(timeout=10)
                    logger = None
                    recovered_env = dict(env, CUDA_LAUNCH_BLOCKING='1')
                    training = launch(command(RUN, args.pose_only_state, resume=True),
                                      RUN/'training.log', recovered_env)
                    recovery['pid'] = training.pid
                    job.update(phase='recovering', training_pid=training.pid)
                    (RUN/'training.pid').write_text(str(training.pid)+'\n')
                    write(RUN/'job.json', job)
                    # Let resumed trainer truncate stale history before the logger
                    # opens it again. The next fresh status update releases it.
                    job['logger_after_status_mtime_ns'] = (RUN/'status.json').stat().st_mtime_ns
                else:
                    job.update(phase='failed', training_completed=False, training_exit_code=code)
                    write(RUN/'job.json', job)
                    return 1
        receipt = read(receipt_path)
        logger_complete = receipt.get('status') == 'complete' and receipt.get('sdk_finish_confirmed')
        logger_ready = all((RUN/name).is_file() for name in ['epochs.jsonl', 'config.json', 'dataset.json'])
        if 'logger_after_status_mtime_ns' in job:
            logger_ready &= (RUN/'status.json').stat().st_mtime_ns > job['logger_after_status_mtime_ns']
        if (logger_ready and not logger_complete and (logger is None or logger.poll() is not None)
                and logger_attempts < 3 and time.monotonic()-last_logger_launch >= 60):
            log_command = [str(LOGGER_PYTHON), '-u', str(LOGGER), '--run', str(RUN),
                           '--project', 'HumanEgo', '--name', 'ACT-grasp-nn_v5-ZED-RGB-DELTA-2000-20261027']
            logger = launch(log_command, RUN/'swanlab.log', env)
            logger_attempts += 1
            last_logger_launch = time.monotonic()
            (RUN/'swanlab.pid').write_text(str(logger.pid)+'\n')
        job['logger'] = dict(pid=logger.pid if logger else None, attempts=logger_attempts,
                             status=receipt.get('status'), url=receipt.get('url'))
        write(RUN/'job.json', job)
        if training_done:
            if not plots_done:
                with (RUN/'plots.log').open('ab') as stream:
                    result = subprocess.run([str(PYTHON), str(ROOT/'scripts/plot_our_data_act_results.py'),
                                             '--run', str(RUN), '--require-complete'],
                                            cwd=ROOT, env=env, stdout=stream, stderr=subprocess.STDOUT)
                job['plots_exit_code'] = result.returncode
                plots_done, finished_at = True, time.monotonic()
            if logger_complete or time.monotonic()-finished_at >= 600:
                write(RUN/'job.json', job)
                return 0
        time.sleep(15)


if __name__ == '__main__':
    try:
        raise SystemExit(main())
    except Exception as error:
        RUN.mkdir(parents=True, exist_ok=True)
        prior = read(RUN/'job.json')
        prior.update(phase='supervisor_failed', error_type=type(error).__name__, message=str(error))
        write(RUN/'job.json', prior)
        raise
