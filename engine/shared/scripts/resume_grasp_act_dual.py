#!/usr/bin/env python3
"""Adopt the live grasp ACT job and recover CUDA-illegal-access failures.

This supervisor never changes the trainer, models, data or hyperparameters.
Run only after the old supervisor has been stopped; the shared flock enforces it.
"""
from __future__ import annotations

from datetime import datetime, timezone
import fcntl
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / 'our_data/policy_data/act_training'
PYTHON = Path('/home/operator/anaconda3/envs/humanego/bin/python')
LOGGER_PYTHON = ROOT / 'our_data/robot_act_20261014/swanlab_logging/.venv/bin/python'
TRAINER = ROOT / 'scripts/train_our_data_act_rgb_standard.py'
LOGGER = ROOT / 'scripts/sync_our_data_act_swanlab.py'
WEIGHTS = Path('/home/operator/.cache/torch/hub/checkpoints/resnet18-f37072fd.pth')
TARGET = 2000
MAX_RECOVERIES = 2
CUDA_ERROR = 'CUDA error: an illegal memory access was encountered'


def now():
    return datetime.now(timezone.utc).isoformat()


def read(path, default=None):
    try:
        return json.loads(path.read_text())
    except (FileNotFoundError, json.JSONDecodeError):
        return {} if default is None else default


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(f'{path.name}.{os.getpid()}.tmp')
    temp.write_text(json.dumps(dict(value, updated_utc=now()), indent=2, ensure_ascii=False) + '\n')
    temp.replace(path)


def event(message):
    print(f'{now()} {message}', flush=True)


def process(pid):
    try:
        pid = int(pid)
        if pid <= 0:
            return None
        root = Path('/proc') / str(pid)
        stat = (root / 'stat').read_text().rsplit(')', 1)[1].split()
        if stat[0] in ('Z', 'X'):
            return None
        argv = [part.decode() for part in (root / 'cmdline').read_bytes().split(b'\0') if part]
        return dict(pid=pid, ppid=int(stat[1]), argv=argv,
                    name=(root / 'comm').read_text().strip())
    except (OSError, TypeError, ValueError, UnicodeDecodeError):
        return None


def matches(info, script, flag, value):
    if not info or str(script) not in info['argv']:
        return False
    argv = info['argv']
    return flag in argv and argv.index(flag) + 1 < len(argv) and argv[argv.index(flag) + 1] == str(value)


def matching_process(script, flag, value):
    found = []
    for entry in Path('/proc').iterdir():
        if not entry.name.isdigit():
            continue
        info = process(entry.name)
        if matches(info, script, flag, value) and info['name'] != 'pt_data_worker':
            found.append(info)
    # Forked DataLoader workers inherit argv. Exclude descendants of a matching
    # trainer as well as the usual named workers, without ever signalling them.
    ids = {item['pid'] for item in found}
    roots = [item for item in found if item['ppid'] not in ids]
    if len(roots) > 1:
        raise RuntimeError(f'Multiple matching processes for {value}: {[p["pid"] for p in roots]}')
    return roots[0] if roots else None


def checkpoint_epoch(path):
    # CPU-only metadata inspection in a short-lived process. mmap avoids copying
    # the optimizer tensors into this stdlib supervisor or allocating GPU memory.
    command = [str(PYTHON), '-c',
               'import json,sys,torch; c=torch.load(sys.argv[1],map_location="cpu",weights_only=False,mmap=True); print(json.dumps({"epoch":int(c["epoch"])}))',
               str(path)]
    result = subprocess.run(command, cwd=ROOT, text=True, capture_output=True, timeout=90)
    if result.returncode:
        raise RuntimeError(f'Cannot inspect checkpoint metadata: {path.name}')
    return int(json.loads(result.stdout)['epoch'])


def last_history(run):
    try:
        with (run / 'epochs.jsonl').open('rb') as stream:
            stream.seek(0, 2)
            size = stream.tell()
            stream.seek(max(0, size - 131072))
            rows = stream.read().splitlines()
        return json.loads(rows[-1]) if rows else {}
    except (OSError, ValueError):
        return {}


def complete(run):
    status = read(run / 'status.json')
    if status.get('status') != 'complete' or status.get('epoch') != TARGET:
        return False
    if last_history(run).get('epoch') != TARGET:
        return False
    if not all((run / filename).is_file() for filename in ['metrics.json', 'best.pt', 'last.pt']):
        return False
    metrics = read(run / 'metrics.json')
    if not all(key in metrics for key in ['validation', 'test', 'best_epoch']):
        return False
    return checkpoint_epoch(run / 'last.pt') == TARGET


def training_command(run, depth):
    command = [str(PYTHON), '-u', str(TRAINER), '--source', str(BASE / 'prepared_act/episodes'),
               '--output', str(run), '--epochs', str(TARGET), '--batch-size', '64',
               '--workers', '2', '--device', 'cuda:0', '--target-version', 'nn_v5',
               '--split-counts', '48', '1', '1', '--checkpoint-every', '20',
               '--backbone-weights', str(WEIGHTS)]
    if depth:
        command.append('--use-depth')
    return command + ['--resume']


def launch(command, log, env):
    with log.open('ab') as stream:
        return subprocess.Popen(command, cwd=ROOT, env=env, stdin=subprocess.DEVNULL,
                                stdout=stream, stderr=subprocess.STDOUT)


def log_tail(run, offset=0):
    try:
        with (run / 'training.log').open('rb') as stream:
            stream.seek(0, 2)
            size = stream.tell()
            stream.seek(max(offset, size - 131072))
            return stream.read().decode(errors='replace')
    except OSError:
        return ''


def recovery(run, mode, entry, state, env):
    attempts = int(state.get('attempts', 0))
    tail = log_tail(run, int(state.get('attempt_log_offset', 0)))
    if CUDA_ERROR not in tail or attempts >= MAX_RECOVERIES:
        return None
    if not (run / 'best.pt').is_file() or not (run / 'last.pt').is_file():
        raise RuntimeError(f'{mode} recovery requires preserved best.pt and last.pt')
    restart = checkpoint_epoch(run / 'last.pt')
    if not 0 < restart < TARGET:
        raise RuntimeError(f'{mode} invalid recovery checkpoint epoch: {restart}')
    attempt = attempts + 1
    folder = run / 'recovery' / f'attempt_{attempt:02d}_{datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")}'
    folder.mkdir(parents=True, exist_ok=False)
    for name in ['epochs.jsonl', 'status.json', 'job.json']:
        if (run / name).is_file():
            shutil.copy2(run / name, folder / name)
    (folder / 'failure_log_tail.txt').write_text(tail)
    command = training_command(run, mode == 'rgbd')
    offset = (run / 'training.log').stat().st_size
    launched_ns = time.time_ns()
    state.update(attempts=attempt, restart_checkpoint_epoch=restart,
                 attempt_log_offset=offset, launched_ns=launched_ns,
                 reason='CUDA illegal memory access', archive=str(folder), command=command)
    write(folder / 'recovery.json', state)
    write(run / 'recovery_state.json', state)
    # The trainer owns history truncation and restores RNG/optimizer from last.pt.
    # Mark recovery before launch so a fresh sidecar never sees a stale failure.
    write(run / 'job.json', dict(phase='recovering', training_completed=False,
                                target_epochs=TARGET, recovery_attempt=attempt,
                                restart_checkpoint_epoch=restart))
    recovered_env = dict(env, CUDA_LAUNCH_BLOCKING='1')
    child = launch(command, run / 'training.log', recovered_env)
    (run / 'training.pid').write_text(str(child.pid) + '\n')
    state['pid'] = child.pid
    write(run / 'recovery_state.json', state)
    entry.update(phase='recovering', pid=child.pid, command=command,
                 recovery_attempt=attempt, restart_checkpoint_epoch=restart,
                 cuda_launch_blocking=True, exit_code=None)
    event(f'{mode}: resumed checkpoint {restart} as PID {child.pid}, recovery {attempt}/{MAX_RECOVERIES}')
    return child


def fresh_history_ready(run, state):
    if not state.get('launched_ns'):
        return True
    try:
        status_path, history_path = run / 'status.json', run / 'epochs.jsonl'
        status = read(status_path)
        row = last_history(run)
        # Both files must have been rewritten by this launch. Waiting until a
        # complete resumed epoch prevents replay of the stale pre-crash tail.
        return (status_path.stat().st_mtime_ns >= state['launched_ns'] and
                history_path.stat().st_mtime_ns >= state['launched_ns'] and
                row.get('epoch') == status.get('epoch') and
                row.get('epoch', 0) > state['restart_checkpoint_epoch'])
    except OSError:
        return False


def logger_supervise(run, mode, entry, state, env, logger_state):
    receipt_path = BASE / 'swanlab_logging/runs' / run.name / 'sync_receipt.json'
    receipt = read(receipt_path)
    alive = matching_process(LOGGER, '--run', run)
    if alive:
        entry['logger'] = dict(phase='running', pid=alive['pid'], url=receipt.get('url'))
        (run / 'swanlab.pid').write_text(str(alive['pid']) + '\n')
        return False
    if receipt.get('status') == 'complete' and receipt.get('sdk_finish_confirmed'):
        entry['logger'] = dict(phase='complete', url=receipt.get('url'))
        return True
    if entry['phase'] == 'failed':
        entry['logger'] = dict(phase='training_failed', url=receipt.get('url'))
        return True
    if not fresh_history_ready(run, state):
        entry['logger'] = dict(phase='waiting_for_resumed_history', url=receipt.get('url'))
        return False
    if logger_state.get('attempts', 0) >= 3:
        entry['logger'] = dict(phase='retry_limit', url=receipt.get('url'), attempts=3)
        return True
    if time.monotonic() - logger_state.get('last_launch', -1000) < 60:
        entry['logger'] = dict(phase='retry_wait', url=receipt.get('url'))
        return False
    command = [str(LOGGER_PYTHON), '-u', str(LOGGER), '--run', str(run), '--project', 'HumanEgo',
               '--name', f'ACT-grasp-nn_v5-ZED-{mode.upper()}-2000-20261026']
    child = launch(command, run / 'swanlab.log', env)
    logger_state.update(attempts=logger_state.get('attempts', 0) + 1,
                        last_launch=time.monotonic(), child=child)
    (run / 'swanlab.pid').write_text(str(child.pid) + '\n')
    entry['logger'] = dict(phase='starting', pid=child.pid, url=receipt.get('url'),
                           attempts=logger_state['attempts'])
    event(f'{mode}: cloud sidecar started as PID {child.pid}')
    return False


def plot(run, env):
    with (run / 'plots.log').open('ab') as stream:
        result = subprocess.run([str(PYTHON), str(ROOT / 'scripts/plot_our_data_act_results.py'),
                                 '--run', str(run), '--require-complete'],
                                cwd=ROOT, env=env, stdout=stream, stderr=subprocess.STDOUT)
    return result.returncode


def main():
    lock = (BASE / 'supervisor.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    (BASE / 'supervisor.pid').write_text(str(os.getpid()) + '\n')
    env = dict(os.environ, PYTHONUNBUFFERED='1', OMP_NUM_THREADS='4', OPENBLAS_NUM_THREADS='1')
    job = read(BASE / 'job.json')
    job.update(phase='training', supervisor_pid=os.getpid(), recovery_supervisor=str(Path(__file__)),
               epochs_each=TARGET, split_counts=[48, 1, 1], simultaneous=True,
               source_version='nn_v5_smoothed', horizon=8)
    job.setdefault('runs', {})
    children, recovery_states, logger_states = {}, {}, {}
    for mode in ['rgb', 'rgbd']:
        run = BASE / f'nn_v5_zed_{mode}_official_2000'
        if not run.is_dir():
            raise RuntimeError(f'Missing existing run: {run}')
        entry = job['runs'].setdefault(mode, {})
        entry.update(directory=str(run), use_depth=mode == 'rgbd')
        state = read(run / 'recovery_state.json')
        recovery_states[mode], logger_states[mode] = state, {}
        live = matching_process(TRAINER, '--output', run)
        if live:
            children[mode] = None
            entry.update(phase='training', pid=live['pid'], adopted=True, exit_code=None)
            (run / 'training.pid').write_text(str(live['pid']) + '\n')
            event(f'{mode}: adopting live trainer PID {live["pid"]}')
        elif complete(run):
            entry.update(phase='complete', pid=None, training_completed=True)
        else:
            child = recovery(run, mode, entry, state, env)
            if child:
                children[mode] = child
            else:
                entry.update(phase='failed', pid=None, training_completed=False,
                             failure_reason='No recoverable CUDA-illegal-access failure, or recovery limit reached')
        write(run / 'job.json', dict(entry, target_epochs=TARGET))
    write(BASE / 'job.json', job)
    finished_since = None
    while True:
        for mode, entry in job['runs'].items():
            run = Path(entry['directory'])
            state = recovery_states[mode]
            child = children.get(mode)
            live = process(entry.get('pid'))
            if mode in children:
                if child is not None:
                    code = child.poll()
                    live = process(child.pid) if code is None else None
                else:
                    code = None
                if live and not matches(live, TRAINER, '--output', run):
                    raise RuntimeError(f'{mode} PID identity changed; refusing duplicate or signal')
                if live:
                    ready = fresh_history_ready(run, state)
                    entry['phase'] = 'training' if ready else 'recovering'
                    entry['training_status'] = read(run / 'status.json')
                elif complete(run):
                    entry.update(phase='complete', pid=None, training_completed=True, exit_code=code)
                    children.pop(mode)
                    event(f'{mode}: all {TARGET} epochs and held-out evaluation complete')
                else:
                    entry['exit_code'] = code
                    children.pop(mode)
                    recovered = recovery(run, mode, entry, state, env)
                    if recovered:
                        children[mode] = recovered
                    else:
                        entry.update(phase='failed', pid=None, training_completed=False,
                                     training_status=read(run / 'status.json'),
                                     failure_reason='Unrecoverable exit or CUDA recovery limit reached')
                        event(f'{mode}: training failed; preserved files require inspection')
            if entry['phase'] == 'complete' and 'plots_exit_code' not in entry:
                entry['plots_exit_code'] = plot(run, env)
            # Sidecar reads this small per-run status; publish before launching it.
            write(run / 'job.json', dict(entry, target_epochs=TARGET))
            logger_done = logger_supervise(run, mode, entry, state, env, logger_states[mode])
            entry['logger_supervision_done'] = logger_done
            # Reap sidecars that are our children; adopted ones are never waited on.
            if logger_states[mode].get('child'):
                logger_states[mode]['child'].poll()
        job['phase'] = ('training' if children else
                        'complete' if all(v['phase'] == 'complete' for v in job['runs'].values()) else 'failed')
        write(BASE / 'job.json', job)
        if not children:
            if finished_since is None:
                finished_since = time.monotonic()
            if (all(v.get('logger_supervision_done') for v in job['runs'].values()) or
                    time.monotonic() - finished_since >= 600):
                break
        time.sleep(10)
    return 0 if job['phase'] == 'complete' else 1


if __name__ == '__main__':
    try:
        raise SystemExit(main())
    except Exception as error:
        # Do not overwrite healthy trainer states or terminate adopted children.
        if not isinstance(error, BlockingIOError):
            write(BASE / 'recovery_supervisor_error.json', dict(phase='failed',
                  error_type=type(error).__name__, message=str(error), pid=os.getpid()))
        raise
