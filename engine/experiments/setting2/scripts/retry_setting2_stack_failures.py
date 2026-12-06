"""Rerun the Stack shards rejected by the scheduler before their rollout."""

from collections import Counter
import fcntl
import itertools
import subprocess

from run_setting2_arx_campaign import (ARM_ORDER, CONDITIONS, EVAL, METHODS, ROOT, SPANS, Cell, command,
                                       read, remove_stale_directory)


def retry():
    state = read(ROOT / 'progress.json')
    jobs = Counter(x['gpu'] for x in state['active'])
    cells = (Cell('stack', method, robot, condition, first, stop)
             for method, robot, condition, (first, stop) in itertools.product(METHODS, ARM_ORDER, CONDITIONS, SPANS))
    processes = []
    for cell in cells:
        key = f'stack/eval.{cell.tag}'
        if key not in state['failures'] or cell.receipt.is_file():
            continue
        if state['failures'][key]['missing'] != str(cell.receipt):
            raise ValueError(f'Unexpected scheduler failure record for {key}')
        remove_stale_directory(cell.path)
        mode = 'stack_paper' if cell.method == 'humanego' else 'stack'
        gpu = min(range(4), key=jobs.get)
        argv = command('stack', gpu, mode, EVAL['stack'], '--robot', cell.robot, '--method', cell.method,
                       '--condition', cell.condition, '--first', cell.first, '--stop', cell.stop, '--out', cell.path)
        log = ROOT / 'stack' / 'logs' / f'eval.{cell.tag}.bootstrap_retry.log'
        with log.open('x') as file:
            proc = subprocess.Popen(argv, cwd=ROOT / 'stack', stdout=file, stderr=subprocess.STDOUT,
                                    stdin=subprocess.DEVNULL)
        jobs[gpu] += 1
        processes.append((cell, proc, log))
        print(f'Retrying {key} on GPU {gpu} as {proc.pid}', flush=True)

    failures = []
    for cell, proc, log in processes:
        code = proc.wait()
        if code or not cell.receipt.is_file():
            failures.append(str(log))
        else:
            print(f'Retry sealed: {cell.receipt}', flush=True)
    if failures:
        raise RuntimeError('Retry failed, see ' + ', '.join(failures))


if __name__ == '__main__':
    with (ROOT / 'stack/bootstrap_retry.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        retry()
