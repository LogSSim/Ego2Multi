"""Schedule paired Stack shards on designated H20 GPUs."""

import argparse
from collections import deque
from dataclasses import dataclass
import itertools
from pathlib import Path
import subprocess
import time

from eval_stack_aligned_setting1 import CONDITIONS, ROBOTS, VIEWS


REPO = Path('/opt/ego2multi/workspace/code/HumanEgo/paired_settings_20261202')
RANGES = ((0, 32), (32, 64), (64, 100))


@dataclass(frozen=True)
class Slice:
    robot: str
    condition: str
    first: int
    stop: int

    @property
    def label(self):
        return f'{self.first:03d}-{self.stop:03d}'


def run(args):
    root = args.root.resolve(strict=True)
    logs = root / 'logs'
    logs.mkdir(exist_ok=True)
    runner = Path(__file__).with_name('eval_stack_aligned_setting1.py').resolve(strict=True)
    gpu_limits = dict((int(g), int(w)) for g, w in (item.split(':') for item in args.gpu_slots))
    if any(workers < 2 or workers % 2 for workers in gpu_limits.values()):
        raise ValueError('Each GPU must have at least two worker slots and an even slot count')
    queued = deque(Slice(robot, condition, first, stop)
                   for (first, stop), condition, robot in itertools.product(RANGES, CONDITIONS, ROBOTS))
    active = {}
    failures = []
    reused = 0
    completed = 0

    def launch(gpu, task, view, attempt):
        folder = root / 'cells' / task.robot / task.condition / view / task.label
        if (folder / 'receipt.json').exists() and attempt == 1:
            return False
        label = f'{task.robot}.{task.condition}.{view}.{task.label}'
        log_path = logs / f'{label}.try{attempt}.log'
        command = [
            'python3', str(REPO / 'env_run.py'), 'stack', str(gpu), str(runner),
            '--robot', task.robot, '--condition', task.condition, '--view', view,
            '--first', str(task.first), '--stop', str(task.stop), '--out', str(folder),
        ]
        with log_path.open('x') as file:
            worker = subprocess.Popen(command, stdout=file, stderr=subprocess.STDOUT, cwd=REPO)
        active[worker] = (gpu, task, view, attempt, folder, log_path)
        print('started', label, 'gpu', gpu, 'attempt', attempt, 'pid', worker.pid, flush=True)
        return True

    while queued or active:
        for worker, (gpu, task, view, attempt, folder, log_path) in list(active.items()):
            code = worker.poll()
            if code is None:
                continue
            active.pop(worker)
            if code == 0 and (folder / 'receipt.json').exists():
                completed += 1
                print('complete', completed + reused, 'of 96', task.robot, task.condition, view, task.label,
                      'gpu', gpu, flush=True)
            elif attempt < args.attempts:
                print('retry', task.robot, task.condition, view, task.label, 'exit', code, 'log', log_path, flush=True)
                launch(gpu, task, view, attempt + 1)
            else:
                failure = (task.robot, task.condition, view, task.label, code, str(log_path))
                print('failed', failure, flush=True)
                failures.append(failure)
        for gpu, limit in gpu_limits.items():
            free = limit - sum(item[0] == gpu for item in active.values())
            while queued and free >= len(VIEWS):
                task = queued.popleft()
                for view in VIEWS:
                    if launch(gpu, task, view, 1):
                        free -= 1
                    else:
                        reused += 1
        if active:
            time.sleep(3)

    if failures:
        raise RuntimeError(f'Aligned Stack shards failed after retry: {failures}')
    if completed + reused != 96:
        raise RuntimeError('Aligned Stack campaign did not reach 96 confirmed shards')
    print('Stack aligned campaign complete', completed, 'new and', reused, 'existing shards', flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, required=True)
    p.add_argument('--gpu-slots', action='append', required=True, help='GPU:parallel worker slots')
    p.add_argument('--attempts', type=int, default=2)
    run(p.parse_args())


if __name__ == '__main__':
    main()
