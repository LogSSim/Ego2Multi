"""Run the matched Lemon camera ablation with bounded parallel workers."""

import argparse
from collections import deque
from fractions import Fraction
import fcntl
import json
from pathlib import Path
import subprocess
import sys
import time


ROOT = Path('/opt/ego2multi/workspace/others/humanego/setting1_aligned_20261203/lemon')
RUNTIME = Path('/opt/ego2multi/workspace/code/HumanEgo/paired_settings_20261202/env_run.py')
ARMS = ('xarm7', 'panda', 'ur5e', 'arx_r5')
CONDITIONS = ('fixed', 'moved', 'fixed_screen', 'fixed_black')
VIEWS = ('single', 'dual')
SPANS = ((0, 24), (24, 48), (48, 72), (72, 100))


def read(path):
    return json.loads(path.read_text())


def write(path, value):
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value, indent=2) + '\n')
    temporary.replace(path)


def job_records():
    for condition in CONDITIONS:
        for robot in ARMS:
            for view in VIEWS:
                for first, stop in SPANS:
                    identity = (robot, condition, view, first, stop)
                    span = f'{first:03}-{stop:03}'
                    yield identity, ROOT / 'raw' / robot / condition / view / span


def check_receipt(identity, output):
    robot, condition, view, first, stop = identity
    stamp = read(output / 'receipt.json')
    expected = dict(robot=robot, view=view, condition=condition, first=first, stop=stop,
                    execution='early_native_pinch_release_wait', controller='official', table_guard='native_unchanged')
    if any(stamp[k] != v for k, v in expected.items()):
        raise ValueError(f'Unexpected cell receipt: {output}')


def run(capacity):
    planned = list(job_records())
    queue, finished, failed, live = deque(), [], [], {}
    for identity, path in planned:
        if (path / 'receipt.json').is_file():
            check_receipt(identity, path)
            finished.append(str(path))
        elif path.exists():
            raise FileExistsError(f'Existing incomplete path requires review: {path}')
        else:
            queue.append((identity, path))

    total = len(planned)
    while queue or live:
        for pid, (proc, gpu, identity, path) in list(live.items()):
            code = proc.poll()
            if code is None:
                continue
            del live[pid]
            if code == 0 and (path / 'receipt.json').is_file():
                check_receipt(identity, path)
                finished.append(str(path))
                print(f'Completed {path.relative_to(ROOT)} ({len(finished)}/{total})', flush=True)
            else:
                failed.append(dict(path=str(path), status=code))
                print(f'Failed {path.relative_to(ROOT)} code {code}', flush=True)

        while queue:
            active = {gpu: sum(v[1] == gpu for v in live.values()) for gpu in capacity}
            gpu = min(capacity, key=lambda g: Fraction(active[g], capacity[g]))
            if active[gpu] >= capacity[gpu]:
                break
            identity, path = queue.popleft()
            robot, condition, view, first, stop = identity
            tag = f'{robot}_{condition}_{view}_{first:03}-{stop:03}'
            command = [sys.executable, str(RUNTIME), 'lemon', str(gpu), str(ROOT / 'scripts/eval_lemon_setting1_aligned.py'),
                       '--robot', robot, '--view', view, '--condition', condition, '--first', str(first), '--stop', str(stop)]
            with (ROOT / 'logs' / f'{tag}.log').open('x') as stream:
                proc = subprocess.Popen(command, cwd=ROOT, stdin=subprocess.DEVNULL,
                                        stdout=stream, stderr=subprocess.STDOUT)
            live[proc.pid] = (proc, gpu, identity, path)
            print(f'Started {tag} on GPU {gpu} PID {proc.pid}', flush=True)

        write(ROOT / 'progress.json', dict(total=total, completed=len(finished), queued=len(queue), failures=failed,
                                           active=[dict(pid=pid, gpu=job[1], path=str(job[3])) for pid, job in live.items()]))
        if queue or live:
            time.sleep(4.)

    if failed:
        raise RuntimeError(f'{len(failed)} failed, keep the failed logs and raw paths for review')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--gpu0', type=int, default=12)
    parser.add_argument('--gpu3', type=int, default=4)
    args = parser.parse_args()
    capacity = {gpu: count for gpu, count in ((0, args.gpu0), (3, args.gpu3)) if count > 0}
    if not capacity or ROOT.resolve() != ROOT:
        parser.error('Require at least one GPU slot and the canonical isolated output path')
    with (ROOT / 'launch.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(capacity)


if __name__ == '__main__':
    main()
