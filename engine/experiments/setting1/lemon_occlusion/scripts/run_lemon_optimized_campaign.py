"""Run the optimized matched Lemon evaluation on four H20 devices."""

import argparse
from collections import deque
from fractions import Fraction
import fcntl
import json
from pathlib import Path
import subprocess
import sys
import time


ROOT = Path('/opt/ego2multi/workspace/others/humanego/lemon_occlusion_optimized_20261203')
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
                    execution='native_ring_track_release', controller='official', table_guard='native_unchanged')
    if any(stamp[k] != v for k, v in expected.items()):
        raise ValueError(f'Unexpected cell receipt: {output}')


class ExistingWorker:
    def __init__(self, pid, output, identity):
        self.pid = pid
        self.output = output
        self.identity = identity

    def poll(self):
        try:
            command = Path(f'/proc/{self.pid}/cmdline').read_bytes().split(b'\0')
        except FileNotFoundError:
            command = []
        robot, condition, view, first, stop = self.identity
        flags = (b'--robot', robot.encode(), b'--view', view.encode(), b'--condition', condition.encode(),
                 b'--first', str(first).encode(), b'--stop', str(stop).encode())
        script = str(ROOT / 'scripts/eval_lemon_occlusion_optimized.py').encode()
        active = script in command and any(tuple(command[i:i+len(flags)]) == flags for i in range(len(command)))
        if active:
            return None
        return 0 if (self.output / 'receipt.json').is_file() else 1


def run(capacity):
    planned = list(job_records())
    queue, finished, failed, live = deque(), [], [], {}
    progress = ROOT / 'progress.json'
    previous = {item['path']: item for item in read(progress).get('active', [])} if progress.is_file() else {}
    for identity, path in planned:
        info = previous.get(str(path))
        if info is not None:
            proc = ExistingWorker(info['pid'], path, identity)
            if proc.poll() is None:
                live[proc.pid] = (proc, info['gpu'], identity, path)
                print(f'Adopted {path.relative_to(ROOT)} on GPU {info["gpu"]} PID {proc.pid}', flush=True)
                continue
        if (path / 'receipt.json').is_file():
            check_receipt(identity, path)
            finished.append(str(path))
            continue
        if path.exists():
            saved = ROOT / 'incomplete_retry' / path.relative_to(ROOT)
            saved.parent.mkdir(parents=True, exist_ok=True)
            if saved.exists():
                raise FileExistsError(f'Repeated incomplete shard: {path}')
            path.rename(saved)
            print(f'Preserved incomplete output at {saved.relative_to(ROOT)}', flush=True)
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
            command = [sys.executable, str(RUNTIME), 'lemon', str(gpu), str(ROOT / 'scripts/eval_lemon_occlusion_optimized.py'),
                       '--robot', robot, '--view', view, '--condition', condition, '--first', str(first), '--stop', str(stop)]
            logfile = ROOT / 'logs' / f'{tag}.log'
            if logfile.exists():
                logfile = logfile.with_suffix('.retry.log')
            with logfile.open('x') as stream:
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
    parser.add_argument('--per-gpu', type=int, default=12)
    args = parser.parse_args()
    capacity = {gpu: args.per_gpu for gpu in range(4)} if args.per_gpu > 0 else {}
    if not capacity or ROOT.resolve() != ROOT:
        parser.error('Require at least one GPU slot and the canonical isolated output path')
    with (ROOT / 'launch.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(capacity)


if __name__ == '__main__':
    main()
