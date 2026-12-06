"""Train each ready native R5 task and launch its certified closed-loop trials."""

import argparse
from collections import Counter
from dataclasses import dataclass
import fcntl
import itertools
import os
from pathlib import Path
import subprocess
import time

from train_setting2_arx import ARM_ORDER, PAIR, ROOT, TASKS, positions, read, write

HOME_GPU = {"red": 0, "lemon": 1, "stack": 2}
RUNTIME = PAIR / "env_run.py"
SCRIPTS = ROOT / "scripts"
CONDITIONS = ("fixed", "moved", "fixed_screen", "fixed_black")
METHODS = ("humanego", "marker_single", "ours")
SPANS = ((0, 24), (24, 48), (48, 72), (72, 100))
EVAL = {
    "lemon": ROOT / "lemon/scripts/eval_setting2_lemon.py",
    "red": ROOT / "red/scripts/eval_setting2_red.py",
    "stack": ROOT / "stack/scripts-v1/eval_setting2_stack.py",
}


@dataclass(frozen=True)
class Cell:
    task: str
    method: str
    robot: str
    condition: str
    first: int
    stop: int

    @property
    def tag(self):
        return f"{self.robot}.{self.condition}.{self.method}.{self.first:03}-{self.stop:03}"

    @property
    def path(self):
        return ROOT / self.task / "eval" / self.robot / self.condition / self.method / f"{self.first:03}-{self.stop:03}"

    @property
    def receipt(self):
        return self.path / "receipt.json"


@dataclass
class Running:
    proc: subprocess.Popen
    kind: str
    task: str
    gpu: int
    label: str
    sealed: Path
    log: Path
    cell: Cell | None = None


def remove_stale_directory(path):
    if not path.exists():
        return
    target = path.parent / f"{path.name}.incomplete.{int(time.time())}"
    path.rename(target)
    print(f"Preserved interrupted trial output {target}", flush=True)


def command(task, gpu, mode, script, *args):
    return ["python3", str(RUNTIME), mode, str(gpu), str(script), *map(str, args)]


def run():
    all_cells = [Cell(task, method, robot, condition, first, stop)
                 for task, method, robot, condition, (first, stop) in
                 itertools.product(TASKS, METHODS, ARM_ORDER, CONDITIONS, SPANS)]
    active = {}
    failures = {}
    attempted = Counter()
    initial = [(task, ROOT / task) for task in TASKS]
    data = {task: positions(task) for task in TASKS}

    def adopt_logged(job, expected_argv):
        try:
            saved = read(job.log.with_suffix(".pid.json"))
            pid = saved["pid"]
            proc_file = Path(f"/proc/{pid}/cmdline")
            argv = [os.fsdecode(x) for x in proc_file.read_bytes().split(b"\0") if x]
        except (FileNotFoundError, KeyError, ProcessLookupError, PermissionError):
            return False
        return str(expected_argv[4]) in argv and argv[-len(expected_argv[4:]):] == expected_argv[4:]

    def launch(kind, task, gpu, label, sealed, argv, cell=None):
        key = (task, label)
        if key in failures or key in active or sealed.is_file():
            return False
        directory = ROOT / task / "logs"
        directory.mkdir(parents=True, exist_ok=True)
        log = directory / f"{label}.log"
        if cell is not None:
            remove_stale_directory(cell.path)
        if log.exists():
            log = directory / f"{label}.{int(time.time())}.retry.log"
        record = Running(None, kind, task, gpu, label, sealed, log, cell)
        if adopt_logged(record, argv):
            raise RuntimeError(f"Active process for {task}/{label} is outside this locked campaign")
        with log.open("x") as file:
            proc = subprocess.Popen(argv, cwd=ROOT / task, stdout=file, stderr=subprocess.STDOUT,
                                    stdin=subprocess.DEVNULL)
        record.proc = proc
        active[key] = record
        attempted[key] += 1
        write(log.with_suffix(".pid.json"), dict(pid=proc.pid, task=task, kind=kind, gpu=gpu))
        print(f"Started {task}/{label} GPU{gpu} PID{proc.pid}", flush=True)
        return True

    def needed(task, label, sentinel):
        return not sentinel.is_file() and (task, label) not in active and (task, label) not in failures

    while True:
        for key, job in list(active.items()):
            rc = job.proc.poll()
            if rc is None:
                continue
            del active[key]
            if rc or not job.sealed.is_file():
                failures[key] = {"exit": rc, "log": str(job.log), "missing": str(job.sealed)}
                print(f"Failed {job.task}/{job.label}, exit {rc}, see {job.log}", flush=True)
            else:
                print(f"Finished {job.task}/{job.label}", flush=True)

        for task, out in initial:
            raw = data[task][1] / "manifest.json"
            corpus = out / "verified_corpus.json"
            if raw.is_file() and needed(task, "verify_corpus", corpus):
                gpu = HOME_GPU[task]
                launch("preflight", task, gpu, "verify_corpus", corpus,
                       command(task, gpu, task, SCRIPTS / "train_setting2_arx.py", task, "corpus"))
            packed = data[task][0] / "paper/dataset.json"
            if corpus.is_file() and needed(task, "pack_paper", packed):
                gpu = HOME_GPU[task]
                launch("pack", task, gpu, "pack_paper", packed,
                       command(task, gpu, task + "_paper", SCRIPTS / "pack_setting2_arx.py", task, "--workers", 8))

        occupied = {j.gpu for j in active.values() if j.kind == "train"}
        consumers = Counter(j.gpu for j in active.values() if j.kind == "eval")
        for method in ("marker", "paper"):
            for task, out in initial:
                marker_source = out / "verified_corpus.json"
                source = data[task][0] / "paper/dataset.json" if method == "paper" else marker_source
                seal = out / f"{method}_ready.json"
                if not source.is_file() or not needed(task, f"train_{method}", seal):
                    continue
                spare = sorted(set(range(4)) - occupied,
                               key=lambda gpu: (consumers[gpu], gpu != HOME_GPU[task], gpu))
                if not spare:
                    continue
                gpu = spare[0]
                mode = task + "_paper_train" if method == "paper" else task + "_train"
                if launch("train", task, gpu, f"train_{method}", seal,
                          command(task, gpu, mode, SCRIPTS / "train_setting2_arx.py", task, method)):
                    occupied.add(gpu)

        rendering = {HOME_GPU[task] for task in TASKS if not (data[task][1] / "manifest.json").is_file()}
        caps = {gpu: (2 if gpu in occupied else 6 if gpu in rendering else 14) for gpu in range(4)}
        for cell in all_cells:
            if not needed(cell.task, "eval." + cell.tag, cell.receipt) or not EVAL[cell.task].is_file():
                continue
            model = ROOT / cell.task / ("paper_ready.json" if cell.method == "humanego" else "marker_ready.json")
            if not model.is_file():
                continue
            spare = [g for g in range(4) if consumers[g] < caps[g]]
            if not spare:
                break
            gpu = min(spare, key=lambda g: (consumers[g] / caps[g], g in occupied, g in rendering, g))
            mode = cell.task + "_paper" if cell.method == "humanego" else cell.task
            argv = command(cell.task, gpu, mode, EVAL[cell.task], "--robot", cell.robot,
                           "--method", cell.method, "--condition", cell.condition, "--first", cell.first,
                           "--stop", cell.stop, "--out", cell.path)
            if launch("eval", cell.task, gpu, "eval." + cell.tag, cell.receipt, argv, cell=cell):
                consumers[gpu] += 1

        completed = Counter((cell.task, cell.method) for cell in all_cells if cell.receipt.is_file())
        total = sum(completed.values())
        status = dict(evaluated_shards=total, expected_shards=len(all_cells),
                      cells={"/".join(key): n for key, n in completed.items()},
                      training_ready={task: {kind: (out / f"{kind}_ready.json").is_file()
                                             for kind in ("marker", "paper")} for task, out in initial},
                      active=[dict(task=j.task, kind=j.kind, label=j.label, gpu=j.gpu, pid=j.proc.pid)
                              for j in active.values()], failures={f"{a}/{b}": v for (a,b),v in failures.items()})
        write(ROOT / "progress.json", status)
        if total == len(all_cells) and not active:
            return
        if failures and not active:
            raise RuntimeError(f"Campaign paused at failed jobs: {status['failures']}")
        time.sleep(6)


if __name__ == "__main__":
    if ROOT.resolve() != ROOT:
        raise ValueError("Use the canonical Setting 2 experiment output root")
    with (ROOT / "campaign.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run()
