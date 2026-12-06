"""Evaluate nested-100 policies without changing the original fixture placements."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import csv
from dataclasses import dataclass
from datetime import datetime
import fcntl
from itertools import product
import os
import shlex
import subprocess
import sys
import time

import eval49 as legacy
from select49 import read, sha, write
from setting100 import (
    CODE, CONDITIONS, OLD, OUT, PHASES, REPO_PATHS, ROBOTS, TASKS, budget, checkpoint, task_data,
    verified_checkpoint,
)
from virtual100 import bank_for
from verify49 import core_trial, same_pose

FREE = "free_gripper"
TRAINING_GPUS = dict(stack=0, red=1, lemon=2)


@dataclass(frozen=True)
class Job:
    phase: str
    task: str
    robot: str
    condition: str
    first: int

    @property
    def stop(self):
        return self.first + 20

    @property
    def output(self):
        base = (OUT / "virtual" / self.phase / self.task if self.robot == FREE
                else OUT / "native" / self.phase / self.task / self.robot)
        return base / self.condition / f"{self.first:03d}-{self.stop:03d}"

    @property
    def control(self):
        historical = "aligned" if self.phase == "aligned" else "final"
        base = (OLD / "virtual" / historical / self.task if self.robot == FREE
                else OLD / "native" / self.task / self.robot)
        return base / "ours" / self.condition / self.output.name

    @property
    def label(self):
        return str(self.output.relative_to(OUT))


def invocation(job, target, weight):
    if job.robot == FREE:
        flags = legacy.flags(task=job.task, method="ours", phase=job.phase, condition=job.condition,
                             first=job.first, stop=job.stop, out=target)
        return CODE / "virtual100.py", flags, (), bank_for(job.task)

    script, flags, paths, _, bank = legacy.invocation(job.task, job.robot, "ours", job.condition,
                                                        job.first, job.stop, target)
    if job.task == "red":
        flags[flags.index("--checkpoint") + 1] = str(weight)
        flags[flags.index("--manifest") + 1] = str(task_data("red") / "manifest.json")
    return CODE / script.name.replace("49.py", "100.py"), flags, paths, bank


def verify(job, weight, bank):
    row = legacy.qualify(job.output, job.first, job.stop, weight, bank, "ours", job.condition)
    reference = read(job.control / "summary.json")
    original = read(job.control / "trials.json")
    runs = read(job.output / "trials.json")
    for was, now in zip(original, runs, strict=True):
        if was["trial"] != now["trial"] or not same_pose(core_trial(job.task, was), core_trial(job.task, now)):
            raise ValueError(f"Initial layout changed in {job.label}")
    if job.robot == FREE and (row["phase"], row["training_steps"]) != (job.phase, budget(job.task, job.phase)[1]):
        raise ValueError(f"Unexpected checkpoint budget in {job.label}")
    return dict(trials=row["trials"], success=row["successes"], previous_success=reference["successes"],
                lifted=row.get("lifted", 0), checkpoint_sha256=row["checkpoint_sha256"])


def run(gpu, job, weight):
    target = job.output
    target.parent.mkdir(parents=True, exist_ok=True)
    script, flags, paths, bank = invocation(job, target, weight)
    if (target / "summary.json").is_file():
        return verify(job, weight, bank)
    commands = [sys.executable, "-u", str(script), *flags]
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), CUDA_DEVICE_ORDER="PCI_BUS_ID",
               MUJOCO_GL="egl", PYOPENGL_PLATFORM="egl", MUJOCO_EGL_DEVICE_ID="0",
               OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", LP_NUM_THREADS="4",
               HF_HUB_OFFLINE="1", PYTHONDONTWRITEBYTECODE="1", EGO2000_PHASE=job.phase,
               PYTHONPATH=":".join(map(str, (*paths, *REPO_PATHS))))
    log = target.with_suffix(".log")
    for attempt in range(2):
        if target.exists():
            stamp = datetime.now().strftime("%H%M%S-%f")
            target.rename(target.with_name(target.name + ".incomplete-" + stamp))
        with log.open("a") as stream:
            print(shlex.join(commands), file=stream, flush=True)
            rc = subprocess.run(commands, cwd=OUT, env=env, stdout=stream, stderr=subprocess.STDOUT).returncode
        if rc == 0:
            return verify(job, weight, bank)
    raise RuntimeError(f"Evaluation exited {rc} twice. See {log}")


def expected():
    groups = []
    for phase in PHASES:
        for task in TASKS:
            groups.extend((phase, task, FREE, c) for c in (CONDITIONS if phase != "aligned" else CONDITIONS[:1]))
            if phase != "aligned":
                groups.extend((phase, task, r, c) for r in ROBOTS
                              for c in (CONDITIONS if phase == "final" else CONDITIONS[:1]))
    return groups


def publish(rows, errors, blocked):
    packed = []
    exact = expected()
    for args in exact:
        shards = [rows.get(Job(*args, i)) for i in range(0, 100, 20)]
        available = [row for row in shards if row]
        if available:
            phase, task, robot, condition = args
            packed.append(dict(phase=phase, task=task, robot=robot, condition=condition,
                               training_steps=budget(task, phase)[1],
                               **{key: sum(r[key] for r in available)
                                  for key in ("trials", "success", "previous_success", "lifted")}))
    completed = len(rows) == 5 * len(exact)
    write(OUT / "evaluation_status.json", dict(complete=completed, completed_shards=len(rows),
          total_shards=len(exact) * 5, errors={j.label: v for j, v in errors.items()},
          blocked={f"{k[0]}/{k[1]}": v for k, v in blocked.items()}, cells=packed))
    if packed:
        path = OUT / "success_rates.csv"
        tmp = path.with_suffix(".part")
        with tmp.open("w", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=packed[0].keys())
            writer.writeheader()
            writer.writerows(packed)
        tmp.replace(path)


def main(spare_lanes, final_lanes):
    ready, rows, blocked, errors, active = {}, {}, {}, {}, {}
    groups = expected()
    with ThreadPoolExecutor(max_workers=final_lanes * 4) as pool:
        while True:
            changed = False
            for future, (job, gpu) in list(active.items()):
                if not future.done():
                    continue
                del active[future]
                try:
                    result = future.result()
                    rows[job] = result
                    write(job.output.with_suffix(".json"), dict(exit=0, result=result))
                    print(job.label, f"{result['success']}/{result['trials']}", flush=True)
                except Exception as error:
                    errors[job] = str(error)
                    write(job.output.with_suffix(".json"), dict(exit=1, error=str(error)))
                    print(job.label, str(error), flush=True)
                changed = True
            limits = {3: spare_lanes}
            for phase, task in product(PHASES, TASKS):
                key = (phase, task)
                code = OUT / f"{task}_train.exit"
                exited = code.read_text().strip() if code.is_file() else None
                if exited == "0":
                    limits[TRAINING_GPUS[task]] = final_lanes
                if key in ready or key in blocked:
                    continue
                weight = checkpoint(task, "ours", phase)
                if (weight.parent / "verified.json").is_file():
                    try:
                        ready[key] = verified_checkpoint(task, "ours", phase)[0]
                    except (OSError, ValueError, KeyError) as error:
                        blocked[key] = str(error)
                        changed = True
                elif exited:
                    blocked[key] = f"Training exited {exited} before publishing {phase}"
                    changed = True
            if len(limits) == 4:
                limits[3] = final_lanes
            queued = []
            reserved = {job for job, _ in active.values()}
            # Test the unobstructed free-gripper case before dispatching the paired native cases.
            ordered = sorted(groups, key=lambda cell: (cell[2] != FREE, cell[3] != "fixed"))
            for first, args in product(range(0, 100, 20), ordered):
                phase, task, robot, _ = args
                if (phase, task) not in ready:
                    continue
                if robot != FREE and any(Job(phase, task, FREE, "fixed", n) not in rows for n in range(0, 100, 20)):
                    continue
                job = Job(*args, first)
                if job not in reserved and job not in rows and job not in errors:
                    queued.append(job)
            occupancy = Counter(gpu for _, gpu in active.values())
            slots = [gpu for gpu, limit in limits.items() for _ in range(max(0, limit - occupancy[gpu]))]
            for gpu, job in zip(slots, queued):
                future = pool.submit(run, gpu, job, ready[job.phase, job.task])
                active[future] = job, gpu
            if changed or not (OUT / "evaluation_status.json").is_file():
                publish(rows, errors, blocked)
            if not active and len(ready) + len(blocked) == len(PHASES) * len(TASKS):
                publish(rows, errors, blocked)
                if len(rows) != len(groups) * 5:
                    raise RuntimeError("Incomplete cells. See evaluation_status.json")
                return
            time.sleep(2)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spare-lanes", type=int, default=12)
    parser.add_argument("--final-lanes", type=int, default=16)
    options = parser.parse_args()
    with (OUT / "evaluation.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        main(options.spare_lanes, options.final_lanes)
