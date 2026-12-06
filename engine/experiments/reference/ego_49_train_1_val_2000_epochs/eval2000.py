"""Schedule virtual and gated native rollouts for the matched 49/1 study."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
from dataclasses import dataclass
from datetime import datetime
import fcntl
from itertools import product
import os
from pathlib import Path
import shlex
import subprocess
import sys
import time

import eval49 as native
from select49 import write
from setting2000 import (
    CODE, CONDITIONS, METHODS, OUT, PAPER_PATHS, PHASES, REPO_PATHS, ROBOTS, TASKS, TRANSFER_GATE,
    budget, checkpoint, verified_checkpoint,
)
from virtual2000 import bank_for

SHARD_SIZE = 20
TESTS = 100
ATTEMPTS = 2
FREE = "free_gripper"


@dataclass(frozen=True)
class Shard:
    task: str
    method: str
    phase: str
    robot: str
    condition: str
    first: int
    stop: int

    @property
    def output(self):
        base = (OUT / "virtual" / self.phase / self.task if self.robot == FREE
                else OUT / "native" / self.task / self.robot)
        return base / self.method / self.condition / f"{self.first:03d}-{self.stop:03d}"

    @property
    def receipt(self):
        return self.output.with_suffix(".json")

    @property
    def label(self):
        return str(self.output.relative_to(OUT))


def command(job, out):
    if job.robot == FREE:
        script = CODE / "virtual2000.py"
        flags = native.flags(task=job.task, method=job.method, phase=job.phase, condition=job.condition,
                             first=job.first, stop=job.stop, out=out)
        return script, flags, (), bank_for(job.task)
    original, flags, paths, _, bank = native.invocation(
        job.task, job.robot, job.method, job.condition, job.first, job.stop, out)
    if job.task == "red":
        flags[flags.index("--checkpoint") + 1] = str(checkpoint(job.task, job.method, job.phase))
    return CODE / original.name.replace("49.py", "2000.py"), flags, paths, bank


def verify(job, target, weight, bank):
    result = native.qualify(target, job.first, job.stop, weight, bank, job.method, job.condition)
    if result.get("robot", job.robot) != job.robot or result.get("method", job.method) != job.method:
        raise ValueError("Evaluation used a different robot or method")
    result.update(robot=job.robot, method=job.method)
    if job.robot == FREE:
        if (result["phase"], result["task"], result["training_steps"]) != (
                job.phase, job.task, budget(job.task, job.phase)[1]):
            raise ValueError("Virtual evaluation used a different training budget")
        if (result["trial_start"], result["trial_stop"]) != (job.first, job.stop):
            raise ValueError("Virtual evaluation used a different trial range")
    return result


def run_shard(gpu, job, smoke=False):
    target = job.output if not smoke else OUT / "native_smoke" / job.task / job.robot / job.method
    target.parent.mkdir(parents=True, exist_ok=True)
    weight = checkpoint(job.task, job.method, job.phase)
    script, args, paths, bank = command(job, target)
    if (target / "summary.json").is_file():
        return verify(job, target, weight, bank)
    log = target.with_suffix(".log")
    paths = (*PAPER_PATHS, *paths, *REPO_PATHS) if job.method == "humanego" else (*paths, *REPO_PATHS)
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), CUDA_DEVICE_ORDER="PCI_BUS_ID",
               MUJOCO_GL="egl", PYOPENGL_PLATFORM="egl", MUJOCO_EGL_DEVICE_ID="0",
               OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
               LP_NUM_THREADS=os.environ.get("EGO2000_RENDER_THREADS", "1"),
               HF_HUB_OFFLINE="1", WANDB_MODE="disabled", PYTHONDONTWRITEBYTECODE="1",
               EGO2000_PHASE=job.phase, PYTHONPATH=":".join(map(str, paths)))
    cmd = [sys.executable, "-u", str(script), *args]
    for attempt in range(1, ATTEMPTS + 1):
        if target.exists():
            stamp = datetime.now().strftime("%H%M%S-%f")
            target.rename(target.with_name(target.name + ".incomplete-" + stamp))
        with log.open("a", buffering=1) as stream:
            print(f"attempt={attempt} gpu={gpu} " + shlex.join(cmd), file=stream)
            code = subprocess.run(cmd, cwd=OUT, env=env, stdout=stream, stderr=subprocess.STDOUT).returncode
        if code == 0:
            break
        print(job.label, f"attempt {attempt} exited {code}", flush=True)
    if code:
        raise RuntimeError(f"Evaluator exited {code}. See {log}")
    return verify(job, target, weight, bank)


def shards(task, method, phase, robot, condition):
    return [Shard(task, method, phase, robot, condition, first, min(first + SHARD_SIZE, TESTS))
            for first in range(0, TESTS, SHARD_SIZE)]


def cell_results(rows, task, method, phase, robot, condition):
    keys = shards(task, method, phase, robot, condition)
    finished = [rows[job] for job in keys if job in rows]
    if not finished:
        return None
    weight_hashes = {row["checkpoint_sha256"] for row in finished}
    bank_hashes = {row["placements_sha256"] for row in finished}
    if len(weight_hashes) != 1 or len(bank_hashes) != 1:
        raise ValueError(f"Inconsistent hashes within {task}/{method}/{phase}/{robot}/{condition}")
    tests = sum(row["trials"] for row in finished)
    successes = sum(row["successes"] for row in finished)
    return dict(task=task, method=method, phase=phase, robot=robot, condition=condition, trials=tests,
                successes=successes, successes_pct=round(100 * successes / tests, 2),
                lifted=sum(row.get("lifted", 0) for row in finished), training_steps=budget(task, phase)[1],
                checkpoint_sha256=weight_hashes.pop(), placements_sha256=bank_hashes.pop())


def gather(rows, native_modes):
    virtual = [(task, method, phase, FREE, condition)
               for task, method, phase, condition in product(TASKS, METHODS, PHASES, CONDITIONS)
               if phase == "final" or condition == "fixed"]
    physical = [(task, method, "final", robot, condition)
                for task, method, robot, condition in product(TASKS, METHODS, ROBOTS, CONDITIONS)
                if native_modes.get(task, {}).get("eligible")]
    summary = []
    for args in (*virtual, *physical):
        row = cell_results(rows, *args)
        if row is not None:
            summary.append(row)
    return summary


def gate(rows, task):
    rates = {method: cell_results(rows, task, method, "final", FREE, "fixed") for method in METHODS}
    if not all(value is not None and value["trials"] == TESTS for value in rates.values()):
        return None
    if len({value["placements_sha256"] for value in rates.values()}) != 1:
        raise ValueError(f"Gate methods used different {task} layouts")
    counts = {method: value["successes"] for method, value in rates.items()}
    return dict(eligible=max(counts.values()) >= TRANSFER_GATE, threshold_successes=TRANSFER_GATE,
                trial_count=TESTS, counts=counts,
                checkpoint_sha256={method: value["checkpoint_sha256"] for method, value in rates.items()})


def persist(rows, native_modes, failed, unavailable, complete=False):
    summary = gather(rows, native_modes)
    write(OUT / "evaluation_status.json", dict(complete=complete, finished_shards=len(rows),
          failed_shards={job.label: error for job, error in failed.items()},
          unavailable_checkpoints={"/".join(job): error for job, error in unavailable.items()},
          gate=native_modes, cells=summary))
    if summary:
        path = OUT / "success_rates.csv"
        temporary = path.with_suffix(".partial")
        with temporary.open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(summary[0]))
            writer.writeheader()
            writer.writerows(summary)
        temporary.replace(path)


def available_weights(ready, unavailable):
    for phase, task, method in product(PHASES, TASKS, METHODS):
        key = (phase, task, method)
        if key in ready or key in unavailable:
            continue
        path = checkpoint(task, method, phase)
        verification = path if phase == "pilot" else path.parent / "verified.json"
        if verification.is_file():
            try:
                ready[key] = verified_checkpoint(task, method, phase)
            except (KeyError, OSError, ValueError) as error:
                unavailable[key] = str(error)
        else:
            exit_path = OUT / f"{task}_{method}_train.exit"
            if exit_path.is_file() and exit_path.read_text().strip():
                unavailable[key] = f"Training exited {exit_path.read_text().strip()} before publishing {path}"


def round_robin(cells):
    for round_jobs in zip(*(shards(*cell) for cell in cells), strict=True):
        yield from round_jobs


def admitted(ready, native_modes, rows):
    # Nominal virtual cells take priority, followed by visual stress tests.
    for phase in ("final", "aligned", "pilot"):
        yield from round_robin((task, method, phase, FREE, "fixed")
                               for task, method in product(TASKS, METHODS)
                               if (phase, task, method) in ready)
    yield from round_robin((task, method, "final", FREE, condition)
                           for task, method, condition in product(TASKS, METHODS, CONDITIONS[1:])
                           if ("final", task, method) in ready)
    completed_virtual = []
    for task, decision in native_modes.items():
        if decision["eligible"]:
            cells = [cell_results(rows, task, method, "final", FREE, condition)
                     for method, condition in product(METHODS, CONDITIONS)]
            if all(row is not None and row["trials"] == TESTS for row in cells):
                completed_virtual.append(task)
    yield from round_robin((task, method, "final", robot, condition)
                           for task, method, robot, condition in product(completed_virtual, METHODS, ROBOTS, CONDITIONS))


def supervise(gpus, lanes, final_lanes):
    slots = [gpu for gpu, limit in zip(gpus, lanes, strict=True) for _ in range(limit)]
    ready, unavailable = {}, {}
    rows, failed, native_modes = {}, {}, {}
    active = {}
    expanded = False
    with ThreadPoolExecutor(max_workers=len(gpus) * final_lanes) as pool:
        while True:
            changed = False
            for future, (job, gpu) in list(active.items()):
                if not future.done():
                    continue
                del active[future]
                slots.append(gpu)
                try:
                    row = future.result()
                    rows[job] = row
                    write(job.receipt, dict(exit=0, summary=row))
                    print(job.label, f"{row['successes']}/{row['trials']}", flush=True)
                except Exception as error:
                    failed[job] = str(error)
                    write(job.receipt, dict(exit=1, error=str(error)))
                    print(job.label, str(error), flush=True)
                changed = True
            available_weights(ready, unavailable)
            final_keys = (("final", task, method) for task, method in product(TASKS, METHODS))
            if not expanded and all(key in ready or key in unavailable for key in final_keys):
                slots.extend(gpu for gpu, limit in zip(gpus, lanes, strict=True) for _ in range(final_lanes - limit))
                expanded = True
                print(f"Final checkpoints ready. Evaluation lanes per GPU: {final_lanes}", flush=True)
            for task in TASKS:
                if task in native_modes:
                    continue
                decision = gate(rows, task)
                if decision is not None:
                    native_modes[task] = decision
                    write(OUT / f"transfer_gate_{task}.json", decision)
                    print(task, "transfer gate", decision, flush=True)
                    changed = True
            reserved = {job for job, _ in active.values()}
            waiting = (job for job in admitted(ready, native_modes, rows)
                       if job not in rows and job not in failed and job not in reserved)
            for gpu in list(slots):
                job = next(waiting, None)
                if job is None:
                    break
                slots.remove(gpu)
                active[pool.submit(run_shard, gpu, job)] = job, gpu
            resolved = len(ready) + len(unavailable) == len(PHASES) * len(TASKS) * len(METHODS)
            if not active and resolved:
                complete = not failed and not unavailable and len(native_modes) == len(TASKS)
                persist(rows, native_modes, failed, unavailable, complete=complete)
                if not complete:
                    raise RuntimeError("Incomplete task cells. See evaluation_status.json")
                return
            if changed or not (OUT / "evaluation_status.json").is_file():
                persist(rows, native_modes, failed, unavailable)
            time.sleep(2)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpus", type=int, nargs="+", required=True)
    parser.add_argument("--lanes", type=int, nargs="+", default=[1])
    parser.add_argument("--final-lanes", type=int)
    parser.add_argument("--smoke-native", action="store_true")
    args = parser.parse_args()
    lanes = args.lanes * len(args.gpus) if len(args.lanes) == 1 else args.lanes
    final_lanes = args.final_lanes or max(lanes)
    if (len(lanes) != len(args.gpus) or min(lanes) < 1 or final_lanes < max(lanes)
            or len(set(args.gpus)) != len(args.gpus)):
        parser.error("Supply distinct GPU IDs and valid initial and final lane counts")
    if args.smoke_native:
        with ThreadPoolExecutor(max_workers=len(args.gpus) * 2) as pool:
            futures = []
            for idx, (task, method) in enumerate(product(TASKS, METHODS)):
                robot = "piper" if method == "humanego" else "arx_r5"
                job = Shard(task, method, "pilot", robot, "fixed", 0, 2)
                futures.append(pool.submit(run_shard, args.gpus[(idx // 2) % len(args.gpus)], job, True))
            for future in futures:
                result = future.result()
                print(result["robot"], result["trials"], result["successes"], flush=True)
        return
    with (OUT / "evaluation.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        supervise(args.gpus, lanes, final_lanes)


if __name__ == "__main__":
    main()
