"""Dispatch guarded, nonoverlapping SR100 shards over H20 GPUs."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from itertools import product
import os
from pathlib import Path
from queue import Empty, Queue
import shlex
import subprocess
import sys
import time

from select49 import read, sha, write
from setting49 import (
    CALIBRATION, CODE, CONDITIONS, LEMON_CALIBRATED_R5, LEMON_SCENE, LEMON_SOURCE, MENAGERIE, OUT,
    PAPER_PATHS, RED_BANK, RED_CODE, RED_DATA, RED_NATIVE, RED_NEW, RED_OLD, RED_OUT, REPO_PATHS, ROBOTS,
    RUNS, STACK_BANK, STACK_CODE, STACK_SOURCE, checkpoint, task_data,
)


def flags(**kwargs):
    return [part for name, value in kwargs.items() for part in ("--" + name.replace("_", "-"), str(value))]


def invocation(task, robot, method, condition, start, stop, target):
    weight = checkpoint(task, method)
    if task == "stack":
        r5 = STACK_CODE / "native_adaptation"
        bank = {"piper": OUT / "calibration/stack/placements.json",
                "arx_r5": RUNS / "stack_blocks_20261201/native_adaptation_20261201/arx_r5/placements.json"}.get(
                    robot, STACK_BANK / "placements.json")
        path = (r5,) if robot == "arx_r5" else ()
        args = flags(source=STACK_SOURCE, bank=bank, calibration=CALIBRATION, reference_scene=LEMON_SCENE / "reconstruction.json",
                     robot=robot, method=method, condition=condition, first=start, stop=stop, out=target)
        return CODE / "native_stack49.py", args, path, weight, bank
    if task == "red":
        r5_code = RED_CODE / "arx_r5_20261201"
        control_dir = {"arx_r5": RED_OUT / "arx_r5_20261201/control",
                       "piper": OUT / "calibration/red/control"}.get(robot, RED_OUT / "native_four_20261201/control")
        model_dir = {"arx_r5": RED_DATA / "arx_r5_20261201/models",
                     "piper": OUT / "calibration/red/models"}.get(robot, RED_DATA / "native_four_20261201/models")
        paths = (r5_code, RED_NATIVE) if robot == "arx_r5" else (RED_NATIVE, r5_code)
        args = flags(old=RED_OLD, new=RED_NEW, calibration=CALIBRATION, reference_scene=LEMON_SCENE / "reconstruction.json",
                     placements=RED_BANK, manifest=task_data("red") / "manifest.json", checkpoint=weight,
                     geometry=control_dir / "geometry.json", menagerie=MENAGERIE, models=model_dir,
                     robot=robot, method=method, condition=condition, trial_start=start, trial_stop=stop, out=target)
        return CODE / "native_red49.py", args, paths, weight, RED_BANK
    bank = OUT / "lemon_placements.json"
    paths = (LEMON_CALIBRATED_R5,) if robot == "arx_r5" else ()
    args = flags(robot=robot, method=method, condition=condition, first=start, stop=stop, out=target)
    return CODE / "native_lemon49.py", args, paths, weight, bank


def qualify(target, first, stop, weight, bank, method, condition):
    info = read(target / "summary.json")
    rows = read(target / "trials.json")
    if condition != info["condition"] or (info["checkpoint_sha256"], info["placements_sha256"]) != (sha(weight), sha(bank)):
        raise ValueError("Mismatched setting in shard result")
    if len(rows) != stop - first or len(rows) != info["trials"] or sum(row["success"] for row in rows) != info["successes"]:
        raise ValueError("Inconsistent trial and success counts")
    keys = [r.get("episode", r.get("trial")) for r in rows]
    if len(set(keys)) != len(rows):
        raise ValueError("Duplicate test ID in shard")
    if method == "ours" and not info.get("right_depth", info.get("right_depth_enabled", False)):
        raise ValueError("The Ours test must use right-side depth")
    return info


def run_shard(gpu, job, draining):
    task, robot, method, condition, first, stop = job
    key = "/".join(map(str, job))
    group = OUT / "eval" / task / robot / method / condition
    target = group / f"{first:03d}-{stop:03d}"
    group.mkdir(parents=True, exist_ok=True)
    log = group / (target.name + ".log")
    receipt = group / (target.name + ".json")
    began = time.monotonic()
    try:
        script, args, paths, weight, bank = invocation(*job, target)
        older = draining.get(str(target))
        while older:
            status = Path(f"/proc/{older}/stat")
            if not status.is_file() or (target / "summary.json").is_file():
                break
            try:
                if status.read_text().rsplit(")", 1)[1].strip().startswith("Z "):
                    break
            except FileNotFoundError:
                break
            time.sleep(2)
        if (target / "summary.json").is_file():
            result = qualify(target, first, stop, weight, bank, method, condition)
            if not receipt.is_file() or read(receipt)["exit"] != 0:
                write(receipt, dict(exit=0, output=str(target), result=result, collected_existing=True))
            return result
        if target.exists():
            stamp = datetime.now().strftime("%H%M%S-%f")
            target.rename(target.with_name(target.name + ".incomplete-" + stamp))
        paths = (*PAPER_PATHS, *paths, *REPO_PATHS) if method == "humanego" else (*paths, *REPO_PATHS)
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), CUDA_DEVICE_ORDER="PCI_BUS_ID",
                   MUJOCO_GL="egl", PYOPENGL_PLATFORM="egl", MUJOCO_EGL_DEVICE_ID="0",
                   OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", LP_NUM_THREADS="1",
                   HF_HUB_OFFLINE="1", WANDB_MODE="disabled", PYTHONDONTWRITEBYTECODE="1",
                   PYTHONPATH=":".join(map(str, paths)))
        cmd = [sys.executable, "-u", str(script), *args]
        with log.open("w", buffering=1) as stream:
            print(shlex.join(cmd), file=stream)
            exit_code = subprocess.run(cmd, cwd=OUT, env=env, stdout=stream, stderr=subprocess.STDOUT).returncode
        if exit_code:
            raise RuntimeError(f"Evaluator exited {exit_code}")
        result = qualify(target, first, stop, weight, bank, method, condition)
        write(receipt, dict(exit=0, gpu=gpu, seconds=time.monotonic() - began, output=str(target), result=result))
        print(key, f"{result['successes']}/{result['trials']}", flush=True)
        return result
    except Exception as error:
        write(receipt, dict(exit=1, gpu=gpu, seconds=time.monotonic() - began, error=str(error), log=str(log)))
        print(key, str(error), flush=True)
        return None


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--tasks", nargs="+", choices=("stack", "red", "lemon"), required=True)
    p.add_argument("--robots", nargs="+", choices=ROBOTS, required=True)
    p.add_argument("--methods", nargs="+", choices=("ours", "humanego"), required=True)
    p.add_argument("--gpus", type=int, nargs="+", required=True)
    p.add_argument("--lanes", type=int, default=4)
    p.add_argument("--first", type=int, default=0)
    p.add_argument("--stop", type=int, default=100)
    p.add_argument("--shard", type=int, default=20)
    p.add_argument("--retry-failed", action="store_true")
    p.add_argument("--draining", type=Path)
    args = p.parse_args()

    draining = read(args.draining) if args.draining else {}
    queue = Queue()
    paused = []
    for first in range(args.first, args.stop, args.shard):
        for task, condition, robot, method in product(args.tasks, CONDITIONS, args.robots, args.methods):
            stop = min(first + args.shard, args.stop)
            if args.retry_failed:
                prior = OUT / "eval" / task / robot / method / condition / f"{first:03d}-{stop:03d}.json"
                if not prior.is_file() or read(prior)["exit"] == 0:
                    continue
            job = (task, robot, method, condition, first, stop)
            target = OUT / "eval" / task / robot / method / condition / f"{first:03d}-{stop:03d}"
            if str(target) in draining:
                paused.append(job)
            else:
                queue.put(job)
    for job in paused:
        queue.put(job)

    def lane(gpu):
        while True:
            try:
                job = queue.get_nowait()
            except Empty:
                return
            run_shard(gpu, job, draining)

    lanes = [gpu for gpu in args.gpus for _ in range(args.lanes)]
    with ThreadPoolExecutor(max_workers=len(lanes)) as pool:
        list(pool.map(lane, lanes))


if __name__ == "__main__":
    main()
