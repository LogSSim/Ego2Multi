"""Dispatch disjoint SR100 trial ranges and reuse verified finished rollouts."""
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
import fcntl
from itertools import product
import os
from pathlib import Path
from queue import Queue, Empty
import subprocess
import sys

from select49 import read
from setting2000 import CONDITIONS, REPO_PATHS, TASKS

CODE = Path(__file__).resolve().parent
OUT = Path("/opt/ego2multi/workspace/others/humanego/ego_49_1_front_20261202")


def jobs():
    # Re-run a subset of the old two-view controls as a reproducibility check.
    for task, condition in product(("lemon", "red"), ("fixed", "fixed_black")):
        yield task, "repeat", condition, 0
    cells = [(task, "front", condition) for task, condition in product(TASKS, CONDITIONS)]
    cells += [(task, mode, "fixed_black") for task, mode in product(("lemon", "red"), ("pixels_masked", "pose_masked"))]
    for first in range(0, 100, 20):
        for task, mode, condition in cells:
            yield task, mode, condition, first


def run(gpu, job, robot=None, size=20):
    task, mode, condition, first = job
    stop = first + size
    base = OUT / mode / task if robot is None else OUT / ("native_check" if size != 20 else "native") / task / robot
    folder = base / condition / f"{first:03d}-{stop:03d}"
    folder.parent.mkdir(parents=True, exist_ok=True)
    script = "virtual_front.py" if robot is None else "native_front.py"
    args = [sys.executable, "-u", str(CODE / script), "--task", task, "--mode", mode,
            "--condition", condition, "--first", str(first), "--stop", str(stop), "--out", str(folder)]
    if robot is not None:
        args.extend(["--robot", robot])
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), CUDA_DEVICE_ORDER="PCI_BUS_ID", MUJOCO_GL="egl",
               PYOPENGL_PLATFORM="egl", MUJOCO_EGL_DEVICE_ID="0", OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
               MKL_NUM_THREADS="1", LP_NUM_THREADS="1", HF_HUB_OFFLINE="1", PYTHONDONTWRITEBYTECODE="1",
               PYTHONPATH=":".join(map(str, (CODE, *REPO_PATHS))))
    receipt = folder / "verified.json"
    for _ in range(2):
        if receipt.is_file():
            break
        if folder.exists():
            folder.rename(folder.with_name(folder.name + ".incomplete-" + datetime.now().strftime("%H%M%S-%f")))
        with folder.with_suffix(".log").open("a") as log:
            rc = subprocess.run(args, cwd=OUT, env=env, stdout=log, stderr=subprocess.STDOUT).returncode
        if rc:
            print(job, "exit", rc, flush=True)
    row = read(receipt)
    if (row["task"], row["mode"], row["condition"], row["first"], row["stop"]) != (*job[:3], first, stop):
        raise ValueError(f"Inconsistent shard {receipt}")
    print(task, mode, robot or "free", condition, first, row["successes"], "/", row["trials"], flush=True)
    return row


def main():
    work = Queue()
    for job in jobs():
        work.put(job)

    def drain(gpu):
        errors = []
        while True:
            try:
                job = work.get_nowait()
            except Empty:
                return errors
            try:
                run(gpu, job)
            except Exception as exc:
                print("failed", job, str(exc), flush=True)
                errors.append(job)

    with (OUT / "run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        slots = [0] * 2 + [1] * 2 + [2] * 2 + [3] * 12
        with ThreadPoolExecutor(max_workers=len(slots)) as pool:
            errors = [job for result in pool.map(drain, slots) for job in result]
    if errors:
        raise RuntimeError(f"Failed shards: {errors}")


if __name__ == "__main__":
    main()
