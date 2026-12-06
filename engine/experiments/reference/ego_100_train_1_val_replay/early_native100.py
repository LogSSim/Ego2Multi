"""Compare 49 and 100 replay checkpoints at the same early update count."""
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import csv
from datetime import datetime
import os
from itertools import product
from pathlib import Path
import shlex
import subprocess
import sys

import eval49 as legacy
import setting2000 as old
import setting100 as expanded
from select49 import read, write
from verify49 import core_trial, same_pose

BASE = expanded.OUT / "early_native"
METHOD = "ours"
PHASE = "aligned"


def trial(job):
    sample, task, robot, first = job
    bounds = f"{first:03d}-{first+20:03d}"
    place = BASE / str(sample) / task / robot / bounds
    place.parent.mkdir(parents=True, exist_ok=True)
    config = old if sample == 49 else expanded
    script, flags, paths, _, bank = legacy.invocation(task, robot, METHOD, "fixed", first, first+20, place)
    code = config.CODE / script.name.replace("49.py", "2000.py" if sample == 49 else "100.py")
    weight, _ = config.verified_checkpoint(task, METHOD, PHASE)
    if task == "red":
        flags[flags.index("--checkpoint")+1] = str(weight)
        flags[flags.index("--manifest")+1] = str(config.task_data(task) / "manifest.json")
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="3", CUDA_DEVICE_ORDER="PCI_BUS_ID", HF_HUB_OFFLINE="1",
               MUJOCO_GL="egl", PYOPENGL_PLATFORM="egl", MUJOCO_EGL_DEVICE_ID="0",
               OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", LP_NUM_THREADS="4",
               PYTHONDONTWRITEBYTECODE="1", EGO2000_PHASE=PHASE,
               PYTHONPATH=":".join(map(str, (*paths, *config.REPO_PATHS))))
    command = [sys.executable, "-u", str(code), *flags]
    if not (place / "summary.json").is_file():
        log = place.with_suffix(".log")
        for attempt in range(2):
            if place.exists():
                stamp = datetime.now().strftime("%H%M%S-%f")
                place.rename(place.with_name(place.name + ".incomplete-" + stamp))
            with log.open("a") as stream:
                print(shlex.join(command), file=stream, flush=True)
                rc = subprocess.run(command, cwd=expanded.OUT, env=env, stdout=stream, stderr=subprocess.STDOUT).returncode
            if rc == 0:
                break
        if rc:
            raise RuntimeError(f"Early native evaluator exited {rc}. See {log}")
    proof = legacy.qualify(place, first, first+20, weight, bank, METHOD, "fixed")
    current = read(place / "trials.json")
    source = old.OUT / "native" / task / robot / "ours/fixed" / bounds / "trials.json"
    for a, b in zip(current, read(source), strict=True):
        if a["trial"] != b["trial"] or not same_pose(core_trial(task, a), core_trial(task, b)):
            raise ValueError(f"Benchmark layout changed for {place}")
    print(sample, task, robot, bounds, f"{proof['successes']}/20", flush=True)
    return dict(sample=sample, task=task, robot=robot, first=first,
                successes=proof["successes"], trials=proof["trials"], lifted=proof["lifted"])


def write_results(records):
    grouped = defaultdict(lambda:[0, 0, 0])
    for row in records:
        key = tuple(row[name] for name in ("sample","task","robot"))
        for i, metric in enumerate(("successes","trials","lifted")):
            grouped[key][i] += row[metric]
    data = [dict(sample=k[0], task=k[1], robot=k[2], successes=v[0], trials=v[1], lifted=v[2])
            for k, v in sorted(grouped.items())]
    tmp = expanded.OUT / ".early_native_rates.partial"
    with tmp.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=data[0].keys())
        writer.writeheader()
        writer.writerows(data)
    tmp.replace(expanded.OUT / "early_native_rates.csv")


if __name__ == "__main__":
    full = [(n, task, robot, first)
            for first, task, robot, n in product(range(0,100,20), expanded.TASKS, expanded.ROBOTS, (49,100))]
    done = []
    with ThreadPoolExecutor(max_workers=20) as pool:
        for result in pool.map(trial, full):
            done.append(result)
            write_results(done)
    write(BASE / "complete.json", dict(trials=sum(x["trials"] for x in done), count=len(done)))
