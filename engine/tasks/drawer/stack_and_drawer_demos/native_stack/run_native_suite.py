"""Dispatch and resume the exact 48-cell, 4,800-trial H20 evaluation."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
import fcntl
from itertools import product
import json
import os
from pathlib import Path
from queue import Empty, Queue
import shlex
import subprocess
import threading
import time

from transport import digest, json_write


ROBOTS = ("xarm7", "aloha2", "panda", "ur5e")
METHODS = ("single_fix", "humanego", "ours")
CONDITIONS = ("fixed", "moved", "fixed_screen", "fixed_black")


def load(path):
    return json.loads(path.read_text())


def paths():
    if "STACK_NATIVE_PYTHONPATH" in os.environ:
        return os.environ["STACK_NATIVE_PYTHONPATH"], os.environ["STACK_HUMANEGO_PYTHONPATH"]
    code = Path(__file__).resolve().parent
    stack = code.parent
    project = stack.parent
    red = project / "red_block_bowl_flowmatching_20261130"
    lemon = project / "lemon_right_rgbd_benchmark_20261130" / "preours"
    bowls = project / "stack_bowls_20261130"
    paper = project / "humanego_paper_repro_20261130"
    base_paths = (code, stack, red, lemon / "two_head_marker_ict", lemon / "ego_scene_v1",
                  project / "red_block_bowl_20261130", bowls / "preours/stack_bowls",
                  bowls / "preours/two_head_marker_ict", bowls / "preours/ego_scene_v1",
                  bowls / "scripts", bowls, project / "repo")
    human_paths = (paper / "upstream/simulation", paper / "upstream/inference", paper / "upstream", paper,
                   *base_paths, Path("/opt/ego2multi/workspace/others/HumanEgo/runtime_matching"))
    return ":".join(map(str, base_paths)), ":".join(map(str, human_paths))


def main(args):
    work = args.out
    if work.resolve() != work or not work.is_relative_to("/opt/ego2multi/workspace/others"):
        raise ValueError(f"Noncanonical result directory {work}")
    work.mkdir(exist_ok=True, parents=True)
    with (work / "suite.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return dispatch(args)


def dispatch(args):
    bank = args.out / "placements.json"
    placements_sha = digest(bank)
    code = Path(__file__).with_name("evaluate_native_stack.py").resolve()
    source_comparison = load(args.source / "evaluation" / "comparison.json")
    assert len(load(bank)["placements"]) == 100
    base_path, paper_path = paths()
    work = args.out
    (work / "logs").mkdir(exist_ok=True)
    (work / "cells").mkdir(exist_ok=True)
    cells = list(product(CONDITIONS, ROBOTS, METHODS))
    queue = Queue()
    for cell in cells:
        queue.put(cell)
    shared = threading.Lock()
    states = {}
    run = dict(host="H20", input_trial=str(args.source), output=str(args.out),
               placements_sha256=placements_sha, evaluator_sha256=digest(code),
               cells_expected=len(cells), trials_per_cell=100, expected_rollouts=4800,
               gpu_slots={str(gpu): args.lanes_per_gpu for gpu in args.gpus})
    json_write(work / "suite_config.json", run)

    def publish(key, record):
        with shared:
            states[key] = record
            counts = {s: sum(row["status"] == s for row in states.values()) for s in ("running", "complete", "failed")}
            json_write(work / "suite_status.json", dict(expected=len(cells), **counts,
                                        cells={name: row["status"] for name, row in states.items()}))

    def lane(gpu):
        while True:
            try:
                condition, robot, method = queue.get_nowait()
            except Empty:
                break
            key = f"{robot}/{method}/{condition}"
            name = f"{robot}_{method}_{condition}"
            target = work / "evaluation" / key
            summary = target / "summary.json"
            log = work / "logs" / (name + ".log")
            cli = [str(args.python), "-u", str(code), "--source", str(args.source), "--bank", str(bank),
                   "--calibration", str(args.calibration), "--reference-scene", str(args.reference_scene),
                   "--robot", robot, "--method", method, "--condition", condition, "--out", str(target)]
            record = dict(robot=robot, method=method, condition=condition, gpu=gpu,
                          command=cli, log=str(log), output=str(target))
            if summary.is_file():
                saved = load(summary)
                if (saved["trials"], saved["placements_sha256"], saved["checkpoint_sha256"], saved["evaluator_sha256"]) == (
                        100, placements_sha, source_comparison["weights_sha256"][method], run["evaluator_sha256"]):
                    publish(key, dict(record, status="complete", exit=0, successes=saved["successes"], reused=True))
                    continue
                raise ValueError(f"Cannot reuse incompatible outputs from {target}")
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), CUDA_DEVICE_ORDER="PCI_BUS_ID",
                       PYTHONPATH=paper_path if method == "humanego" else base_path,
                       MUJOCO_GL="egl", PYOPENGL_PLATFORM="egl", MUJOCO_EGL_DEVICE_ID="0",
                       OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", LP_NUM_THREADS="2",
                       HF_HUB_OFFLINE="1", WANDB_MODE="disabled")
            start = time.monotonic()
            record["started"] = datetime.now().isoformat(timespec="seconds")
            publish(key, dict(record, status="running"))
            with log.open("a", buffering=1) as f:
                print(shlex.join(cli), file=f)
                result = subprocess.run(cli, env=env, cwd=work, stdout=f, stderr=subprocess.STDOUT, check=False)
            ok = result.returncode == 0 and summary.is_file() and load(summary)["trials"] == 100
            record.update(status="complete" if ok else "failed", exit=result.returncode,
                          wall_seconds=round(time.monotonic() - start, 1),
                          successes=load(summary)["successes"] if ok else None)
            json_write(work / "cells" / (name + ".json"), record)
            publish(key, record)
            print(key, record["status"], f"{record['wall_seconds']}s", record["successes"], flush=True)

    gpus = [i for i in args.gpus for _ in range(args.lanes_per_gpu)]
    with ThreadPoolExecutor(max_workers=len(gpus)) as executor:
        for _ in executor.map(lane, gpus):
            pass
    failures = [row for row in states.values() if row["status"] != "complete"]
    result = dict(**run, completed=len(states) - len(failures), failed=len(failures), cells=states)
    json_write(work / "execution.json", result)
    return int(bool(failures) or len(states) != len(cells))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for item in ("source", "out", "python", "calibration", "reference-scene"):
        parser.add_argument("--" + item, required=True, type=Path)
    parser.add_argument("--gpus", type=int, nargs="+", default=[0, 1, 2, 3])
    parser.add_argument("--lanes-per-gpu", type=int, default=3)
    raise SystemExit(main(parser.parse_args()))
