"""Evaluate the final HumanEgo model on the same placements as the previous baseline."""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import os
from pathlib import Path
import subprocess
import sys
import time


FORWARDED = ("scene", "calibration", "reset-episode", "menagerie", "native-grip-profiles", "young-pa")


def write_json(path, value):
    tmp = path.with_suffix(".partial")
    tmp.write_text(json.dumps(value, indent=2) + "\n")
    tmp.replace(path)


def check_pair(out, prior, limit):
    trial_file = out / "trials.json"
    trials = json.loads(trial_file.read_text())
    earlier = json.loads((prior / "trials.json").read_text())[:limit]
    actual = [(row["trial"], row["initial_xy_m"]) for row in trials]
    expected = [(row["trial"], row["initial_xy_m"]) for row in earlier]
    if len(trials) != limit or actual != expected:
        raise ValueError(f"The replay placements differ from the benchmark at {out}")
    return json.loads((out / "summary.json").read_text())


def evaluate(entry, args, gpu):
    robot, material, condition = (entry[k] for k in ("robot", "material", "condition"))
    key = f"{robot}/{material}/{condition}"
    prior = Path(entry["argv"][entry["argv"].index("--out") + 1])
    cell = args.out / key
    argv = [sys.executable, "-u", str(args.adapter), "--robot", robot, "--condition", condition,
            "--checkpoint", str(args.checkpoint), "--trials", str(args.trials)]
    for option in FORWARDED:
        flag = "--" + option
        if flag in entry["argv"]:
            argv += [flag, entry["argv"][entry["argv"].index(flag) + 1]]
    if (cell / "summary.json").exists():
        return key, check_pair(cell, prior, args.trials)
    if cell.exists():
        timestamp = time.strftime("%Y%m%d_%H%M%S")
        cell.rename(cell.with_name(f"{cell.name}_incomplete_{timestamp}"))
    cell.parent.mkdir(parents=True, exist_ok=True)
    log = args.out / "logs" / f"{robot}_{material}_{condition}.log"
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), CUDA_DEVICE_ORDER="PCI_BUS_ID")
    argv += ["--out", str(cell)]
    with log.open("w") as stream:
        result = subprocess.run(argv, env=env, stdout=stream, stderr=subprocess.STDOUT, check=False)
    if result.returncode:
        raise RuntimeError(f"{key} exited with status {result.returncode}; see {log}")
    summary = check_pair(cell, prior, args.trials)
    summary.update(placement_pairs_verified=args.trials, previous_protocol=str(prior), argv=argv, gpu=gpu)
    return key, summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("adapter", "baseline-execution", "checkpoint", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--gpus", type=int, nargs="+", required=True)
    parser.add_argument("--workers-per-gpu", type=int, default=5)
    parser.add_argument("--trials", type=int, default=100)
    parser.add_argument("--cell", action="append", default=[], help="Restrict to robot/material/condition")
    args = parser.parse_args()
    if not 1 <= args.trials <= 100:
        parser.error("Use 1–100 paired placements")
    records = json.loads(args.baseline_execution.read_text())["cells"]
    if args.cell:
        records = [r for r in records if "/".join(r[k] for k in ("robot", "material", "condition")) in args.cell]
        if len(records) != len(args.cell):
            parser.error("A requested cell has no previous baseline")
    if not records:
        parser.error("No baseline cells")
    (args.out / "logs").mkdir(parents=True, exist_ok=True)
    pools = [ThreadPoolExecutor(max_workers=args.workers_per_gpu) for _ in args.gpus]
    pending = {}
    results, errors = {}, {}
    try:
        for idx, entry in enumerate(records):
            lane = idx % len(pools)
            key = "/".join(entry[k] for k in ("robot", "material", "condition"))
            pending[pools[lane].submit(evaluate, entry, args, args.gpus[lane])] = key
        for future in as_completed(pending):
            key = pending[future]
            try:
                _, result = future.result()
                results[key] = result
                print(f"{key}: {result['success']}/{result['trials']}", flush=True)
            except (OSError, ValueError, RuntimeError) as error:
                errors[key] = str(error)
                print(errors[key], file=sys.stderr, flush=True)
            write_json(args.out / "execution.json", {"completed": results, "errors": errors,
                                                      "planned_cells": len(records)})
    finally:
        for pool in pools:
            pool.shutdown()
    if errors:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
