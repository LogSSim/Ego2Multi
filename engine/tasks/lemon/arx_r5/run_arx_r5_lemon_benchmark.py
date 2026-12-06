"""Qualify ARX R5 replay and run the paired rigid-lemon benchmark."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import sys
import time


CONDITIONS = ("fixed", "moved", "fixed_screen", "fixed_black")


def read(path):
    return json.loads(path.read_text())


def write(path, value):
    temporary = path.with_suffix(".partial")
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    temporary.replace(path)


def run_case(root, task):
    name, directory, argv, gpu = task
    start = time.monotonic()
    environment = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu))
    if not (directory / "summary.json").is_file():
        if directory.exists():
            stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%f")
            directory.rename(directory.with_name(f"{directory.name}.incomplete-{stamp}"))
        log = root / "logs" / (name + ".log")
        with log.open("a") as stream:
            proc = subprocess.run(argv, cwd=root, env=environment, stdout=stream, stderr=subprocess.STDOUT)
        if proc.returncode:
            raise RuntimeError(f"{name} exited {proc.returncode}, see {log}")

    summary = read(directory / "summary.json")
    trials = read(directory / "trials.json")
    if len(trials) != summary["trials"] or len(list(directory.glob("trace_*.npz"))) != len(trials):
        raise ValueError(f"Incomplete result for {name}")
    successes = sum(row["success"] for row in trials)
    if successes != summary.get("successes", summary.get("success")):
        raise ValueError(f"Success counts disagree for {name}")
    print(name, successes, "/", len(trials), flush=True)
    return dict(name=name, argv=argv, gpu=gpu, elapsed_s=round(time.monotonic() - start, 2),
                directory=str(directory), trials=trials, summary=summary, successes=successes)


def run_group(root, tasks):
    outputs, errors = [], []
    with ThreadPoolExecutor(max_workers=len(tasks)) as pool:
        jobs = {pool.submit(run_case, root, task): task[0] for task in tasks}
        for job in as_completed(jobs):
            try:
                outputs.append(job.result())
            except (ValueError, RuntimeError, OSError) as error:
                errors.append({"case": jobs[job], "error": str(error)})
    outputs.sort(key=lambda r: r["name"])
    return outputs, errors


def geometry_arguments(config):
    return ["--scene", config["scene"], "--calibration", config["calibration"],
            "--menagerie", config["menagerie"]]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    root = args.out
    (root / "logs").mkdir(parents=True, exist_ok=True)
    status = root / "status.json"
    config = read(args.config)
    waypoints = root / "waypoint_profiles.json"
    write(waypoints, {"arx_r5": config["waypoint_profile"]})
    wrapper = [sys.executable, "-u", config["wrapper"], "--arx-model", config["model"],
               "--mount-xyz", *map(str, config["mount_xyz"]), "--mount-yaw-deg", str(config["mount_yaw_deg"])]
    if config.get("reverse_jaws"):
        wrapper.append("--reverse-jaws")
    expected = [(r["trial"], r["initial_xy_m"]) for r in read(Path(config["reference_placements"]))]

    write(status, {"stage": "replay", "state": "running"})
    replay = []
    for first in range(0, 100, 25):
        name = f"replay-{first:02d}"
        directory = root / "replay" / name
        argv = [*wrapper, "replay_embodiment", *geometry_arguments(config), "--demonstration", config["demo"],
                "--waypoint-profiles", str(waypoints), "--first-trial", str(first), "--trials", str(first + 25),
                "--out", str(directory)]
        replay.append((name, directory, argv, 0))
    output, errors = run_group(root, replay)
    sorted_trials = sorted((row for run in output for row in run["trials"]), key=lambda row: row["trial"])
    successes = sum(row["success"] for row in sorted_trials)
    verified = [(row["trial"], row["initial_xy_m"]) for row in sorted_trials] == expected
    finite_physics = all(not any(row["numerical_warnings"]) for row in sorted_trials)
    passed = len(sorted_trials) == 100 and verified and finite_physics and successes >= 95 and not errors
    write(root / "replay_summary.json", dict(passed=passed, trials=len(sorted_trials), successes=successes,
          lifted=sum(r["lifted"] for r in sorted_trials), table_contacts=sum(r["gripper_table_contact"] for r in sorted_trials),
          verified_same_placements=verified, finite_physics=finite_physics, errors=errors,
          cases=[{k: v for k, v in run.items() if k != "trials"} for run in output]))
    if not passed:
        write(status, {"stage": "replay", "state": "failed", "successes": successes, "errors": errors})
        raise SystemExit(2)

    write(status, {"stage": "closed_loop", "state": "running", "expected": 12, "replay_successes": successes})
    tasks = []
    for condition in CONDITIONS:
        for method in ("humanego", "single_axis", "dual_axis"):
            name = f"{method}-{condition}"
            directory = root / "evaluation" / method / condition
            is_humanego = method == "humanego"
            entry = "eval_humanego_paper" if is_humanego else "eval_embodiment"
            checkpoint = config["humanego_checkpoint" if is_humanego else "marker_checkpoint"]
            argv = [*wrapper, entry, *geometry_arguments(config), "--reset-episode", config["demo"],
                    "--checkpoint", checkpoint, "--native-grip-profiles", str(waypoints),
                    "--condition", condition, "--trials", "100", "--out", str(directory)]
            if not is_humanego:
                argv.extend(["--method", method])
            gpu = config["gpus"][len(tasks) % len(config["gpus"])]
            tasks.append((name, directory, argv, gpu))
    results, errors = run_group(root, tasks)
    rows = []
    for cell in results:
        trials = cell.pop("trials")
        matches = [(r["trial"], r["initial_xy_m"]) for r in trials] == expected
        if len(trials) != 100 or not matches:
            errors.append({"case": cell["name"], "error": "Test placements differ from the reference"})
        rows.append(dict(cell, paired_placements_verified=matches, trials=len(trials),
                         lift_count=sum(r["lifted"] for r in trials),
                         contact_count=sum(r["two_finger_contact"] for r in trials),
                         table_contacts=sum(r["gripper_table_contact"] for r in trials)))
    write(root / "execution.json", dict(cells=rows, errors=errors, config=config))
    complete = len(rows) == 12 and not errors
    write(status, {"stage": "closed_loop", "state": "complete" if complete else "failed",
                   "completed": len(rows), "expected": 12, "errors": errors})
    if not complete:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
