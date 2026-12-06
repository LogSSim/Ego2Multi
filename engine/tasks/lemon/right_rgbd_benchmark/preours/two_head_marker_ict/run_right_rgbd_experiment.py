"""Prepare, train, and compare the right RGB-D policy against matched native-arm trials."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from hashlib import file_digest
import json
import os
from pathlib import Path
import subprocess
import time


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]


def read(path):
    return json.loads(path.read_text())


def write(path, values):
    temporary = path.with_suffix(".partial")
    temporary.write_text(json.dumps(values, indent=2, allow_nan=False)+"\n", encoding="utf-8")
    temporary.replace(path)


def sha(path):
    with path.open("rb") as file:
        return file_digest(file, "sha256").hexdigest()


def environment(gpu):
    return {**os.environ, "CUDA_DEVICE_ORDER": "PCI_BUS_ID", "CUDA_VISIBLE_DEVICES": str(gpu),
            "MUJOCO_GL": "egl", "PYOPENGL_PLATFORM": "egl", "MUJOCO_EGL_DEVICE_ID": "0",
            "LP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}


def run_stage(args, name, argv, gpu):
    status = args.run/"pipeline_status.json"
    write(status, dict(stage=name, state="running", argv=argv))
    print("START", name, flush=True)
    with (args.run/f"{name}.log").open("a", encoding="utf-8") as log:
        result = subprocess.run(argv, cwd=args.run, env=environment(gpu), stdout=log, stderr=subprocess.STDOUT)
    write(status, dict(stage=name, state="complete" if result.returncode == 0 else "failed",
                       argv=argv, returncode=result.returncode))
    print("END", name, result.returncode, flush=True)
    if result.returncode:
        raise SystemExit(result.returncode)


def switch(argv, option, value):
    argv[argv.index(option)+1] = str(value)


def evaluated_cell(args, reference, mode, gpu, checkpoint, checkpoint_hash):
    arm, material, method, condition = (reference[key] for key in ("robot", "material", "method", "condition"))
    directory = args.run/"eval"/arm/material/mode/condition
    key = "_".join((arm, material, mode, condition))
    status = args.run/"cells"/(key+".json")
    argv = list(reference["argv"])
    argv[next(i for i,arg in enumerate(argv) if arg.endswith("/eval_embodiment.py"))] = str(HERE/"eval_embodiment.py")
    switch(argv, "--checkpoint", checkpoint)
    switch(argv, "--out", directory)
    if mode == "depth_disabled":
        argv += ["--disable-right-depth"]
    log_path = args.run/"logs"/(key+".log")
    info = dict(robot=arm, material=material, mode=mode, condition=condition, out=str(directory), argv=argv, gpu=gpu)
    if status.is_file():
        completed = read(status)
        if completed.get("returncode") == 0 and completed.get("checkpoint_sha256") == checkpoint_hash:
            return completed
    if directory.exists():
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%f")
        directory.rename(directory.with_name(f"{directory.name}.previous-{stamp}"))
    start=time.monotonic()
    with log_path.open("a", encoding="utf-8") as log:
        process = subprocess.Popen(argv, cwd=args.run, env=environment(gpu), stdout=log, stderr=subprocess.STDOUT)
        write(status, dict(**info, state="running", pid=process.pid))
        code = process.wait()
    info.update(returncode=code, elapsed_s=round(time.monotonic()-start, 2))
    if code == 0:
        summary = read(directory/"summary.json")
        old = Path(reference["argv"][reference["argv"].index("--out")+1])
        protocol = read(old/"protocol.json")
        shared = ("inputs", "material", "robot_file", "wrist_tcp_pose", "native_grip_profile",
                  "long_axis", "xy_correction", "camera_views", "grip_actuator_force_range", "timestep_s",
                  "board_seed", "lemon_seed", "table_clearance_m", "contact_solref", "contact_solimp", "impratio")
        if (summary["checkpoint_sha256"] != checkpoint_hash
                or not all(summary[k] == protocol[k] for k in shared)
                or read(directory/"resets.json") != read(old/"resets.json")
                or summary["right_depth_enabled"] != (mode == "right_rgbd")
                or len(read(directory/"trials.json")) != 100
                or len(list(directory.glob("trace_*.npz"))) != 100):
            raise ValueError(f"Could not verify the matched rollout {key}")
        info.update(checkpoint_sha256=checkpoint_hash, trials=summary["trials"], successes=summary["successes"],
                    lifted=summary["lifted"], observation_count=summary["observation_count"])
    write(status, info)
    print("CELL", key, code, info.get("successes"), info["elapsed_s"], flush=True)
    return info


def evaluate(args, previous, checkpoint, checkpoint_hash):
    queue = []
    # Launch the masked RGB-D conditions early while keeping the matched clean and single views in the same run.
    priority = {"fixed_black": 0, "fixed_screen": 1, "moved": 2, "fixed": 3}
    for reference in sorted(previous, key=lambda r: (priority[r["condition"]], r["method"], r["robot"], r["material"])):
        mode = "right_rgbd" if reference["method"] == "dual_axis" else "new_single"
        queue.append((reference, mode))
    queue.extend((reference,"depth_disabled") for reference in previous
                 if reference["method"]=="dual_axis" and reference["condition"]=="fixed_black")
    if len(queue) != 72:
        raise ValueError("Expected 64 matched groups and eight black-patch depth ablations")
    status = args.run/"pipeline_status.json"
    write(status, dict(state="running", stage="closed_loop", cells=len(queue), checkpoint_sha256=checkpoint_hash))
    for folder in ("logs", "cells"):
        (args.run/folder).mkdir(exist_ok=True)
    results, errors = [], []
    with ThreadPoolExecutor(max_workers=args.eval_workers) as pool:
        running = {pool.submit(evaluated_cell, args, ref, mode, args.eval_gpus[i%len(args.eval_gpus)],
                               checkpoint, checkpoint_hash): (ref, mode) for i, (ref, mode) in enumerate(queue)}
        for job in as_completed(running):
            try:
                results.append(job.result())
            except Exception as error:
                ref, mode = running[job]
                errors.append(dict(robot=ref["robot"], material=ref["material"], condition=ref["condition"],
                                   mode=mode, error=repr(error)))
                print("CELL ERROR", errors[-1], flush=True)
    write(args.run/"execution.json", dict(cells=sorted(results, key=lambda r: (r["robot"], r["material"], r["mode"], r["condition"])), errors=errors))
    complete = len(results)==len(queue) and not errors and all(row["returncode"] == 0 for row in results)
    write(status, dict(state="complete" if complete else "failed", stage="closed_loop",
                       completed=sum(row["returncode"] == 0 for row in results), expected=len(queue),
                       checkpoint_sha256=checkpoint_hash))
    if not complete:
        raise SystemExit(1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("previous", "base-data", "data", "run", "simulation-python", "training-python"):
        parser.add_argument("--"+name, type=Path, required=True)
    parser.add_argument("--training-gpu", type=int, default=3)
    parser.add_argument("--eval-gpus", type=int, nargs="+", default=[2,3])
    parser.add_argument("--data-workers", type=int, default=16)
    parser.add_argument("--eval-workers", type=int, default=40)
    args = parser.parse_args()
    previous = read(args.previous/"trained"/"execution.json")
    if len(previous["cells"]) != 64 or previous["errors"] or any(row["returncode"] for row in previous["cells"]):
        raise ValueError("The original benchmark should have 64 complete groups")
    previous = previous["cells"]
    args.run.mkdir(parents=True, exist_ok=True)
    reference = previous[0]["argv"]
    prepare = ["nice", "-n", "12", str(args.simulation_python), "-u", str(HERE/"prepare_right_rgbd_embodiment.py"),
               "--base", str(args.base_data), "--out", str(args.data), "--metadata", str(ROOT/"reference_metadata.json"),
               "--workers", str(args.data_workers)]
    for name in ("--scene", "--calibration", "--menagerie"):
        prepare += [name, reference[reference.index(name)+1]]
    if not (args.data/"manifest.json").is_file():
        run_stage(args,"prepare",prepare,args.training_gpu)
    base, rgbd = (read(path/"manifest.json") for path in (args.base_data, args.data))
    if any(base[key] != rgbd[key] for key in ("splits", "counts", "positions", "profiles_sha256")):
        raise ValueError("RGB-D run must reuse the original trajectories and split")
    destination = args.run/"training"
    train = ["nice", "-n", "12", str(args.training_python), "-u", str(HERE/"train_embodiment_camera.py"),
             "--scratch-metadata", str(ROOT/"reference_metadata.json"), "--data", str(args.data),
             "--out", str(destination), "--epochs", "48", "--batch", "64"]
    state = destination/"status.json"
    if not state.is_file() or read(state).get("state") != "complete":
        run_stage(args,"training",train,args.training_gpu)
    training = read(state)
    checkpoint = destination/"policy.pt"
    if training["state"] != "complete" or training["steps"] != 9168 or training["sha256"] != sha(checkpoint):
        raise ValueError("New 48-epoch checkpoint is incomplete")
    evaluate(args, previous, checkpoint, training["sha256"])


if __name__ == "__main__":
    main()
