"""Repeat the twelve audited ALOHA cells with their original evaluator commands."""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import fcntl
import os
from pathlib import Path
import shlex
import subprocess
from time import monotonic

from run_native_suite import CONDITIONS, METHODS, load, paths
from transport import digest, json_write


def evaluate(job):
    key, previous, bank, work, env, expected_evaluator = job
    command = list(previous["command"])
    if digest(Path(command[2])) != expected_evaluator:
        raise ValueError("The original evaluator source has changed")
    target = work / "evaluation" / key
    command[command.index("--bank") + 1] = str(bank)
    command[command.index("--out") + 1] = str(target)
    log = work / "logs" / (key.replace("/", "_") + ".log")
    start = monotonic()
    summary = target / "summary.json"
    if summary.is_file():
        saved = load(summary)
        assert saved["trials"] == 100 and saved["placements_sha256"] == digest(bank)
        assert saved["evaluator_sha256"] == expected_evaluator
        status = 0
    else:
        with log.open("a", buffering=1) as stream:
            print(shlex.join(command), file=stream)
            status = subprocess.run(command, cwd=work, env=env, stdout=stream,
                                    stderr=subprocess.STDOUT, check=False).returncode
    return key, dict(
        command=command, output=str(target), log=str(log), gpu=int(env["CUDA_VISIBLE_DEVICES"]),
        exit=status, complete=status == 0 and summary.is_file(), wall_seconds=round(monotonic() - start, 1))


def main(args):
    work = args.out
    assert work.is_relative_to("/opt/ego2multi/workspace/others") and work.resolve() == work
    bank = work / "placements.json"
    old_bank = args.prior / "placements.json"
    assert load(bank)["parent_placements_sha256"] == digest(old_bank)
    assert load(work / "model_verification.json")["known_pose_successes"] == 100
    previous = load(args.prior / "execution.json")
    base, paper = paths()
    (work / "logs").mkdir(exist_ok=True)
    records, jobs = {}, []
    keys = [f"aloha2/{method}/{condition}" for condition in CONDITIONS for method in METHODS]
    for i, key in enumerate(keys):
        earlier = previous["cells"][key]
        assert earlier["status"] == "complete" and earlier["exit"] == 0
        gpu = args.gpus[i % len(args.gpus)]
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), CUDA_DEVICE_ORDER="PCI_BUS_ID",
                   PYTHONPATH=paper if earlier["method"] == "humanego" else base,
                   MUJOCO_GL="egl", PYOPENGL_PLATFORM="egl", MUJOCO_EGL_DEVICE_ID="0",
                   OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", LP_NUM_THREADS="2",
                   HF_HUB_OFFLINE="1", WANDB_MODE="disabled")
        jobs.append((key, earlier, bank, work, env, previous["evaluator_sha256"]))
    with (work / "suite.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with ThreadPoolExecutor(max_workers=len(jobs)) as pool:
            for completed in as_completed([pool.submit(evaluate, job) for job in jobs]):
                key, row = completed.result()
                records[key] = row
                json_write(work / "suite_status.json", dict(expected=len(keys), cells=records))
                print(key, row["exit"], row["wall_seconds"], flush=True)
        failures = sum(not rec["complete"] for rec in records.values())
        json_write(work / "execution.json", dict(host="H20", output=str(work), prior=str(args.prior),
                   model="ALOHA 2 left arm only", trials_per_cell=100, cells=records, failed=failures,
                   completed=len(keys) - failures, placements_sha256=digest(bank),
                   evaluator_sha256=previous["evaluator_sha256"]))
    return int(bool(failures))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prior", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--gpus", type=int, nargs="+", default=[1, 2, 3, 0])
    raise SystemExit(main(parser.parse_args()))
