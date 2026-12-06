"""Dispatch the matched 100-placement ALOHA adaptation and R5 transfer tests."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import fcntl
from itertools import product
import os
from pathlib import Path
from queue import Empty, Queue
import shlex
import subprocess
import threading
from time import monotonic

from run_native_suite import CONDITIONS, METHODS, load, paths
from transport import digest, json_write


def main(args):
    work, code = args.out, Path(__file__).resolve().parent
    assert work.resolve() == work and work.is_relative_to("/opt/ego2multi/workspace/others")
    assert len(load(args.bank)["placements"]) == 100
    logs = work / "logs"
    logs.mkdir(exist_ok=True, parents=True)
    source = load(args.source / "evaluation/comparison.json")
    methods = METHODS if args.branch == "all" else ("humanego",) if args.branch == "humanego" else ("single_fix", "ours")
    bank_hash = digest(args.bank)
    wrapper = code / "evaluate_adapt_stack.py"
    evaluator = code.parent / "native_sr100/evaluate_native_stack.py"
    hashes = dict(harness_sha256=digest(evaluator), wrapper_sha256=digest(wrapper))
    ready = Queue()
    for method, condition in product(methods, CONDITIONS):
        ready.put((method, condition))
    base, paper = map(lambda value: str(code) + ":" + value, paths())
    mode = ["--fit", str(work)] if args.robot == "aloha2" else ["--r5-assets", str(args.r5_assets)]
    if args.robot == "aloha2":
        assert load(work / "replay_gate.json")["training_qualified"]
        locations = dict(single_fix="ours_training/policy.pt", ours="ours_training/policy.pt",
                         humanego="humanego_training/latest.pt")
        weights = {method: digest(work / locations[method]) for method in methods}
    else:
        assert args.r5_assets and args.branch == "all"
        weights = {method: source["weights_sha256"][method] for method in methods}
    branch = args.branch
    run = dict(robot=args.robot, methods=methods, placements_sha256=bank_hash, weights_sha256=weights, **hashes)
    records = {}
    publication = threading.Lock()

    def publish(key, row):
        with publication:
            records[key] = row
            json_write(work / f"suite_{branch}.json", dict(**run, cells=records))

    def lane(gpu):
        while True:
            try:
                method, condition = ready.get_nowait()
            except Empty:
                return
            key = f"{args.robot}/{method}/{condition}"
            target = work / "evaluation" / key
            log = logs / (key.replace("/", "_") + ".log")
            count = target / "summary.json"
            cmd = [str(args.python), "-u", str(wrapper), *mode, "--source", str(args.source), "--bank", str(args.bank),
                   "--calibration", str(args.calibration), "--reference-scene", str(args.reference_scene),
                   "--robot", args.robot, "--method", method, "--condition", condition, "--out", str(target)]
            row = dict(command=cmd, output=str(target), log=str(log), gpu=gpu)
            if not count.is_file():
                env = dict(os.environ, PYTHONPATH=paper if method == "humanego" else base,
                           CUDA_VISIBLE_DEVICES=str(gpu), CUDA_DEVICE_ORDER="PCI_BUS_ID",
                           MUJOCO_GL="egl", PYOPENGL_PLATFORM="egl", MUJOCO_EGL_DEVICE_ID="0",
                           OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1",
                           LP_NUM_THREADS="2", HF_HUB_OFFLINE="1", WANDB_MODE="disabled")
                publish(key, dict(row, status="running"))
                start = monotonic()
                with log.open("a", buffering=1) as stream:
                    print(shlex.join(cmd), file=stream)
                    status = subprocess.run(cmd, cwd=work, env=env, stdout=stream, stderr=subprocess.STDOUT,
                                            check=False).returncode
                row.update(exit=status, seconds=round(monotonic() - start, 1))
            else:
                row.update(exit=0, reused=True)
            ok = not row["exit"] and count.is_file()
            if ok:
                result = load(count)
                assert (result["trials"], result["placements_sha256"], result["checkpoint_sha256"],
                        result["evaluator_sha256"]) == (100, bank_hash, weights[method], hashes["harness_sha256"])
                row.update(successes=result["successes"], lifted=result["lifted"])
            row.update(status="complete" if ok else "failed")
            publish(key, row)
            print(key, row["status"], row.get("successes"), row.get("seconds"), flush=True)

    with (work / f"evaluation_{branch}.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        gpus = [gpu for gpu in args.gpus for _ in range(args.lanes)]
        with ThreadPoolExecutor(max_workers=len(gpus)) as executor:
            for _ in executor.map(lane, gpus):
                pass
        complete = sum(row["status"] == "complete" for row in records.values())
        expected = len(methods) * len(CONDITIONS)
        json_write(work / f"execution_{branch}.json",
                   dict(**run, completed=complete, failed=expected - complete, cells=records))
    return int(complete != expected)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("out", "source", "bank", "calibration", "reference-scene", "python"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--robot", choices=("aloha2", "arx_r5"), required=True)
    parser.add_argument("--branch", choices=("all", "flow", "humanego"), required=True)
    parser.add_argument("--r5-assets", type=Path)
    parser.add_argument("--gpus", type=int, nargs="+", required=True)
    parser.add_argument("--lanes", type=int, default=3)
    raise SystemExit(main(parser.parse_args()))
