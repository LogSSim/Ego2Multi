"""Run paired native retests with frozen weights and the original object layouts."""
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

from eval49 import qualify
from eval2000 import Shard, command
from replay_native import OUT
from select49 import sha, write
from setting2000 import CONDITIONS, METHODS, PAPER_PATHS, REPO_PATHS, ROBOTS, checkpoint

CODE = Path(__file__).resolve().parent
VARIANTS = {"red_reset": ("red", "red_retest.py"), "lemon_grasp": ("lemon", "lemon_retest.py"),
            "lemon_piper_grasp": ("lemon", "lemon_retest.py"),
            "lemon_xarm_lift": ("lemon", "lemon_retest.py"),
            "stack_remap": ("stack", "stack_retest.py"), "red_mount": ("red", "red_mount_retest.py")}


def run(job, variant, gpu):
    group = OUT / variant / job.robot / job.method / job.condition
    target = group / f"{job.first:03d}-{job.stop:03d}"
    group.mkdir(parents=True, exist_ok=True)
    _, args, paths, bank = command(job, target)
    script = CODE / VARIANTS[variant][1]
    weight = checkpoint(job.task, job.method)
    env_paths = (*paths, CODE, *REPO_PATHS)
    if job.method == "humanego":
        env_paths = (*PAPER_PATHS, *env_paths)
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), CUDA_DEVICE_ORDER="PCI_BUS_ID",
               MUJOCO_GL="egl", PYOPENGL_PLATFORM="egl", MUJOCO_EGL_DEVICE_ID="0",
               OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", LP_NUM_THREADS="4",
               HF_HUB_OFFLINE="1", PYTHONDONTWRITEBYTECODE="1", EGO2000_PHASE="final", EGO_RETEST_VARIANT=variant,
               PYTHONPATH=":".join(map(str, env_paths)))
    cmd = [sys.executable, "-u", str(script), *args]
    log = target.with_suffix(".log")
    receipt = target.with_suffix(".json")
    try:
        if not (target / "summary.json").is_file():
            for attempt in range(2):
                if target.exists():
                    stamp = datetime.now().strftime("%H%M%S-%f")
                    target.rename(target.with_name(target.name + ".incomplete-" + stamp))
                with log.open("a") as stream:
                    print(shlex.join(cmd), file=stream, flush=True)
                    code = subprocess.run(cmd, cwd=OUT, env=env, stdout=stream, stderr=subprocess.STDOUT).returncode
                if code == 0:
                    break
            if code:
                raise RuntimeError(f"Evaluator exit {code}. See {log}")
        result = qualify(target, job.first, job.stop, weight, bank, job.method, job.condition)
        if variant in ("red_reset", "red_mount"):
            folder = "red_mount_setup" if variant == "red_mount" else variant
            reset = OUT / folder / (job.robot + ".json")
            if job.method == "ours" and result["reset_adapter_sha256"] != sha(reset):
                raise ValueError("Used a different Red starting-state adjustment")
        write(receipt, dict(exit=0, summary=result))
        print(variant, job.robot, job.method, job.condition, job.first, f"{result['successes']}/{result['trials']}", flush=True)
        return True
    except Exception as error:
        write(receipt, dict(exit=1, error=str(error)))
        print(variant, job.robot, job.method, job.condition, job.first, str(error), flush=True)
        return False


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("variant", choices=VARIANTS)
    parser.add_argument("--robots", nargs="+", choices=ROBOTS, required=True)
    parser.add_argument("--methods", nargs="+", choices=METHODS, default=["ours"])
    parser.add_argument("--conditions", nargs="+", choices=CONDITIONS, default=["fixed"])
    parser.add_argument("--gpus", nargs="+", type=int, default=[0, 1, 2, 3])
    parser.add_argument("--lanes", type=int, default=2)
    parser.add_argument("--first", type=int, default=0)
    parser.add_argument("--stop", type=int, default=100)
    args = parser.parse_args()
    if not 0 <= args.first < args.stop <= 100 or args.first % 20 or args.stop % 20 or args.lanes < 1:
        parser.error("Use aligned 20-trial shards")
    task = VARIANTS[args.variant][0]
    queue = Queue()
    for first, robot, method, condition in product(range(args.first, args.stop, 20),
                                                   args.robots, args.methods, args.conditions):
        queue.put(Shard(task, method, "final", robot, condition, first, first + 20))

    def work(gpu):
        outcomes = []
        while True:
            try:
                job = queue.get_nowait()
            except Empty:
                return outcomes
            outcomes.append(run(job, args.variant, gpu))

    slots = args.gpus * args.lanes
    with ThreadPoolExecutor(max_workers=len(slots)) as pool:
        if not all(outcome for batch in list(pool.map(work, slots)) for outcome in batch):
            raise RuntimeError("One or more retest shards failed")


if __name__ == "__main__":
    main()
