"""Build the original HumanEgo inputs from the revised native roster."""

import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import ExitStack
import multiprocessing
from pathlib import Path

from train_setting2_arx import ARM_ORDER, ROOT, TASKS, positions, read, sha, write

OLD = Path("/opt/ego2multi/workspace/data/humanego/paired_settings_20261202")
HELPERS = {
    "lemon": ROOT / "lemon/scripts/prepare_lemon_setting2_arx.py",
    "red": ROOT / "red/scripts/prepare_red_arx_setting2.py",
    "stack": ROOT / "stack/scripts-v1/prepare_stack_setting2_arx.py",
}


def initialize_r5_pack(task):
    if task != "lemon":
        return
    import inspect
    import sys

    code = Path("/opt/ego2multi/workspace/code/HumanEgo")
    lemon = code / "lemon_right_rgbd_benchmark_20261130/preours"
    sys.path[:0] = [str(code/"lemon_arx_r5_20261201"), str(lemon/"two_head_marker_ict"), str(lemon/"ego_scene_v1")]
    from replay_dataset import Scene

    if "model" not in inspect.signature(Scene).parameters or not Path(inspect.getfile(Scene)).is_relative_to(lemon):
        raise RuntimeError("R5 Lemon pack requires the original model-aware native replay renderer")


def run(task, workers):
    import h5py
    import prepare_paired_humanego as backend

    root, source = positions(task)
    raw_path = source / "manifest.json"
    raw = read(raw_path)
    source_sha = sha(raw_path)
    proof = read(ROOT / task / "verified_corpus.json")
    if proof["manifest_sha256"] != source_sha:
        raise ValueError("Expected verified native camera pack source")
    helper = HELPERS[task].resolve(strict=True)
    config = dict(read(OLD / task / "four/paper_recipe.json"),
                  source=str(source), packed_data=str(root / "paper"), r5_paper_helper=str(helper))
    write(root / "paper_recipe.json", config)

    output = root / "paper"
    output.mkdir(exist_ok=True)
    stats = backend.fit_stats(config, source, raw["splits"]["train"])
    queues = defaultdict(list)
    for name in raw["splits"]["train"] + raw["splits"]["validation"]:
        with h5py.File(source / (name + ".h5"), "r") as file:
            label = file.attrs["robot"]
            label = label.decode() if isinstance(label, bytes) else str(label)
        if label not in ARM_ORDER:
            raise ValueError(f"Unexpected native source {name}/{label}")
        queues[label].append((config, name, stats, source, output, source_sha, raw["counts"][name]))

    # Keep original and R5 simulator module families isolated in spawned processes.
    with ExitStack() as contexts:
        context = multiprocessing.get_context("spawn")
        r5 = contexts.enter_context(ProcessPoolExecutor(max(1, workers // 3), mp_context=context,
                                                       initializer=initialize_r5_pack, initargs=(task,)))
        others = contexts.enter_context(ProcessPoolExecutor(max(1, workers - workers // 3), mp_context=context))
        pending = []
        for role, jobs in queues.items():
            pool = r5 if role == "arx_r5" else others
            pending.extend(pool.submit(backend.pack, job) for job in jobs)
        for i, item in enumerate(as_completed(pending), 1):
            name, windows = item.result()
            if i % 8 == 0 or i == len(pending):
                print(f"{task} HumanEgo pack {i}/{len(pending)}: {name} {windows}", flush=True)

    write(output / "dataset.json", dict(splits=raw["splits"], counts=raw["counts"],
          source_manifest_sha256=source_sha, normalization=stats, robots=list(ARM_ORDER),
          total_windows={key:sum(raw["counts"][i] for i in names) for key,names in raw["splits"].items()}))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("task", choices=TASKS)
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    if args.workers < 2:
        raise ValueError("Use at least two workers to isolate camera runtimes")
    run(args.task, args.workers)


if __name__ == "__main__":
    main()
