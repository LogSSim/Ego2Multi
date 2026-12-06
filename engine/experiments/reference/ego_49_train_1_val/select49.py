"""Select the same 49/1 replay IDs for both methods without splitting a source episode."""
import argparse
from collections import defaultdict
from hashlib import file_digest
import json
from pathlib import Path

import h5py
import numpy as np

from setting49 import ARCHIVES, task_data


def sha(path):
    with path.open("rb") as file:
        return file_digest(file, "sha256").hexdigest()


def read(path):
    return json.loads(path.read_text())


def write(path, data):
    partial = path.with_suffix(".partial")
    partial.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    partial.replace(path)


def source_id(name):
    return name.split("__", 1)[0]


def balanced(names, size, seed):
    sources = defaultdict(list)
    for name in names:
        sources[source_id(name)].append(name)
    rng = np.random.default_rng(seed)
    parents = list(rng.permutation(sorted(sources)))
    for source in parents:
        remaining = sorted(name for name in sources[source] if name != source)
        sources[source] = ([source] if source in sources[source] else []) + list(rng.permutation(remaining))
    result = []
    for round_index in range(max(map(len, sources.values()))):
        for parent in parents:
            if round_index < len(sources[parent]):
                result.append(str(sources[parent][round_index]))
            if len(result) == size:
                return result
    raise ValueError(f"Archive has fewer than {size} replays")


def build(task):
    origin = ARCHIVES[task]
    parent_json = origin / "manifest.json"
    manifest = read(parent_json)
    if manifest["robots"] != ["free_gripper"] or manifest["arm_conditioning"] != "free_gripper_one_hot_v1":
        raise ValueError(f"{origin} is not the expected free-gripper replay archive")
    partition = {role: balanced(manifest["splits"][role], cap, seed)
                 for role, cap, seed in (("train", 49, 611202), ("validation", 1, 611203))}
    parents = {role: sorted({source_id(name) for name in names}) for role, names in partition.items()}
    if set(parents["train"]) & set(parents["validation"]) or set(sum(parents.values(), [])) & set(manifest["held_out"]):
        raise ValueError("Source capture appears in multiple partitions")
    output = task_data(task)
    output.mkdir(parents=True, exist_ok=True)
    files = {}
    for role, names in partition.items():
        for name in names:
            original = (origin / (name + ".h5")).resolve(strict=True)
            link = output / original.name
            if link.is_symlink():
                if link.resolve() != original:
                    raise ValueError(f"Archive source changed for {name}")
            else:
                link.symlink_to(original)
            with h5py.File(original, "r") as replay:
                windows = len(replay["frames"])
                if len(replay["qpos"]) != len(replay["commands"]) + 1 or windows != manifest["counts"][name]:
                    raise ValueError(f"Broken replay record {name}")
            files[name] = dict(source_episode=source_id(name), sha256=sha(original), split=role, windows=windows)
    narrowed = dict(manifest, splits=partition, counts={name: info["windows"] for name, info in files.items()},
                    source_archive=str(origin), parent_manifest_sha256=sha(parent_json),
                    source_episode_split=parents, selection="capture-balanced sampling of qualified free-gripper replays",
                    training_and_validation_replays=files)
    write(output / "manifest.json", narrowed)
    print(task, {key: len(value) for key, value in partition.items()},
          "unique captures", {key: len(value) for key, value in parents.items()}, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tasks", nargs="+", choices=ARCHIVES)
    for task in parser.parse_args().tasks:
        build(task)
