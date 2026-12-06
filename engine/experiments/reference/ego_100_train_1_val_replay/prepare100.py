"""Keep the original 49 training replays and add qualified trajectories."""
from collections import Counter
from hashlib import sha256
import argparse
from pathlib import Path

import h5py

from select49 import balanced, read, sha, source_id, write
from setting49 import ARCHIVES, task_data as old_data
from setting100 import TRAIN_REPLAYS, task_data


def fingerprint(file):
    with h5py.File(file, "r") as src:
        encoding = sha256(src["commands"][:].tobytes())
        encoding.update(src["qpos"][0].tobytes())
    return encoding.hexdigest()


def copy_old(task):
    original = old_data(task)
    manifest = read(original / "manifest.json")
    out = task_data(task)
    out.mkdir(parents=True, exist_ok=True)
    entries = dict(manifest["training_and_validation_replays"])
    for name, entry in entries.items():
        actual = (original / (name + ".h5")).resolve(strict=True)
        if sha(actual) != entry["sha256"]:
            raise ValueError(f"Changed input for the previous 49/1 benchmark: {name}")
        target = out / actual.name
        if not target.is_symlink():
            target.symlink_to(actual)
        if target.resolve() != actual:
            raise ValueError(f"Wrong source at {target}")
    return manifest, entries


def commit(task, old, entries, new_train, sources):
    names = [*old["splits"]["train"], *new_train]
    val = old["splits"]["validation"]
    if len(names) != TRAIN_REPLAYS or len(set(names)) != TRAIN_REPLAYS or len(val) != 1:
        raise ValueError("Expected 100 distinct train IDs and one old validation ID")
    train_sources = Counter(entries[i]["source_episode"] for i in names)
    val_sources = sorted(entries[i]["source_episode"] for i in val)
    if set(train_sources) & (set(val_sources) | set(old["held_out"])):
        raise ValueError("A capture would cross the fixed train/validation/test partition")
    out = task_data(task)
    manifest = dict(old, splits=dict(train=names, validation=val),
                    source_episode_split=dict(train=sorted(train_sources), validation=val_sources),
                    counts={name:info["windows"] for name,info in entries.items()},
                    training_and_validation_replays=entries, selection="nested 49 + 51 new physical replays",
                    expanded_sources=sources, parent_49_manifest_sha256=sha(old_data(task) / "manifest.json"))
    write(out / "manifest.json", manifest)
    write(out / "data_receipt.json", dict(task=task, train_replays=len(names), validation_replays=len(val),
          training_windows=sum(entries[name]["windows"] for name in names),
          validation_windows=sum(entries[name]["windows"] for name in val),
          training_captures=len(train_sources), train_replays_per_capture=dict(sorted(train_sources.items())),
          distinct_physical_train_traces=len({fingerprint(out / (name + ".h5")) for name in names}),
          additional_replays=list(new_train), same_validation=val[0],
          manifest_sha256=sha(out / "manifest.json"), parent_49_manifest_sha256=manifest["parent_49_manifest_sha256"]))
    print(task, read(out / "data_receipt.json"), flush=True)


def expand(task):
    origin = ARCHIVES[task]
    archive = read(origin / "manifest.json")
    if archive["robots"] != ["free_gripper"]:
        raise ValueError("Expected the original qualified free-gripper archive")
    old, entries = copy_old(task)
    names = archive["splits"]["train"]
    ordered = balanced(names, len(names), 611202)
    if ordered[:49] != old["splits"]["train"]:
        raise ValueError("Archive order differs from the original nested training split")
    out = task_data(task)
    seen = {fingerprint(out / (name + ".h5")) for name in old["splits"]["train"]}
    selected = []
    for name in ordered[49:]:
        source = (origin / (name + ".h5")).resolve(strict=True)
        identity = fingerprint(source)
        if identity in seen:
            continue
        with h5py.File(source, "r") as file:
            windows = len(file["frames"])
            if windows != archive["counts"][name] or len(file["qpos"]) != len(file["commands"]) + 1:
                raise ValueError(f"Wrong trajectory dimensions for {source}")
        destination = out / source.name
        if not destination.is_symlink():
            destination.symlink_to(source)
        if destination.resolve()!=source:
            raise ValueError(f"Wrong source at {destination}")
        entries[name] = dict(source_episode=source_id(name), sha256=sha(source), split="train", windows=windows,
                             physical_replay="certified archived replay")
        seen.add(identity)
        selected.append(name)
        if len(selected) == TRAIN_REPLAYS - 49:
            break
    commit(task, old, entries, selected, dict(archive=str(origin), manifest_sha256=sha(origin / "manifest.json")))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("task", choices=ARCHIVES)
    expand(cli.parse_args().task)
