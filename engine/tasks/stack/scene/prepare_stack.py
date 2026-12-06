"""Extract the recorded HEAD actions only after the complete native upload is verified."""
import argparse
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np

from transport import digest, json_write


def load_verified(data, out):
    gate = json.loads((out / "upload_verified.json").read_text())
    inventory = out / "transfer" / "inventory.json"
    entries = json.loads(inventory.read_text())["episodes"]
    if gate["status"] != "verified" or gate["source_inventory_sha256"] != digest(inventory):
        raise ValueError("The native upload receipt does not match the frozen inventory")
    if gate["destination"] != str(data) or [row["episode"] for row in gate["episodes"]] != list(entries):
        raise ValueError("The verified upload does not cover this dataset")
    for row in gate["episodes"]:
        files = entries[row["episode"]]["files"]
        if set(row["files"]) != set(files):
            raise ValueError(f"Incomplete five-file checksum receipt for {row['episode']}")
    return gate, entries


def split_for(out, names, inventory_sha):
    target = out / "split.json"
    names = list(names)
    order = np.random.default_rng(7).permutation(names[1:]).tolist()
    split = dict(train=[names[0], *order[5:]], validation=order[3:5], test=order[:3],
                 seed=7, source_inventory_sha256=inventory_sha)
    if target.is_file():
        if json.loads(target.read_text()) != split:
            raise ValueError("The source split differs from the existing experiment")
    else:
        json_write(target, split)
    return split


def action_receipt(out, row):
    name = row["episode"]
    folder = out / "actions" / name
    path, receipt = folder / "actions_marker_ours.npz", folder / "receipt.json"
    if path.is_file() and receipt.is_file():
        status = json.loads(receipt.read_text())
        if (status.get("verified_original_hdf5_sha256") == row["files"]["episode.hdf5"]["sha256"]
                and status["actions_sha256"] == digest(path)):
            return status
    return None


def prepare_episode(data, out, name):
    import cv2
    import h5py
    from prepare import action_labels, running_hawor
    from prepare_block import import_verified_head
    from new_skill_1118_remote_runtime import read

    cv2.setNumThreads(1)
    gate, entries = load_verified(data, out)
    row = next(row for row in gate["episodes"] if row["episode"] == name)
    if action_receipt(out, row) is not None:
        return
    capture = import_verified_head(out / "head_input" / name, out, entries[name])
    full_source = data / name / "episode.hdf5"
    if not os.path.samefile(out / "head_input" / name / "episode.hdf5", full_source):
        raise ValueError(f"The processing view is not linked to the verified source for {name}")
    action_labels(capture.parent, out, name, bootstrap=True)
    running_hawor(capture.parent, out, name)

    folder = out / "actions" / name
    actions = read(folder / "actions_marker_ours.npz")
    with h5py.File(full_source, "r") as file:
        frames = [json.loads(r) for r in file["frames"]]
    indexes = np.array([r["index"] for r in frames], dtype=np.int64)
    timestamps = np.array([r["head"]["image_timestamp_ns"] for r in frames], dtype=np.int64)
    np.testing.assert_array_equal(actions["frame_index"], indexes)
    np.testing.assert_array_equal(actions["head_image_timestamp_ns"], timestamps)
    valid = actions["action_valid"].astype(bool)
    rotations = actions["T_marker_grasp"][valid, :3, :3]
    if not len(rotations):
        raise ValueError(f"No valid extracted 1118 actions for {name}")
    np.testing.assert_allclose(rotations.transpose(0, 2, 1) @ rotations,
                               np.broadcast_to(np.eye(3), rotations.shape), atol=1e-5)
    np.testing.assert_allclose(np.linalg.det(rotations), np.ones(len(rotations)), atol=1e-5)
    label = actions["grasp_state"]
    if not np.isin(label, [0, 1]).all() or not np.isfinite(actions["T_marker_grasp"][valid]).all():
        raise ValueError(f"Invalid action labels or transforms for {name}")

    receipt = folder / "receipt.json"
    status = json.loads(receipt.read_text())
    status.update(verified_original_hdf5_sha256=row["files"]["episode.hdf5"]["sha256"],
                  original_frame_ids_equal=True, original_timestamps_equal=True,
                  largest_gap_ms=float(np.max(np.diff(timestamps)) / 1e6),
                  gaps_over_120ms=int(np.count_nonzero(np.diff(timestamps) > 120_000_000)))
    json_write(receipt, status)


def run_episode(data, out, episode, gpu):
    config = out / "yolo" / f"gpu{gpu}"
    config.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), YOLO_CONFIG_DIR=str(config),
               ULTRALYTICS_AUTOINSTALL="false", HF_HUB_OFFLINE="1")
    support = "/opt/ego2multi/workspace/code/HumanEgo/stack_bowls_20261130/dependencies:/opt/ego2multi/workspace/others/HumanEgo/runtime_matching"
    env["PYTHONPATH"] = env.get("PYTHONPATH", "") + ":" + support
    argv = [sys.executable, "-u", __file__, "--data", str(data), "--out", str(out), "--episode", episode]
    log_path = out / "logs" / f"{episode}_prepare.log"
    with log_path.open("a", buffering=1) as log:
        print(f"GPU {gpu}: {episode}", file=log)
        result = subprocess.run(argv, env=env, stdin=subprocess.DEVNULL, stdout=log,
                                stderr=subprocess.STDOUT, timeout=3600)
    if result.returncode:
        raise RuntimeError(f"Action preparation exited {result.returncode}, see {log_path}")


def prepare_batch(data, out, gpus):
    gate, entries = load_verified(data, out)
    split = split_for(out, entries, gate["source_inventory_sha256"])
    names = list(entries)
    records = {row["episode"]: row for row in gate["episodes"]}
    prepared = {ep for ep in names if action_receipt(out, records[ep]) is not None}
    failures = {}
    active = {}
    pending = [ep for key in ("train", "validation", "test") for ep in split[key] if ep not in prepared]

    def report():
        status = dict(total=len(names), prepared=len(prepared), processing={ep: gpu for ep, gpu in active.values()},
                      errors=failures, complete=not (pending or active))
        json_write(out / "action_status.json", status)
        print(json.dumps(status), flush=True)

    with ThreadPoolExecutor(max_workers=len(gpus)) as workers:
        while pending or active:
            slots = [gpu for gpu in gpus if gpu not in {slot for _, slot in active.values()}]
            if not (out / "hand_calibration.json").is_file():
                if not active and all(ep not in split["train"] for ep in pending):
                    failures.update({ep: "No usable training capture for hand calibration" for ep in pending})
                    pending.clear()
                    break
                slots = [] if active else slots[:1]
            for gpu in slots:
                if not pending:
                    break
                episode = pending.pop(0)
                active[workers.submit(run_episode, data, out, episode, gpu)] = episode, gpu
            report()
            complete, _ = wait(active, return_when=FIRST_COMPLETED)
            for job in complete:
                episode, gpu = active.pop(job)
                try:
                    job.result()
                    if action_receipt(out, records[episode]) is None:
                        raise ValueError(f"No valid action receipt for {episode}")
                    prepared.add(episode)
                except Exception as err:
                    failures[episode] = str(err)
    report()
    return split


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--gpus", type=int, nargs="+", default=[1, 2, 3])
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--episode")
    mode.add_argument("--split-only", action="store_true")
    args = parser.parse_args()
    if args.episode:
        prepare_episode(args.data, args.out, args.episode)
    elif args.split_only:
        gate, entries = load_verified(args.data, args.out)
        split_for(args.out, entries, gate["source_inventory_sha256"])
    else:
        with (args.out / "actions.lock").open("w") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            prepare_batch(args.data, args.out, args.gpus)


if __name__ == "__main__":
    main()
