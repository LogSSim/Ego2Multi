"""Train fresh matched Setting 2 Marker-ICT and HumanEgo policies."""

import argparse
from collections import Counter
from hashlib import file_digest
import json
import os
from pathlib import Path
import sys

ROOT = Path("/opt/ego2multi/workspace/others/humanego/setting2_arx_20261203")
DATA = Path("/opt/ego2multi/workspace/data/humanego/setting2_arx_20261203")
PAIR = Path("/opt/ego2multi/workspace/code/HumanEgo/paired_settings_20261202")
META = PAIR.parent / "lemon_right_rgbd_benchmark_20261130/reference_metadata.json"
ARM_ORDER = ("xarm7", "arx_r5", "panda", "ur5e")
EXPECTED_COUNTS = {"train": 80, "validation": 16}
TASKS = ("red", "lemon", "stack")
EPOCHS = 48
BATCH = 64


def read(path):
    return json.loads(path.read_text())


def sha(path):
    with path.open("rb") as handle:
        return file_digest(handle, "sha256").hexdigest()


def write(path, value):
    if path.exists() and read(path) == value:
        return
    tmp = path.with_name(path.name + "." + str(os.getpid()) + ".partial")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def positions(task):
    root = DATA / task / "four_arx_r5"
    return root, root / "marker"


def _decode(attribute):
    return attribute.decode() if isinstance(attribute, bytes) else str(attribute)


def verify_corpus(source):
    import h5py
    import numpy as np

    manifest = read(source / "manifest.json")
    if list(manifest["robots"]) != list(ARM_ORDER) or manifest["arm_conditioning"] != "native_arm_one_hot_v1":
        raise ValueError("Expected the new four physically trained arms")
    if set(manifest["splits"]) != set(EXPECTED_COUNTS):
        raise ValueError("Unexpected replay splits")
    ids = [episode for entries in manifest["splits"].values() for episode in entries]
    if len(ids) != len(set(ids)) or any(Path(name).name != name for name in ids):
        raise ValueError("Duplicate or unsafe replay IDs")
    roles = {}
    files = {}
    for role, n in EXPECTED_COUNTS.items():
        body = Counter()
        for key in manifest["splits"][role]:
            path = source / (key + ".h5")
            with h5py.File(path, "r") as data:
                robot = _decode(data.attrs["robot"])
                if robot not in ARM_ORDER:
                    raise ValueError(f"Wrong native body in {path}: {robot}")
                body[robot] += 1
                frames = data["frames"][:]
                rank = 1 + ARM_ORDER.index(robot)
                tokens = data["ict"][:, :, 6]
                seen = np.asarray(data["mask"][:, :, 6]).astype(bool)
                one_hot = np.zeros(4)
                one_hot[rank - 1] = 1
                if (len(frames) != manifest["counts"][key] or len(frames) < 1
                        or not seen.all() or not (tokens[..., 0] == 5).all()
                        or not (tokens[..., 1:5] == one_hot).all()):
                    raise ValueError(f"Wrong native identity feature in {path}")
                if data["commands"].shape[0] + 1 != data["qpos"].shape[0]:
                    raise ValueError(f"Missing physical trace in {path}")
            files[key] = sha(path)
        if dict(body) != {arm: n for arm in ARM_ORDER}:
            raise ValueError(f"Unbalanced {role} cohort: {body}")
        roles[role] = dict(body)
    return manifest, roles, files


def canonical_manifest(root, source, manifest):
    from lemon_canonical_pinch import FREE_TCP_TO_PINCH_M, representation

    new = root / "marker_pinch"
    new.mkdir(parents=True, exist_ok=True)
    contract = representation()
    contract["native_tcp_to_pinch_m"] = {name: list(FREE_TCP_TO_PINCH_M) for name in ARM_ORDER}
    descriptor = dict(manifest, action_representation=contract,
                      source_marker_manifest_sha256=sha(source / "manifest.json"))
    if (new / "manifest.json").exists() and read(new / "manifest.json") != descriptor:
        raise ValueError("Different canonical training manifest exists")
    for split in manifest["splits"].values():
        for episode in split:
            link = new / f"{episode}.h5"
            original = source / link.name
            if link.is_symlink():
                if link.resolve() != original.resolve():
                    raise ValueError(f"Changed native data for {link}")
            elif link.exists():
                raise ValueError(f"Unexpected file in canonical source: {link}")
            else:
                link.symlink_to(original)
    write(new / "manifest.json", descriptor)
    return new, contract


def configure_canonical(trainer):
    import h5py
    import numpy as np
    from scipy.spatial.transform import Rotation

    from lemon_canonical_pinch import FREE_TCP_TO_PINCH_M, convert_split, tcp_targets_to_pinch

    def pinch_stats(path, episodes):
        xyz = []
        for episode in episodes:
            with h5py.File(path / f"{episode}.h5", "r") as data:
                board, commands = data["board_est"][:], data["commands"][:]
            rotations = Rotation.from_quat(commands[:, 3:7]).as_matrix()
            pinch = tcp_targets_to_pinch(commands[:, :3], rotations, FREE_TCP_TO_PINCH_M)
            xyz.append((pinch - board[:3, 3]) @ board[:3, :3])
        xyz = np.concatenate(xyz)
        if not np.isfinite(xyz).all() or np.any(xyz.std(axis=0) < 1e-5):
            raise ValueError("Invalid train-only canonical normalization")
        return dict(pos=dict(mean=xyz.mean(axis=0).tolist(), std=xyz.std(axis=0).tolist()))

    original_load = trainer.load_split
    def load_split(path, manifest, name, normalization=None):
        if normalization is None:
            raise ValueError("Expected scratch normalization for canonical targets")
        arrays = original_load(path, manifest, name, None)
        convert_split(arrays["y_action"].numpy(), arrays["ict"].numpy(), arrays["mask"].numpy(), *normalization)
        return arrays

    trainer.training_stats = pinch_stats
    trainer.load_split = load_split


def train_marker(task, marker, out, manifest, contract):
    import torch
    import train_embodiment_camera as trainer

    directory = out / "marker"
    directory.mkdir(parents=True, exist_ok=True)
    trainer.ARM_NAMES = ARM_ORDER
    if contract is not None:
        configure_canonical(trainer)
    roster = dict(trained_embodiments=list(ARM_ORDER),
                  arm_token_indices={name: 1+idx for idx, name in enumerate(ARM_ORDER)},
                  action_representation=contract)
    save = trainer.save_torch

    def save_with_roster(path, value):
        if Path(path).name == "policy.pt":
            value["experiment"].update(roster)
        save(path, value)

    trainer.save_torch = save_with_roster
    expected_train = sum(manifest["counts"][i] for i in manifest["splits"]["train"])
    expected_steps = EPOCHS * ((expected_train + BATCH - 1) // BATCH)
    target = directory / "policy.pt"
    status = directory / "status.json"
    if not status.is_file() or read(status).get("state") != "complete":
        sys.argv = ["train", "--data", str(marker), "--out", str(directory), "--epochs", str(EPOCHS),
                    "--batch", str(BATCH), "--scratch-metadata", str(META)]
        trainer.main()
    receipt = read(status)
    result = torch.load(target, map_location="cpu", weights_only=True)
    proof = result["experiment"]
    if (receipt["epoch"] != result["epoch"] or result["epoch"] != EPOCHS or result["steps"] != expected_steps
            or receipt["sha256"] != sha(target) or proof["initialization"] != "random"
            or proof["data_manifest_sha256"] != sha(marker / "manifest.json")
            or any(proof[key] != value for key, value in roster.items())):
        raise ValueError(f"Checkpoint provenance failed in {task}")
    write(out / "marker_ready.json", dict(task=task, checkpoint=str(target), sha256=sha(target),
          checkpoint_sha256=sha(target), robots=list(ARM_ORDER),
          manifest=str(marker/"manifest.json"), manifest_sha256=sha(marker/"manifest.json"),
          epochs=EPOCHS, steps=expected_steps, **roster))


def train_paper(task, source, out):
    import torch
    from matched_humanego_replay import train

    root, _ = positions(task)
    config = read(root / "paper_recipe.json")
    manifest_path = root / "paper" / "dataset.json"
    packed = read(manifest_path)
    original = read(source / "manifest.json")
    if (packed["splits"] != original["splits"] or packed["counts"] != original["counts"]
            or packed["source_manifest_sha256"] != sha(source / "manifest.json")):
        raise ValueError("HumanEgo packing differs from the verified native corpus")
    destination = out / "paper"
    status = destination / "status.json"
    if not status.is_file() or read(status).get("state") != "complete":
        train(config, EPOCHS, destination)
    receipt = read(status)
    protocol = read(destination / "training_protocol.json")
    target = destination / "latest.pt"
    saved = torch.load(target, map_location="cpu", weights_only=True)
    expected_steps = EPOCHS * ((packed["total_windows"]["train"] + BATCH - 1) // BATCH)
    if (saved["epoch"] != EPOCHS or saved["global_step"] != expected_steps or receipt["sha256"] != sha(target)
            or protocol["initialization"] != "random"
            or protocol["source_manifest_sha256"] != sha(source / "manifest.json")
            or protocol["packed_manifest_sha256"] != sha(manifest_path)):
        raise ValueError(f"HumanEgo checkpoint provenance failed in {task}")
    write(out / "paper_ready.json", dict(task=task, trained_embodiments=list(ARM_ORDER), checkpoint=str(target),
                                        sha256=sha(target), source_manifest_sha256=sha(source / "manifest.json"),
                                        checkpoint_sha256=sha(target), robots=list(ARM_ORDER),
                                        raw_marker_manifest_sha256=sha(source / "manifest.json"),
                                        dataset_manifest_sha256=sha(manifest_path), epochs=EPOCHS, steps=expected_steps))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("task", choices=TASKS)
    ap.add_argument("stage", choices=("corpus", "marker", "paper"))
    args = ap.parse_args()
    root, source = positions(args.task)
    out = ROOT / args.task
    out.mkdir(parents=True, exist_ok=True)
    os.chdir(out)
    if args.stage == "corpus":
        manifest, roles, files = verify_corpus(source)
        marker = source
        if args.task == "lemon":
            marker, _ = canonical_manifest(root, source, manifest)
        write(out / "verified_corpus.json", dict(task=args.task, roles=roles, manifest_sha256=sha(source/"manifest.json"),
              marker_manifest_sha256=sha(marker/"manifest.json"), native_h5_sha256=files))
        return
    proof = read(out / "verified_corpus.json")
    if proof["manifest_sha256"] != sha(source / "manifest.json"):
        raise ValueError("The training manifest changed after verification")
    if args.stage == "paper":
        train_paper(args.task, source, out)
        return
    marker = root / "marker_pinch" if args.task == "lemon" else source
    if proof["marker_manifest_sha256"] != sha(marker / "manifest.json"):
        raise ValueError("The Marker-ICT manifest changed after verification")
    manifest = read(marker / "manifest.json")
    train_marker(args.task, marker, out, manifest, manifest.get("action_representation"))


if __name__ == "__main__":
    main()
