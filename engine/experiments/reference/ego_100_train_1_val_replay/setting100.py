"""Frozen 100/1 replay configuration derived from the previous 49/1 study."""
from pathlib import Path

import setting2000 as original
from select49 import read, sha
from setting2000 import (
    BATCH_SIZE, CALIBRATION, CONDITIONS, EPOCHS, HISTORICAL_STEPS, LEMON_CALIBRATED_R5, LEMON_PARENT,
    LEMON_SCENE, LEMON_SOURCE, METHODS, MENAGERIE, PAPER_PATHS, PAPER_RUNTIME, PREVIOUS, RED_BANK, RED_CODE,
    RED_DATA, RED_NATIVE, RED_NEW, RED_OLD, RED_OUT, REFERENCE_META, REPO, ROBOTS, RUNS, STACK_BANK, STACK_CODE,
    STACK_SOURCE, TASKS, UPDATES_PER_EPOCH,
)

CODE = Path(__file__).resolve().parent
OUT = Path("/opt/ego2multi/workspace/others/humanego/ego_100_1_replay_20261202")
DATA = Path("/opt/ego2multi/workspace/data/humanego/ego_100_1_replay_20261202")
OLD = original.OUT
REPO_PATHS = (CODE, *original.REPO_PATHS)
PHASES = ("aligned", "matched", "final")
TRAIN_REPLAYS = 100


def task_data(task):
    return DATA / task


def training(task):
    return OUT / "fit" / task


def checkpoint(task, method, phase="final"):
    if method != "ours":
        raise ValueError("This study changes training-data count for the two-view model")
    return OUT / "weights" / phase / task / "policy.pt"


def fixed_inputs_sha(task):
    return read(task_data(task) / "data_receipt.json")["manifest_sha256"]


def budget(task, phase):
    data = read(task_data(task) / "data_receipt.json")
    updates = (data["training_windows"] + BATCH_SIZE - 1) // BATCH_SIZE
    steps = dict(aligned=HISTORICAL_STEPS[task], matched=UPDATES_PER_EPOCH[task] * EPOCHS,
                 final=updates * EPOCHS)[phase]
    return (steps + updates - 1) // updates, steps


def verified_checkpoint(task, method, phase="final"):
    path = checkpoint(task, method, phase)
    receipt = read(path.parent / "verified.json")
    epoch, steps = budget(task, phase)
    if (receipt["phase"], receipt["epoch"], receipt["steps"], receipt["manifest_sha256"]) != (
            phase, epoch, steps, fixed_inputs_sha(task)):
        raise ValueError(f"Unexpected checkpoint receipt for {task}/{phase}")
    digest = sha(path)
    if digest != receipt["sha256"]:
        raise ValueError(f"Checkpoint bytes changed for {path}")
    return path, digest
