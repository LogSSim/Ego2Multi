"""Frozen data selection and training budgets for the 2,000-epoch study."""
from pathlib import Path

import setting49 as previous
from select49 import read, sha
from setting49 import (
    CALIBRATION, CONDITIONS, LEMON_CALIBRATED_R5, LEMON_PARENT, LEMON_SCENE, LEMON_SOURCE,
    MENAGERIE, PAPER, PAPER_PATHS, PAPER_RUNTIME, RED_BANK, RED_CODE, RED_DATA, RED_NATIVE, RED_NEW,
    RED_OLD, RED_OUT, REFERENCE_META, REPO, ROBOTS, RUNS, STACK_BANK, STACK_CODE, STACK_SOURCE,
    UPSTREAM, task_data,
)

CODE = Path(__file__).resolve().parent
OUT = Path("/opt/ego2multi/workspace/others/humanego/ego_49_1_2000ep_20261202")
PREVIOUS = previous.OUT
REPO_PATHS = (CODE, *previous.REPO_PATHS)
TASKS = ("stack", "lemon", "red")
METHODS = ("humanego", "ours")
EPOCHS = 2000
BATCH_SIZE = 64
HISTORICAL_STEPS = {"stack": 11328, "lemon": 9168, "red": 11712}
UPDATES_PER_EPOCH = {"stack": 37, "lemon": 35, "red": 38}
TRANSFER_GATE = 51
PHASES = ("pilot", "aligned", "final")


def checkpoint(task, method, phase="final"):
    if phase == "pilot":
        return previous.checkpoint(task, method)
    name = "latest.pt" if method == "humanego" else "policy.pt"
    return OUT / "weights" / phase / task / method / name


def training(task, method):
    return OUT / "fit" / task / method


def fixed_inputs_sha(task):
    return {
        "stack": "3c21f3fc6face9eb6763442ae674a9a971e1b5302e41acfcbcc216716ffdba47",
        "lemon": "d953a0cc8406365c8741447f643d723f91b2e93dde62a933f0b75849a55ad329",
        "red": "8082a866d902ce77499bb70f50e13036ec69250db8baec135a41bbe745010d7b",
    }[task]


def budget(task, phase):
    updates = UPDATES_PER_EPOCH[task]
    steps = {"pilot": 48 * updates, "aligned": HISTORICAL_STEPS[task], "final": EPOCHS * updates}[phase]
    return (steps + updates - 1) // updates, steps


def verified_checkpoint(task, method, phase="final"):
    path = checkpoint(task, method, phase)
    if phase == "pilot":
        return path, sha(path)
    receipt = read(path.parent / "verified.json")
    epoch, steps = budget(task, phase)
    if (receipt["phase"], receipt["epoch"], receipt["steps"], receipt["manifest_sha256"]) != (
            phase, epoch, steps, fixed_inputs_sha(task)):
        raise ValueError(f"Checkpoint receipt does not match {task}/{method}/{phase}")
    digest = sha(path)
    if receipt["sha256"] != digest:
        raise ValueError(f"Checkpoint bytes changed for {path}")
    return path, digest
