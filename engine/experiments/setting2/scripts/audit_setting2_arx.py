"""Verify the revised ARX-inclusive Setting 2 train/test handoff and SR."""

import argparse
from collections import Counter
from functools import cache
from hashlib import file_digest
import itertools
import json
from pathlib import Path

from train_setting2_arx import ARM_ORDER, ROOT, TASKS

CONDITIONS = ("fixed", "moved", "fixed_screen", "fixed_black")
METHODS = ("humanego", "marker_single", "ours")
SPANS = ((0, 24), (24, 48), (48, 72), (72, 100))

ALIGNED = ROOT.parent / "setting1_aligned_20261203"
OLD_ROOTS = {"lemon": ROOT.parent / "lemon_occlusion_optimized_20261203/raw",
             "red": ALIGNED / "red/full", "stack": ALIGNED / "stack/cells"}
OLD_SPANS = {"stack": ((0, 32), (32, 64), (64, 100))}
RESET_KEYS = {
    "red": ("source_episode", "board_true", "planned_red_xy_m", "planned_bowl_xy_m",
            "red_initial_xyz_m", "bowl_initial_xyz_m", "occluder"),
    "stack": ("source_episode", "board_true", "red_initial_xyz_m", "green_initial_xyz_m", "occluder"),
}


def read(path):
    return json.loads(path.read_text())


def sha(path):
    with path.open("rb") as file:
        return file_digest(file, "sha256").hexdigest()


@cache
def previous_trials(task, robot, condition):
    previous = OLD_ROOTS[task] / robot / condition / "dual"
    rows = []
    for first, stop in OLD_SPANS.get(task, SPANS):
        rows.extend(read(previous / f"{first:03}-{stop:03}" / "trials.json"))
    if [row["trial"] for row in rows] != list(range(100)):
        raise ValueError(f"Setting 1 comparison must contain trials 0–99: {previous}")
    return previous, rows


def physical_pair(task, robot, condition, rows):
    previous, old = previous_trials(task, robot, condition)
    for trial in rows:
        old_trial = old[trial["trial"]]
        for key in ("trial", "episode", "initial_xy_m", "settled_xyz_m"):
            if key in old_trial and (key not in trial or trial[key] != old_trial[key]):
                raise ValueError(f"Setting 2 different certified start in {previous} ({key})")
        for key in RESET_KEYS.get(task, ()):
            if key not in trial.get("reset", {}) or trial["reset"][key] != old_trial["reset"][key]:
                raise ValueError(f"Setting 2 different scene/init for {previous}, trial {trial['trial']} ({key})")


@cache
def verified_training(proof):
    stage = read(proof)
    if stage["robots"] != list(ARM_ORDER) or stage["epochs"] != 48:
        raise ValueError(f"Unverified true native R5 training at {proof}")
    if sha(Path(stage["checkpoint"])) != stage["sha256"] or stage["sha256"] != stage["checkpoint_sha256"]:
        raise ValueError(f"Checkpoint hash mismatch at {proof}")
    return stage


def verified_observation(task, obs, dual, occluded):
    view_count = 2 if dual else 1
    if task == "lemon":
        return (len(obs["ring_detector"]) == view_count and
                (dual or (1 not in obs["source_ids"] and not any(obs["view_valid"][1]))))
    if task == "red":
        return (obs["view_count"] == view_count and obs["front_depth"] and
                obs["front_occluder"] == occluded and
                (dual or not (obs["right_depth_valid"] or any(obs["view_valid"][1]))))
    return (obs["policy_views"] == view_count and obs["front_rgb_masked"] == obs["front_depth_masked"] == occluded
            and (dual or not any(obs["view_valid"]["side"])))


def verify_outcomes(task, condition, method, path, rows):
    extra_success_flag = {"red": "resting_in_bowl", "stack": "resting_on_green"}.get(task)
    success_flags = ["lifted", "two_finger_contact", "placed_stable"]
    if extra_success_flag is not None:
        success_flags.append(extra_success_flag)
    for row in rows:
        if type(row["success"]) is not bool:
            raise ValueError(f"Non-Boolean score at {path}, trial {row['trial']}")
        if row["success"] and (not all(row[key] for key in success_flags) or row["stable_release_s"] < .5 - 1e-8):
            raise ValueError(f"Unqualified physical success at {path}, trial {row['trial']}")
        if method == "humanego":
            continue
        for obs in row["observations"]:
            if not verified_observation(task, obs, method == "ours", condition in ("fixed_screen", "fixed_black")):
                raise ValueError(f"Changed view layout or front occlusion at {path}, trial {row['trial']}")


def verify(partial):
    statistics = []
    coverage = Counter()
    for task, robot, condition, method in itertools.product(TASKS, ARM_ORDER, CONDITIONS, METHODS):
        folder = ROOT / task / "eval" / robot / condition / method
        training_branch = "paper" if method == "humanego" else "marker"
        proof = ROOT / task / f"{training_branch}_ready.json"
        if not proof.is_file():
            continue
        stage = verified_training(proof)
        outcomes = {}
        for first, stop in SPANS:
            span = f"{first:03}-{stop:03}"
            path = folder / span
            receipt = path / "receipt.json"
            if not receipt.is_file():
                continue
            provenance = read(receipt)
            rows = read(path / "trials.json")
            if (provenance["checkpoint_sha256"] != stage["checkpoint_sha256"]
                    or provenance["trials_sha256"] != sha(path / "trials.json")
                    or (provenance["robot"], provenance["condition"], provenance["method"]) != (robot, condition, method)):
                raise ValueError(f"Different checkpoint/experiment at {path}")
            if [row["trial"] for row in rows] != list(range(first, stop)):
                raise ValueError(f"Unexpected trial indices at {path}")
            count = sum(bool(row["success"]) for row in rows)
            claimed = provenance.get("successes", provenance.get("counts", {}).get("success"))
            if claimed != count or provenance["trials"] != len(rows):
                raise ValueError(f"Receipt success mismatch at {path}")
            verify_outcomes(task, condition, method, path, rows)
            physical_pair(task, robot, condition, rows)
            outcomes.update({row["trial"]: bool(row["success"]) for row in rows})
            coverage[f"{task}/{method}"] += len(rows)
        if len(outcomes) == 100:
            statistics.append(dict(task=task, robot=robot, condition=condition, method=method,
                                   trials=100, successes=sum(outcomes.values()),
                                   checkpoint_sha256=stage["checkpoint_sha256"],
                                   trial_success=[outcomes[i] for i in range(100)]))

    if not partial and len(statistics) != 144:
        raise ValueError(f"Need 144 comparable cells, have {len(statistics)}")
    return {"cells":statistics, "complete":len(statistics) == 144, "completed_trials":dict(coverage)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--partial", action="store_true")
    args = parser.parse_args()
    print(json.dumps(verify(args.partial), indent=2))


if __name__ == "__main__":
    main()
