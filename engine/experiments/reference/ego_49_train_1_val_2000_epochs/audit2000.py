"""Check trial identities, paired layouts, frozen weights, and physical outcomes."""
import argparse
from collections import Counter
import csv
import json
from pathlib import Path
from statistics import median
from types import SimpleNamespace

from report2000 import CONDITIONS, METHODS, PHASES, ROBOTS, TASKS
from verify49 import core_trial, same_pose, trial_id


def cell_dir(root, row):
    if row.robot == "free_gripper":
        base = root / "virtual" / row.phase / row.task
    else:
        base = root / "native" / row.task / row.robot
    return base / row.method / row.condition


def examine(root, row):
    cell, stats = {}, Counter()
    misses = []
    folder = cell_dir(root, row)
    for first in range(0, 100, 20):
        shard = folder / f"{first:03d}-{first + 20:03d}"
        texts = json.loads((shard / "trials.json").read_text())
        summary = json.loads((shard / "summary.json").read_text())
        if (summary["checkpoint_sha256"], summary["placements_sha256"]) != (
                row.checkpoint_sha256, row.placements_sha256):
            raise ValueError(f"Wrong checkpoint or reset bank in {shard}")
        ids = [trial_id(row.task, value) for value in texts]
        if ids != list(range(first, first + 20)):
            raise ValueError(f"Unexpected trial IDs in {shard}")
        for i, trial in zip(ids, texts, strict=True):
            cell[i] = core_trial(row.task, trial)
            stats["trials"] += 1
            stats["successes"] += bool(trial["success"])
            stats["closed"] += bool(trial["closed_at_least_once"])
            stats["bilateral_contact"] += bool(trial["two_finger_contact"])
            stats["lifted"] += bool(trial["lifted"])
            stats["stable_release"] += bool(trial["placed_stable"])
            stats["lost_after_lift"] += bool(trial["lifted"] and not trial["success"])
            stats["dropped_off_table"] += bool(trial["dropped_off_table"])
            value = trial["closest_preclose_xy_mm"]
            if trial["closed_at_least_once"] and value is not None:
                misses.append(value)
            if trial["success"] and (not trial["two_finger_contact"] or not trial["lifted"]
                    or not trial["placed_stable"] or trial["max_lift_mm"] < 30. - 1e-6
                    or trial["lift_with_two_fingers_s"] < .10 - 1e-8 or trial["stable_release_s"] < .50 - 1e-8):
                raise ValueError(f"Invalid physical success in {shard}, trial {i}")
    if (stats["trials"], stats["successes"]) != (row.trials, row.successes):
        raise ValueError(f"Aggregate counts differ from trials for {folder}")
    return cell, dict(task=row.task, phase=row.phase, robot=row.robot, method=row.method, condition=row.condition,
                      **stats, median_closest_preclose_xy_mm=round(median(misses), 3) if misses else None)


def audit(root, complete, output):
    evaluation = json.loads((root / "evaluation_status.json").read_text())
    if complete and not evaluation["complete"]:
        raise ValueError("Full experiment did not complete")
    complete_cells = [SimpleNamespace(**row) for row in evaluation["cells"] if row["trials"] == 100]
    known, features = {}, []
    for row in complete_cells:
        poses, measurement = examine(root, row)
        key = row.task, row.robot
        if key in known and any(not same_pose(pose, known[key][i]) for i, pose in poses.items()):
            raise ValueError(f"Initial object layouts differ in {cell_dir(root, row)}")
        known[key] = poses
        if row.robot != "free_gripper":
            receipt = evaluation["gate"][row.task]
            if not receipt["eligible"] or receipt["checkpoint_sha256"][row.method] != row.checkpoint_sha256:
                raise ValueError(f"Native policy did not use the gated checkpoint for {row.task}/{row.method}")
        features.append(measurement)
    expected_virtual = len(TASKS) * len(METHODS) * (len(PHASES) - 1 + len(CONDITIONS))
    expected_native = sum(cell["eligible"] for cell in evaluation["gate"].values())
    expected_native *= len(ROBOTS) * len(METHODS) * len(CONDITIONS)
    if complete and len(features) != expected_virtual + expected_native:
        raise ValueError("Missing one or more complete evaluation cells")
    if features:
        with output.open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(features[0]))
            writer.writeheader()
            writer.writerows(features)
    print(f"Audited {len(features) * 100:,} trials in {len(features)} complete cells.", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--complete", action="store_true")
    args = parser.parse_args()
    audit(args.run, args.complete, args.output)
