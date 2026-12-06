"""Validate physical event labels and paired starting poses in the 49/1 results."""
import argparse
from itertools import product
from pathlib import Path

from collect49 import CONDITIONS, METHODS, ROBOTS, TASKS, trial_id
from select49 import read


def core_trial(task, row):
    if task == "lemon":
        return tuple(row["initial_xy_m"])
    target = "green" if task == "stack" else "bowl"
    reset = row["reset"]
    return tuple(reset["red_initial_xyz_m"] + reset[f"{target}_initial_xyz_m"])


def same_pose(a, b):
    return len(a) == len(b) and max(abs(p - q) for p, q in zip(a, b, strict=True)) <= 1e-9


def verify(root, complete):
    results = {}
    for task, robot, method, condition in product(TASKS, ROBOTS, METHODS, CONDITIONS):
        folder = root / "eval" / task / robot / method / condition
        cell = {}
        for record in sorted(folder.glob("[0-9][0-9][0-9]-[0-9][0-9][0-9].json")):
            report = read(record)
            if report["exit"]:
                continue
            rows = read(Path(report["output"]) / "trials.json")
            for row in rows:
                index = trial_id(task, row)
                if index in cell:
                    raise ValueError(f"Duplicate trial {index} in {folder}")
                if row["success"]:
                    if (not row["two_finger_contact"] or not row["lifted"] or not row["placed_stable"]
                            or row["max_lift_mm"] < 30. - 1e-6
                            or row["lift_with_two_fingers_s"] < .10 - 1e-8
                            or row["stable_release_s"] < .50 - 1e-8):
                        raise ValueError(f"Invalid physical success in {folder}, trial {index}")
                cell[index] = row
        if complete and set(cell) != set(range(100)):
            raise ValueError(f"Incomplete trial IDs in {folder}")
        results[(task, robot, method, condition)] = cell
    checked = 0
    for task, robot, condition in product(TASKS, ROBOTS, CONDITIONS):
        baseline, ours = (results[task, robot, method, condition] for method in METHODS)
        for index in baseline.keys() & ours.keys():
            if not same_pose(core_trial(task, baseline[index]), core_trial(task, ours[index])):
                raise ValueError(f"Methods started from different state in {task}/{robot}/{condition}/{index}")
            checked += 1
    total = sum(map(len, results.values()))
    print(f"Checked {total} physical outcomes and {checked} matched initial-pose pairs.")
    if complete and (total, checked) != (9600, 4800):
        raise ValueError(f"Expected 9,600 outcomes and 4,800 pairs, got {total} and {checked}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("result_directory", type=Path)
    parser.add_argument("--complete", action="store_true")
    args = parser.parse_args()
    verify(args.result_directory, args.complete)
