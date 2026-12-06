"""Summarize frozen virtual gripper failures by the first unmet success criterion."""
import argparse
from collections import Counter
from itertools import product
import csv
from pathlib import Path
from statistics import median

import numpy as np

from select49 import read
from setting2000 import CONDITIONS, METHODS, OUT, TASKS

STAGES = ("success", "calibration_lost", "no_close", "no_bilateral_contact", "no_lift", "lifted_without_stable_placement")


def stage(row):
    if row["success"]:
        return "success"
    if not row.get("calibrated", True):
        return "calibration_lost"
    if not row["closed_at_least_once"]:
        return "no_close"
    if not row["two_finger_contact"]:
        return "no_bilateral_contact"
    if not row["lifted"]:
        return "no_lift"
    return "lifted_without_stable_placement"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    rows = []
    for task, method, condition in product(TASKS, METHODS, CONDITIONS):
        path = OUT / "virtual" / "final" / task / method / condition
        trials = [row for part in sorted(path.glob("*/trials.json")) for row in read(part)]
        if [row["trial"] for row in trials] != list(range(100)):
            raise ValueError(f"Incomplete virtual trials in {path}")
        shifts = [row.get("tcp_minus_block_at_first_close_mm", row.get("tcp_minus_lemon_at_first_close_mm"))
                  for row in trials]
        xy = [np.linalg.norm(offset[:2]) for offset in shifts if offset is not None]
        z = [offset[2] for offset in shifts if offset is not None]
        counts = Counter(map(stage, trials))
        rows.append(dict(task=task, method=method, condition=condition, trials=len(trials),
                         **{name: counts[name] for name in STAGES},
                         bilateral_contact=sum(row["two_finger_contact"] for row in trials),
                         lifted=sum(row["lifted"] for row in trials), stable=sum(row["placed_stable"] for row in trials),
                         falls=sum(row["dropped_off_table"] for row in trials),
                         close_xy_median_mm=round(median(xy), 3) if xy else None,
                         close_z_median_mm=round(median(z), 3) if z else None))
    with args.output.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
