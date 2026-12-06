"""Verify paired evaluation outputs and write the stack-block comparison."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from transport import digest, json_write

METHODS = ("humanego", "single_fix", "ours")
CONDITIONS = ("fixed", "moved", "fixed_screen", "fixed_black")


def load(path):
    return json.loads(path.read_text())


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    out = args.out
    root = out / "evaluation"
    banks = load(root / "placements.json")
    layouts = banks["placements"]
    bank_sha = digest(root / "placements.json")
    weights = {"humanego": digest(out / "humanego_training/latest.pt"),
               "single_fix": digest(out / "ours_training/policy.pt")}
    weights["ours"] = weights["single_fix"]
    rows = []
    for cond in CONDITIONS:
        for method in METHODS:
            directory = root / method / cond
            metrics = load(directory / "summary.json")
            trials = load(directory / "trials.json")
            if (metrics["checkpoint_sha256"] != weights[method] or metrics["placements_sha256"] != bank_sha
                    or [t["episode"] for t in trials] != [r["id"] for r in layouts]
                    or metrics["successes"] != sum(t["success"] for t in trials)):
                raise ValueError(f"Evaluation contents do not match the paired protocol: {method}/{cond}")
            for trial, layout in zip(trials, layouts):
                np.testing.assert_allclose(trial["reset"]["red_initial_xyz_m"], layout["red_settled_xyz_m"],
                                           atol=1e-9, rtol=0)
                np.testing.assert_allclose(trial["reset"]["green_initial_xyz_m"], layout["green_settled_xyz_m"],
                                           atol=1e-9, rtol=0)
                with np.load(directory / (trial["episode"] + ".npz"), allow_pickle=False) as trace:
                    if (len(trace["commands"]) + 1 != len(trace["qpos"])
                            or not np.isfinite(trace["commands"]).all() or not np.isfinite(trace["qpos"]).all()):
                        raise ValueError(f"Invalid physics trace: {method}/{cond}/{trial['episode']}")
            rows.append(dict(method=method, condition=cond, successes=metrics["successes"],
                             trials=len(trials), success_rate=metrics["successes"] / len(trials),
                             lifted=metrics["lifted"], stable_placement=metrics["stable_placement"]))
    with (root / "comparison.csv").open("w") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    json_write(root / "comparison.json", dict(status="complete", results=rows, weights_sha256=weights,
                                             shared_placements=len(layouts), validated_traces=len(rows)*len(layouts)))
    print(f"Verified {len(rows)} paired method/condition groups")


if __name__ == "__main__":
    main()
