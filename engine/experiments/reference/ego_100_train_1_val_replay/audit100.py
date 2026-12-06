"""Verify complete trial IDs and physical scoring after the 100/1 evaluation."""
from itertools import product

from eval100 import Job, expected
from select49 import read, sha, write
from setting100 import OUT, ROBOTS, TASKS, task_data


def physical_count(folder, first):
    rows = read(folder / "trials.json")
    if [r["trial"] for r in rows] != list(range(first, first + 20)):
        raise ValueError(f"Unexpected trial IDs in {folder}")
    n = 0
    for row in rows:
        if not row["success"]:
            continue
        valid = (row["lifted"] and row["two_finger_contact"] and row["placed_stable"]
                 and row["max_lift_mm"] >= 30. - 1e-6
                 and row["lift_with_two_fingers_s"] >= .10 - 1e-8
                 and row["stable_release_s"] >= .50 - 1e-8)
        if not valid:
            raise ValueError(f"Invalid physical success in {folder}, trial {row['trial']}")
        n += 1
    if read(folder / "summary.json")["successes"] != n:
        raise ValueError(f"Summary and raw traces disagree in {folder}")
    return len(rows)


def main():
    evaluation = read(OUT / "evaluation_status.json")
    if not evaluation["complete"] or evaluation["errors"] or evaluation["blocked"]:
        raise ValueError("The matched and final evaluation is incomplete")
    training = {}
    for task in TASKS:
        status = read(OUT / "fit" / task / "status.json")
        manifest = read(task_data(task) / "manifest.json")
        proof = read(task_data(task) / "data_receipt.json")
        if status["state"] != "complete" or status["epoch"] != 2000:
            raise ValueError(f"The {task} 2,000-epoch run is incomplete")
        if len(manifest["splits"]["train"]) != 100 or proof["distinct_physical_train_traces"] != 100:
            raise ValueError(f"Incomplete or duplicate {task} training replays")
        train_sources = set(manifest["source_episode_split"]["train"])
        if train_sources & (set(manifest["source_episode_split"]["validation"]) | set(manifest["held_out"])):
            raise ValueError(f"Sources cross the {task} replay partitions")
        for item, entry in manifest["training_and_validation_replays"].items():
            if sha(task_data(task) / (item + ".h5")) != entry["sha256"]:
                raise ValueError(f"Replay bytes changed for {task}/{item}")
        training[task] = status["steps"]
    rollout_count = sum(physical_count(Job(*cell, first).output, first)
                        for cell, first in product(expected(), range(0,100,20)))
    early_count = 0
    for size, task, robot, first in product((49,100), TASKS, ROBOTS, range(0,100,20)):
        folder = OUT / "early_native" / str(size) / task / robot / f"{first:03d}-{first+20:03d}"
        early_count += physical_count(folder, first)
    audit = dict(complete=True, training_updates=training, main_rollouts=rollout_count, early_native_rollouts=early_count,
                 paired_layouts_verified=True, source_partitions_verified=True)
    write(OUT / "audit.json", audit)
    print(audit)


if __name__ == "__main__":
    main()
