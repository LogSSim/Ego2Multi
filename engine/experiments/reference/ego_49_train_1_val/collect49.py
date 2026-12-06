"""Audit completed trials from the four-body SR100 matrix and emit one live table."""
import json
from itertools import product
from pathlib import Path

from select49 import read, sha
from setting49 import CONDITIONS, OUT, ROBOTS, checkpoint, task_data


TASKS = ("stack", "lemon", "red")
METHODS = ("humanego", "ours")


def trial_id(task, row):
    if task == "lemon":
        return int(row["trial"])
    return int(row["episode"].rsplit("_", 1)[-1])


def get_cell(task, robot, method, condition, weight_sha):
    folder = OUT / "eval" / task / robot / method / condition
    found, failed = {}, []
    for receipt in sorted(folder.glob("[0-9][0-9][0-9]-[0-9][0-9][0-9].json")):
        result = read(receipt)
        if result["exit"] != 0:
            failed.append(result.get("error", "failed shard"))
            continue
        summary = result["result"]
        if summary["checkpoint_sha256"] != weight_sha:
            raise ValueError(f"Different training checkpoint in {receipt}")
        path = Path(result["output"])
        rows = read(path / "trials.json")
        a, b = map(int, path.name.split("-"))
        ids = [trial_id(task, trial) for trial in rows]
        if ids != list(range(a, b)) or set(ids) & set(found):
            raise ValueError(f"Overlapping or unpaired trial IDs in {path}")
        if len(rows) != summary["trials"] or sum(row["success"] for row in rows) != summary["successes"]:
            raise ValueError(f"Success count mismatch in {path}")
        found.update(zip(ids, rows))
    return dict(
        task=task, robot=robot, method=method, condition=condition, trials=len(found),
        successes=sum(row["success"] for row in found.values()),
        lifted=sum(row["lifted"] for row in found.values()),
        contacts=sum(row["two_finger_contact"] for row in found.values()),
        closed=sum(row["closed_at_least_once"] for row in found.values()),
        missing_shards_failed=len(failed), example_error=failed[0] if failed else None,
        trial_ids=sorted(found), weight_sha256=weight_sha,
    )


def main():
    models, calibrations, datasets = {}, {}, {}
    controls = {}
    for task in TASKS:
        path = task_data(task) / "manifest.json"
        if path.is_file():
            manifest = read(path)
            partition = manifest["splits"]
            counts = [len(partition[key]) for key in ("train", "validation")]
            if counts != [49, 1]:
                raise ValueError(f"Wrong replay budget for {task}")
            datasets[task] = dict(manifest_sha256=sha(path), source_counts={
                role: len(names) for role, names in manifest["source_episode_split"].items()})
        control = OUT / "calibration" / task / "control.json"
        if control.is_file():
            calibrations[task] = read(control)
        free = OUT / "free_gripper_diagnostic" / task
        if (free / "summary.json").is_file() and (free / "trials.json").is_file():
            rows = read(free / "trials.json")
            controls[task] = dict(trials=len(rows), successes=sum(row["success"] for row in rows),
                                  lifted=sum(row["lifted"] for row in rows),
                                  contacts=sum(row["two_finger_contact"] for row in rows))
        for method in METHODS:
            weight = checkpoint(task, method)
            status = weight.with_name("status.json")
            if weight.is_file() and status.is_file():
                info = read(status)
                if info.get("state") == "complete":
                    if info["sha256"] != sha(weight):
                        raise ValueError(f"Checkpoint bytes changed at {weight}")
                    models[(task, method)] = info["sha256"]

    cells = [get_cell(task, robot, method, condition, models.get((task, method)))
             for task, robot, method, condition in product(TASKS, ROBOTS, METHODS, CONDITIONS)]
    print(json.dumps(dict(
        cells=cells, dataset=datasets, piper_calibrations=calibrations, free_gripper_diagnostics=controls,
        trained=[dict(task=task, method=method, sha256=digest) for (task, method), digest in models.items()],
        verified_trials=sum(cell["trials"] for cell in cells),
        complete_cells=sum(cell["trials"] == 100 for cell in cells),
        cells_with_scores=sum(bool(cell["trials"]) for cell in cells), target_trials=9600),
        ensure_ascii=False, allow_nan=False))


if __name__ == "__main__":
    main()
