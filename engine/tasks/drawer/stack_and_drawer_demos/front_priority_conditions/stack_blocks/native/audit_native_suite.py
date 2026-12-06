"""Validate all native stack rollouts and export body-level and pooled results."""

import argparse
from collections import Counter, defaultdict
import csv
from itertools import product
import json
from pathlib import Path

import numpy as np

from transport import digest, json_write


ROBOTS = ("xarm7", "aloha2", "panda", "ur5e")
METHODS = ("single_fix", "humanego", "ours")
CONDITIONS = ("fixed", "moved", "fixed_screen", "fixed_black")
PATCH = {"fixed_screen": (34, 24, (71, 73, 75)), "fixed_black": (68, 48, (0, 0, 0))}


def load(path):
    return json.loads(path.read_text())


def write_csv(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def fail_stage(row, method):
    if row["success"]:
        return "success"
    if method != "humanego" and not row["calibrated"]:
        return "no_marker_calibration"
    return "release_or_stack" if row["lifted"] else "no_sustained_lift"


def verify_trace(path, row, model, fps):
    assert digest(path) == row["trace_sha256"], path
    with np.load(path, allow_pickle=False) as trace:
        pose, command = trace["qpos"], trace["commands"]
        assert int(trace["fps"]) == fps
        assert pose.shape == (len(command) + 1, model["native_nq"])
        assert command.shape == (row["frames"], 8)
        assert np.isfinite(pose).all() and np.isfinite(command).all()
        np.testing.assert_allclose(np.linalg.norm(command[:, 3:7], axis=1), 1., atol=1e-7, rtol=0)
        assert np.isin(command[:, 7], (0, 1)).all()


def audit(root, source):
    execution = load(root / "execution.json")
    assert execution["completed"] == 48 and execution["failed"] == 0
    comparison = load(source / "evaluation" / "comparison.json")
    placements = root / "placements.json"
    bank = load(placements)
    records = bank["placements"]
    cases = {row["id"]: row for row in records}
    assert len(cases) == 100
    assert Counter(row["source_episode"] for row in records) == Counter(bank["per_capture"])
    assert set(bank["source_captures"]).isdisjoint(load(source / "data_selection.json")["split"]["train"])
    bank_sha = digest(placements)
    assert execution["placements_sha256"] == bank_sha
    groups, rows, resets, paired = [], [], {}, {}
    for robot, method, condition in product(ROBOTS, METHODS, CONDITIONS):
        cell = f"{robot}/{method}/{condition}"
        folder = root / "evaluation" / cell
        summary = load(folder / "summary.json")
        trials = load(folder / "trials.json")
        actual = execution["cells"][cell]
        assert actual["exit"] == 0 and actual["status"] == "complete"
        assert summary["placements_sha256"] == bank_sha
        assert summary["checkpoint_sha256"] == comparison["weights_sha256"][method]
        assert summary["policy_epoch"] == (comparison.get("epochs", {}).get("humanego",400) if method == "humanego" else 48)
        assert summary["trials"] == 100 and summary["layouts"] == list(cases)
        assert [row["episode"] for row in trials] == list(cases)
        assert summary["successes"] == sum(row["success"] for row in trials)
        assert summary["lifted"] == sum(row["lifted"] for row in trials)
        paired[robot, method, condition] = [row["success"] for row in trials]
        failures = Counter()
        for row in trials:
            case = cases[row["episode"]]
            model = bank["native_models"][robot][case["source_episode"]]
            reset = row["reset"]
            assert reset["source_episode"] == case["source_episode"]
            for color in ("red", "green"):
                reference = case["initial_by_robot"][robot][f"{color}_settled_xyz_m"]
                np.testing.assert_allclose(reset[f"{color}_initial_xyz_m"], reference, atol=1e-9, rtol=0)
            key = robot, condition, row["episode"]
            assert resets.setdefault(key, reset) == reset
            if condition in PATCH:
                w, h, rgb = PATCH[condition]
                x0, y0, x1, y1 = reset["occluder"]["box"]
                assert (x1 - x0, y1 - y0, reset["occluder"]["rgb"]) == (w, h, list(rgb))
            else:
                assert reset["occluder"] is None
            board = np.array(reset["board_true"])
            if condition == "moved":
                assert np.max(np.abs(board[:2, 3])) <= .04 and abs(np.arctan2(board[1, 0], board[0, 0])) <= np.deg2rad(12.)
            else:
                np.testing.assert_array_equal(board, np.eye(4))
            if row["success"]:
                assert row["lifted"] and row["stable_release_s"] >= .50 - 1e-8 and row["resting_on_green"]
                assert row["max_lift_mm"] >= 30. and row["lift_with_two_fingers_s"] >= .1 - 1e-8
            verify_trace(folder / (row["episode"] + ".npz"), row, model, summary["fps"])
            failure = fail_stage(row, method)
            failures[failure] += 1
            rows.append(dict(robot=robot, method=method, condition=condition, placement=row["episode"],
                             source_capture=case["source_episode"], success=row["success"],
                             lifted=row["lifted"], stable_placement=row["placed_stable"],
                             table_contact=row["gripper_table_contact"], calibrated=row["calibrated"],
                             first_close_xy_error_mm=None if not row["tcp_minus_block_at_first_close_mm"] else
                                 float(np.linalg.norm(row["tcp_minus_block_at_first_close_mm"][:2])),
                             max_lift_mm=row["max_lift_mm"], stable_release_s=row["stable_release_s"],
                             final_xy_error_mm=row["final_center_distance_mm"], failure_stage=failure))
        groups.append(dict(robot=robot, method=method, condition=condition,
                           trials=100, successes=summary["successes"], success_pct=summary["successes"],
                           lifted=summary["lifted"], stable_placement=summary["stable_placement"],
                           table_contact=summary["table_contact"], calibration=summary["calibrated"],
                           no_marker_calibration=failures["no_marker_calibration"],
                           no_sustained_lift=failures["no_sustained_lift"], release_or_stack=failures["release_or_stack"]))
    assert len(rows) == 4800
    pooled = []
    fields = ("trials", "successes", "lifted", "stable_placement", "table_contact", "calibration")
    for method, condition in product(METHODS, CONDITIONS):
        sample = [r for r in groups if r["method"] == method and r["condition"] == condition]
        total = {key: sum(row[key] for row in sample) for key in fields}
        pooled.append(dict(method=method, condition=condition, **total,
                           success_pct=100 * total["successes"] / total["trials"]))
    paired_rows = []
    for robot, condition in product(ROBOTS, CONDITIONS):
        single, dual = (paired[robot, method, condition] for method in ("single_fix", "ours"))
        outcomes = Counter(zip(single, dual))
        paired_rows.append(dict(robot=robot, condition=condition, both=outcomes[True, True],
                                single_only=outcomes[True, False], dual_only=outcomes[False, True],
                                neither=outcomes[False, False]))
    write_csv(root / "per_body.csv", groups)
    write_csv(root / "aggregate.csv", pooled)
    write_csv(root / "trial_metrics.csv", rows)
    write_csv(root / "paired_views.csv", paired_rows)
    result = dict(status="verified", host="H20", placement_count=100, body_count=4,
                  groups=len(groups), rollouts=len(rows), placements_sha256=bank_sha,
                  repeat_prior_placements=bank["prior_layouts_retained"],
                  checkpoints=comparison["weights_sha256"], by_body=groups, pooled=pooled)
    json_write(root / "audit.json", result)
    print(json.dumps({k: v for k, v in result.items() if k not in ("by_body", "pooled")}), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, type=Path)
    parser.add_argument("--source", required=True, type=Path)
    args = parser.parse_args()
    audit(args.run, args.source)
