"""Audit fitted splits and paired interventions and export per-trial results."""

import argparse
from collections import Counter
import csv
import json
from pathlib import Path

import numpy as np

from camera_rig import MARKER_XY_M, MARKER_YAW_DEG, SCREEN_PATCHES, moved_board
from transport import digest, json_write


METHODS = ("single_fix", "humanego", "ours")
CONDITIONS = ("fixed", "moved", "fixed_screen", "fixed_black")
BOARD_SEED = 5261126


def load(path):
    return json.loads(path.read_text())


def verify_inputs(root, selection):
    fit = selection["split"]
    ours = root / "ours_input"
    manifest = load(ours / "manifest.json")
    receipts = load(ours / "receipts.json")
    assert manifest["held_out"] == fit["test"]
    assert manifest["physical_replay_successes"] == selection["replay_successes"]
    output = {}
    for group, expected in (("train", 320), ("validation", 64)):
        ids = manifest["splits"][group]
        assert len(ids) == expected and len(set(ids)) == expected
        assert set(fit[group]) == {receipts[name]["source_episode"] for name in ids}
        for name in ids:
            row = receipts[name]
            assert row["role"] == group
            assert row["source_actions_sha256"] == selection["fit_actions_sha256"][row["source_episode"]]
            assert manifest["counts"][name] == row["windows"] > 0
        output[group] = dict(physical_replays=expected, source_captures=len(fit[group]),
                             windows=sum(manifest["counts"][name] for name in ids))
    cam0 = root / "humanego_input" / "cam0"
    assert load(cam0 / "comparison_split.json") == fit
    normalization = load(cam0 / "normalization.json")
    assert normalization["fit_recordings"] == fit["train"] and normalization["validation_excluded"]
    return output


def failures(row):
    if row["success"]:
        return "success"
    if not row.get("calibrated", True):
        return "marker_calibration"
    if not row["lifted"]:
        return "no_sustained_lift"
    return "release_or_stack"


def flat_trial(method, condition, row, case):
    return dict(method=method, condition=condition, layout=row["episode"], capture=case["source_episode"],
                success=row["success"], lifted=row["lifted"], stable=row["placed_stable"],
                failure=failures(row), max_lift_mm=row["max_lift_mm"],
                stable_release_s=row["stable_release_s"], final_center_distance_mm=row["final_center_distance_mm"],
                table_contact=row["gripper_table_contact"])


def audit_group(condition, cases, results):
    if condition in SCREEN_PATCHES:
        (width, height), rgb = SCREEN_PATCHES[condition]
    rows = []
    paired = Counter()
    for i, case in enumerate(cases):
        batch = [result[i] for result in results]
        resets = [row["reset"] for row in batch]
        assert all(row["episode"] == case["id"] and reset["source_episode"] == case["source_episode"]
                   for row, reset in zip(batch, resets, strict=True))
        first = resets[0]
        for reset in resets[1:]:
            for field in ("board_true", "board_est", "tag_ids", "occluder"):
                assert first[field] == reset[field]
        wanted = moved_board(BOARD_SEED, case["index"]) if condition == "moved" else np.eye(4)
        np.testing.assert_array_equal(first["board_true"], wanted)
        patch = first["occluder"]
        if condition in SCREEN_PATCHES:
            x0, y0, x1, y1 = patch["box"]
            assert (x1 - x0, y1 - y0) == (width, height) and patch["rgb"] == list(rgb)
        else:
            assert patch is None
        for method, trial in zip(METHODS, batch, strict=True):
            if trial["success"]:
                assert trial["max_lift_mm"] + 1e-6 >= 30
                assert trial["lift_with_two_fingers_s"] + 1e-8 >= .10
                assert trial["stable_release_s"] + 1e-8 >= .50 and trial["resting_on_green"]
            rows.append(flat_trial(method, condition, trial, case))
        single, _, dual = (row["success"] for row in batch)
        label = "both" if single and dual else "single_only" if single else "dual_only" if dual else "neither"
        paired[label] += 1
    return rows, dict(paired)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    args = parser.parse_args()
    root = args.run
    evaluation = root / "evaluation"
    comparison = load(evaluation / "comparison.json")
    assert comparison["status"] == "complete"
    selection = load(root / "data_selection.json")
    input_stats = verify_inputs(root, selection)
    bank = load(evaluation / "placements.json")
    assert bank["source_captures"] == selection["split"]["test"]
    cases = bank["placements"]
    assert len(cases) == comparison["shared_placements"] == 30
    assert len(cases) * len(METHODS) * len(CONDITIONS) == comparison["validated_traces"]
    assert Counter(r["source_episode"] for r in cases) == Counter(dict.fromkeys(selection["split"]["test"], 10))
    assert comparison["weights_sha256"]["ours"] == comparison["weights_sha256"]["single_fix"]
    rows = []
    paired = {}
    counts = {}
    for cond in CONDITIONS:
        results = [load(evaluation / method / cond / "trials.json") for method in METHODS]
        group, paired[cond] = audit_group(cond, cases, results)
        rows.extend(group)
        counts[cond] = {method: dict(Counter(r["failure"] for r in group if r["method"] == method))
                        for method in METHODS}
    with (evaluation / "paired_trials.csv").open("w") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    report = dict(status="verified", run=str(root), fit=input_stats,
                  raw_held_out_captures=selection["split"]["test"], trials=len(rows),
                  same_checkpoint_views=True, paired_single_dual=paired, outcome_counts=counts,
                  moved_marker=dict(xy_per_axis_max_m=MARKER_XY_M, yaw_max_deg=MARKER_YAW_DEG, timing="before rollout"),
                  patch_size_px={cond: dims for cond, (dims, _) in SCREEN_PATCHES.items()},
                  placements_sha256=digest(evaluation / "placements.json"),
                  summary_sha256=digest(evaluation / "comparison.json"))
    json_write(evaluation / "paired_audit.json", report)
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
