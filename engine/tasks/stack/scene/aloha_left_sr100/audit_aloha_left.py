"""Pair the left-only ALOHA outcomes with the original ALOHA runs."""

import argparse
from collections import Counter
from itertools import product
from pathlib import Path

import mujoco
import numpy as np

from audit_native_suite import CONDITIONS, METHODS, fail_stage, load, verify_trace, write_csv
from transport import digest, json_write


def compare(prior, current):
    old_key, new_key = prior / "placements.json", current / "placements.json"
    old_bank, new_bank = load(old_key), load(new_key)
    assert new_bank["parent_placements_sha256"] == digest(old_key)
    layout = {row["id"]: row for row in new_bank["placements"]}
    assert len(layout) == 100
    for before, after in zip(old_bank["placements"], new_bank["placements"], strict=True):
        assert {k: v for k, v in before.items() if k != "initial_by_robot"} == {
            k: v for k, v in after.items() if k != "initial_by_robot"}
    run = load(current / "execution.json")
    assert run["completed"] == 12 and run["failed"] == 0
    assert run["placements_sha256"] == digest(new_key)
    proof = load(current / "model_verification.json")
    assert proof["right_arm_removed"] and proof["known_pose_successes"] == 100
    models = new_bank["native_models"]["aloha2"]
    for desc in models.values():
        binary = current / desc["native_model"]
        assert digest(binary) == desc["native_model_sha256"]
        model = mujoco.MjModel.from_binary_path(str(binary))
        assert model.nq == desc["native_nq"] == 22 and model.nu == 7 and model.neq == 1
        assert all(model.actuator(i).name.startswith("robot_left/") for i in range(model.nu))
        assert not any(model.body(i).name.startswith("robot_right/") for i in range(model.nbody))
        assert model.camera("side").id >= 0

    groups, samples = [], []
    shared_resets = {}
    for method, condition in product(METHODS, CONDITIONS):
        key = f"aloha2/{method}/{condition}"
        new, old = current / "evaluation" / key, prior / "evaluation" / key
        summaries = load(old / "summary.json"), load(new / "summary.json")
        assert all(row["trials"] == 100 and row["layouts"] == list(layout) for row in summaries)
        assert summaries[0]["checkpoint_sha256"] == summaries[1]["checkpoint_sha256"]
        assert summaries[0]["evaluator_sha256"] == summaries[1]["evaluator_sha256"]
        assert run["cells"][key]["exit"] == 0
        rows = load(old / "trials.json"), load(new / "trials.json")
        assert all([row["episode"] for row in group] == list(layout) for group in rows)
        assert all(summary["successes"] == sum(r["success"] for r in group)
                   for summary, group in zip(summaries, rows, strict=True))
        paired = Counter()
        cond_count = Counter()
        for before, after in zip(*rows, strict=True):
            case = layout[after["episode"]]
            reset = after["reset"]
            for field in ("source_episode", "board_true", "occluder"):
                assert before["reset"][field] == reset[field]
            assert shared_resets.setdefault((condition, case["id"]), reset) == reset
            for color in ("red", "green"):
                np.testing.assert_allclose(reset[f"{color}_initial_xyz_m"],
                                           case["initial_by_robot"]["aloha2"][f"{color}_settled_xyz_m"],
                                           atol=1e-9, rtol=0)
            trace = new / (case["id"] + ".npz")
            verify_trace(trace, after, models[case["source_episode"]], summaries[1]["fps"])
            if after["success"]:
                assert after["lifted"] and after["resting_on_green"]
                assert after["lift_with_two_fingers_s"] >= .10 - 1e-8 and after["stable_release_s"] >= .50 - 1e-8
            paired[before["success"], after["success"]] += 1
            cond_count[fail_stage(after, method)] += 1
            samples.append(dict(method=method, condition=condition, placement=case["id"],
                                source_episode=case["source_episode"], previous_success=before["success"],
                                left_only_success=after["success"], previous_lift=before["lifted"],
                                left_only_lift=after["lifted"], previous_calibrated=before["calibrated"],
                                left_only_calibrated=after["calibrated"], left_only_failure=fail_stage(after, method)))
        groups.append(dict(method=method, condition=condition, trials=100,
                           previous_successes=summaries[0]["successes"], left_only_successes=summaries[1]["successes"],
                           recovered=paired[False, True], regressed=paired[True, False],
                           previous_lift=summaries[0]["lifted"], left_only_lift=summaries[1]["lifted"],
                           previous_calibrated=summaries[0]["calibrated"], left_only_calibrated=summaries[1]["calibrated"],
                           no_sustained_lift=cond_count["no_sustained_lift"],
                           release_or_stack=cond_count["release_or_stack"]))
    assert len(samples) == 1200
    write_csv(current / "comparison.csv", groups)
    write_csv(current / "paired_trials.csv", samples)
    output = dict(status="verified", host="H20", left_only_models=len(models),
                  held_out_layouts=len(layout), paired_conditions=4, groups=len(groups), policy_rollouts=len(samples),
                  model_verification_sha256=digest(current / "model_verification.json"),
                  known_pose_successes=proof["known_pose_successes"], results=groups)
    json_write(current / "audit.json", output)
    print(f"Verified {len(samples)} trajectories and the 100 common ALOHA placements", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prior", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    compare(args.prior, args.out)
