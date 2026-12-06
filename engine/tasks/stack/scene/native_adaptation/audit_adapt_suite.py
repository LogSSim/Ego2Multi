"""Check the 2,400 native evaluation traces and export the matched comparisons."""

import argparse
from collections import Counter
from itertools import product
from pathlib import Path

import mujoco
import numpy as np

from audit_native_suite import CONDITIONS, METHODS, PATCH, fail_stage, load, verify_trace, write_csv
from transport import digest, json_write


def trace_rows(folder, desc, execution):
    bank = load(desc)
    ids = [r["id"] for r in bank["placements"]]
    cases = dict(zip(ids, bank["placements"], strict=True))
    faults = Counter()
    summary = load(folder / "summary.json")
    trial_rows = load(folder / "trials.json")
    assert summary["status"] == "complete" and summary["trials"] == 100 and summary["layouts"] == ids
    assert summary["placements_sha256"] == digest(desc) == execution["placements_sha256"]
    assert summary["evaluator_sha256"] == execution["harness_sha256"]
    assert summary["checkpoint_sha256"] == execution["weights_sha256"][summary["method"]]
    assert [row["episode"] for row in trial_rows] == ids
    assert sum(r["success"] for r in trial_rows) == summary["successes"]
    assert sum(r["lifted"] for r in trial_rows) == summary["lifted"]
    robot, method, condition = (summary[k] for k in ("robot", "method", "condition"))
    for row in trial_rows:
        case = cases[row["episode"]]
        model = bank["native_models"][robot][case["source_episode"]]
        verify_trace(folder / (row["episode"] + ".npz"), row, model, summary["fps"])
        reset = row["reset"]
        assert reset["source_episode"] == case["source_episode"]
        for color in ("red", "green"):
            key = f"{color}_settled_xyz_m"
            np.testing.assert_allclose(reset[f"{color}_initial_xyz_m"], case["initial_by_robot"][robot][key],
                                       atol=1e-9, rtol=0)
        if condition in PATCH:
            w, h, color = PATCH[condition]
            x0, y0, x1, y1 = reset["occluder"]["box"]
            assert (x1 - x0, y1 - y0, reset["occluder"]["rgb"]) == (w, h, list(color))
        else:
            assert reset["occluder"] is None
        if row["success"]:
            assert row["lifted"] and row["resting_on_green"] and row["stable_release_s"] >= .5 - 1e-8
            assert row["max_lift_mm"] >= 30 and row["lift_with_two_fingers_s"] >= .10 - 1e-8
        faults[fail_stage(row, method)] += 1
    return summary, trial_rows, faults


def training_checks(work, left_bank):
    gate_receipt = work / "replay_gate.json"
    gate = load(gate_receipt)
    assert gate["training_qualified"] and gate["robot"] == "aloha2"
    assert len(gate["split"]["train"]) == 16 and len(gate["split"]["validation"]) == 2
    assert set(gate["split"]["test"]) == set(load(left_bank)["source_captures"])
    groups = [set(gate["split"][name]) for name in ("train", "validation", "test")]
    assert set.union(*groups) and len(set.union(*groups)) == sum(map(len, groups))
    assert sum(r["retargeted"]["success"] for r in gate["results"]) == gate["retargeted_successes"] == 18
    inputs = work / "ours_input"
    data = load(inputs / "manifest.json")
    fit = load(inputs / "receipts.json")
    assert data["native_robot"] == "aloha2" and data["replay_gate_sha256"] == digest(gate_receipt)
    assert len(data["splits"]["train"]) == 256 and len(data["splits"]["validation"]) == 24
    assert all(r["native_robot"] == "aloha2" and r["source_episode"] in gate["split"][r["role"]]
               and r["max_lift_mm"] >= 30 and r["stable_release_s"] >= .5 for r in fit.values())
    assert len(fit) == sum(map(len, data["splits"].values()))
    paper = load(work / "humanego_input/cam0/dataset.json")
    assert paper["physical_replay_gate_sha256"] == digest(gate_receipt)
    assert all(paper["receipts"][r]["source_episode"] in gate["split"][role]
               for role in ("train", "validation") for r in paper["split"][role])
    assert load(work / "ours_training/config.json")["data_manifest_sha256"] == digest(inputs / "manifest.json")
    assert load(work / "humanego_training/warm_start.json")["dataset_sha256"] == digest(work / "humanego_input/cam0/dataset.json")
    return dict(direct_replays=gate["direct_successes"], corrected_replays=gate["retargeted_successes"],
                nominal_replays=gate["recordings"], training_recordings=len(gate["split"]["train"]),
                validation_recordings=len(gate["split"]["validation"]), rgbd_replays={k: len(v) for k,v in data["splits"].items()},
                paper_replays={k: len(v) for k,v in paper["split"].items()},
                flow_validation=load(work / "ours_training/validation.json"))


def closing_tracking(bank_file, work):
    bank = load(bank_file)
    models = {}
    for episode, desc in bank["native_models"]["aloha2"].items():
        binary = bank_file.parent / desc["native_model"]
        assert digest(binary) == desc["native_model_sha256"]
        model = mujoco.MjModel.from_binary_path(str(binary))
        models[episode] = model, mujoco.MjData(model)
    errors = []
    for condition in CONDITIONS:
        cell = work / "evaluation/aloha2/ours" / condition
        for row in load(cell / "trials.json"):
            if not row["closed_at_least_once"]:
                continue
            model, state = models[row["reset"]["source_episode"]]
            with np.load(cell / (row["episode"] + ".npz"), allow_pickle=False) as trace:
                actions = trace["commands"]
                first_close = int(np.flatnonzero(actions[:, 7])[0])
                state.qpos[:] = trace["qpos"][first_close + 1]
            mujoco.mj_kinematics(model, state)
            errors.append(1000 * (state.site("transfer_tcp").xpos - actions[first_close, :3]))
    return dict(closed_trials=len(errors), median_position_error_mm=float(np.median(np.linalg.norm(errors, axis=1))),
                median_signed_vertical_error_mm=float(np.median(np.asarray(errors)[:, 2])))


def main(args):
    root = args.out
    work_a, work_r = root / "aloha2", root / "arx_r5"
    aloha, r5 = args.left / "placements.json", work_r / "placements.json"
    checkpoints = {branch: load(work / f"execution_{branch}.json") for work, branch in
                   ((work_a, "flow"), (work_a, "humanego"), (work_r, "all"))}
    assert sum(r["completed"] for r in checkpoints.values()) == 24 and not any(r["failed"] for r in checkpoints.values())
    assert load(r5)["parent_placements_sha256"] == digest(args.native / "placements.json")
    r5_verification = load(work_r / "model_verification.json")
    assert r5_verification["layouts"] == 100
    matched = ("index", "id", "source_episode", "source_scene_sha256", "red_spawn_xy_m", "green_spawn_xy_m")
    for a, b in zip(load(aloha)["placements"], load(r5)["placements"], strict=True):
        assert all(a[key] == b[key] for key in matched)
    training = training_checks(work_a, aloha)
    results, samples, actual_resets = [], [], {}
    for method, condition in product(METHODS, CONDITIONS):
        per_branch = checkpoints["humanego" if method == "humanego" else "flow"]
        left_folder = work_a / f"evaluation/aloha2/{method}/{condition}"
        r5_folder = work_r / f"evaluation/arx_r5/{method}/{condition}"
        original = args.left / f"evaluation/aloha2/{method}/{condition}"
        old_summary, before = map(load, (original / "summary.json", original / "trials.json"))
        updated, after, stages_a = trace_rows(left_folder, aloha, per_branch)
        other, r5_rows, stages_r = trace_rows(r5_folder, r5, checkpoints["all"])
        assert old_summary["checkpoint_sha256"] == other["checkpoint_sha256"] != updated["checkpoint_sha256"]
        assert old_summary["layouts"] == updated["layouts"] == other["layouts"]
        assert sum(r["success"] for r in before) == old_summary["successes"]
        correct = Counter((r["success"], s["success"]) for r, s in zip(before, after, strict=True))
        for r, s, t in zip(before, after, r5_rows, strict=True):
            assert r["episode"] == s["episode"] == t["episode"] and r["reset"] == s["reset"]
            for name in ("source_episode", "board_true", "occluder"):
                assert s["reset"][name] == t["reset"][name]
            for robot, row in (("aloha2", s), ("arx_r5", t)):
                key = robot, condition, row["episode"]
                assert actual_resets.setdefault(key, row["reset"]) == row["reset"]
            samples.append(dict(placement=r["episode"], source_episode=s["reset"]["source_episode"], method=method,
                                condition=condition, original_aloha_success=r["success"], adapted_aloha_success=s["success"],
                                arx_r5_success=t["success"], original_aloha_lifted=r["lifted"], adapted_aloha_lifted=s["lifted"],
                                arx_r5_lifted=t["lifted"], adapted_aloha_failure=fail_stage(s, method),
                                arx_r5_failure=fail_stage(t, method)))
        results.append(dict(method=method, condition=condition, trials=100,
                            original_aloha_successes=old_summary["successes"], adapted_aloha_successes=updated["successes"],
                            arx_r5_successes=other["successes"], aloha_recovered=correct[False, True],
                            aloha_regressed=correct[True, False], original_aloha_lifted=old_summary["lifted"],
                            adapted_aloha_lifted=updated["lifted"], arx_r5_lifted=other["lifted"],
                            adapted_aloha_grasp_failures=stages_a["no_sustained_lift"],
                            arx_r5_grasp_failures=stages_r["no_sustained_lift"],
                            adapted_aloha_release_failures=stages_a["release_or_stack"],
                            arx_r5_release_failures=stages_r["release_or_stack"],
                            adapted_aloha_marker_failures=stages_a["no_marker_calibration"],
                            arx_r5_marker_failures=stages_r["no_marker_calibration"]))
    assert len(samples) == 1200 and len(results) == 12
    motion = dict(before=closing_tracking(aloha, args.left), after=closing_tracking(aloha, work_a))
    write_csv(root / "comparison.csv", results)
    write_csv(root / "paired_trials.csv", samples)
    json_write(root / "audit.json", dict(status="verified", host="H20", verified_rollouts=2 * len(samples),
                                        unique_test_placements=100, qualified_training=training,
                                        aloha_dual_first_close_tracking=motion,
                                        arx_r5_known_pose_successes=r5_verification["known_pose_successes"],
                                        arx_r5_model=r5_verification["asset_provenance"],
                                        setups=checkpoints, results=results))
    print("Verified 2,400 new trajectories", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("out", "left", "native"):
        parser.add_argument("--" + key, type=Path, required=True)
    main(parser.parse_args())
