"""Repair failed pick or release waypoints while retaining the recorded grasp events."""
import argparse
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from assemble_paired_replay_runs import link
from capture_replay_gate import meets_threshold
from prepare_new_capture_batch import read, sha, write


def pick_candidates(env, original, baseline, close, reopen):
    from stack_release_waypoints import smoothstep

    poses = original["T_marker_grasp"]
    times = original["time_s"] - original["time_s"][close]
    target = np.array(baseline["settled_xyz_m"])
    target[2] += env.half_edge - .003
    pad_z = float(env.model.geom("left_finger").pos[2])
    pads = poses[:, :3, 3] + pad_z * poses[:, :3, 2]
    shift = target - pads[close]
    shift *= .035 / max(np.linalg.norm(shift), .035)
    hold_s = .15
    if times[reopen] <= hold_s:
        return
    blend = smoothstep((times + .36) / .36) * (1 - smoothstep((times - hold_s) / min(.50, times[reopen] - hold_s)))
    yield "pick_waypoint", blend[:, None] * shift

    # An off-center open jaw can push the cube away before the closing frame.
    # Center the approach earlier while retaining the demonstrated descent.
    shift = target - pads
    shift[:, 2] += np.where(times < 0, np.maximum(pads[:, 2] - pads[close, 2], 0), 0)
    hold_s = min(.18, times[reopen] / 2)
    blend = smoothstep((times + .90) / .55) * (1 - smoothstep((times - hold_s) / min(.47, times[reopen] - hold_s)))
    delta = blend[:, None] * shift
    delta *= (.035 / np.maximum(.035, np.linalg.norm(delta, axis=1)))[:, None]
    yield "centered_pick_approach", delta


def repair_lift(source, output, index, capture, baseline):
    from new_skill_1118_remote_runtime import read as load_actions
    from optimize_stack_placement import phase_rows, save_replay, trace_objects, updated_actions
    from prepare_stack import action_receipt
    from stack_physics import StackScene, replay
    from stack_release_waypoints import optimize_release

    name = capture["episode"]
    scene = source / "replay" / name
    action_path = source / "actions" / name / "actions_marker_ours.npz"
    receipt = action_receipt(source, capture)
    if (receipt is None or receipt["actions_sha256"] != baseline["source_actions_sha256"]
            or sha(scene / "scene.xml") != baseline["scene_xml_sha256"]
            or sha(scene / "trace.npz") != baseline["trace_sha256"]):
        raise ValueError(f"Unverified pick calibration input for {name}")
    original = load_actions(action_path)
    cycle = phase_rows(original, baseline)
    if cycle is None:
        return None
    close, reopen = cycle
    env = StackScene(scene)
    try:
        poses = original["T_marker_grasp"]
        for method, delta in pick_candidates(env, original, baseline, close, reopen):
            corrected = poses.copy()
            selected = original["action_valid"]
            corrected[selected, :3, 3] += delta[selected]
            candidate = updated_actions(original, corrected, method, baseline["source_actions_sha256"])
            trial, row = replay(env, index, candidate)
            release = None
            if row["lifted"] and not row["success"]:
                row["failure_stage"] = "release_or_stack"
                count = row["exclusive_stop_row"] - row["first_source_row"]
                tracks = trace_objects(env, np.asarray(trial.pose_trace)[:count])
                corrected, release = optimize_release(env, index, candidate, row, cycle, tracks)
                candidate = updated_actions(original, corrected, method + "_and_release", baseline["source_actions_sha256"])
                trial, row = replay(env, index, candidate)
            if row["success"] and (not row["gripper_table_contact"] or baseline["gripper_table_contact"]):
                break
        else:
            return None
        moved = np.linalg.norm(corrected[:, :3, 3] - poses[:, :3, 3], axis=1)
        target = output / "replay" / name
        trace = save_replay(target, scene, env, row, trial, candidate)
    finally:
        env.close()
    action = output / "actions" / name / "actions_marker_ours.npz"
    action.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(action, **candidate)
    row.update(episode=name, failure_stage=None, mode="pick_and_release" if release else "pick",
               source_actions_sha256=sha(action), trace_sha256=trace, scene_xml_sha256=baseline["scene_xml_sha256"],
               reset_geometry_sha256=baseline["reset_geometry_sha256"], gripper_profile=baseline["gripper_profile"],
               control_success=baseline["control_success"], original_actions_sha256=baseline["source_actions_sha256"],
               original_failure_stage=baseline["failure_stage"], max_xyz_delta_mm=1000 * float(np.nanmax(moved)),
               changed_frames=int((moved > 1e-9).sum()), rotation_and_grasp_labels_preserved=True)
    write(target / "result.json", row)
    write(target / "placement_evidence.json", dict(method=method, pick_shift_mm=(delta[close]*1000).tolist(), release=release))
    return row


def select_replay(source, output, candidates, chosen, directory, name):
    path = chosen / directory / name
    if not path.exists():
        return
    alias = output / directory / name
    if alias.is_symlink() and alias.resolve() != path.resolve():
        options = [(root / directory / name).resolve() for root in (source, candidates)]
        if alias.resolve() not in options:
            raise ValueError(f"Unrecognized previous selection for {name}")
        pending = alias.with_suffix(".next")
        link(path, pending)
        pending.replace(alias)
    else:
        link(path, alias)


def repair(source, output, original, records):
    from optimize_stack_placement import evaluate

    if not original["complete"] or len(records) != original["total"]:
        raise ValueError("The original replay batch is incomplete")
    candidates = SimpleNamespace(source=source, out=output / "waypoint_candidates", variant="placement")
    rows = []
    for index, (capture, baseline) in enumerate(zip(records, original["results"], strict=True)):
        name = baseline["episode"]
        if capture["episode"] != name:
            raise ValueError(f"Replay and upload order differ for {name}")
        score, home = baseline, source
        if not score["success"] and "error" not in score:
            try:
                stage = baseline["failure_stage"]
                result = None
                if stage == "release_or_stack":
                    result = evaluate(candidates, index, capture, baseline)
                elif stage == "no_sustained_lift":
                    result = repair_lift(source, candidates.out, index, capture, baseline)
                if result and result["success"]:
                    score, home = result, candidates.out
                print(dict(episode=name, success=score["success"], failure_stage=score["failure_stage"],
                           calibration=result.get("mode") if result else None), flush=True)
            except (OSError, ValueError, RuntimeError, AssertionError) as error:
                print(dict(episode=name, error=str(error)), flush=True)
        for directory in ("actions", "replay"):
            select_replay(source, output, candidates.out, home, directory, name)
        rows.append(score)
    successes = sum(r["success"] for r in rows)
    summary = dict(original, mode="recorded_with_waypoint_calibration", results=rows,
          successes=successes, success_rate=successes/len(rows),
          training_qualified=meets_threshold(successes, len(rows), original["replay_threshold_pct"]),
          original_successes=original["successes"], recovered=[a["episode"] for a, b in zip(rows, original["results"])
          if a["success"] and not b["success"]])
    write(output / "replay" / "summary.json", summary)
    return summary


def main():
    from prepare_stack import load_verified

    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("raw", "source", "out"):
        parser.add_argument("--" + key, type=Path, required=True)
    args = parser.parse_args()
    upload, _ = load_verified(args.raw, args.source)
    original = read(args.source / "replay" / "summary.json")
    repair(args.source, args.out, original, upload["episodes"])


if __name__ == "__main__":
    main()
