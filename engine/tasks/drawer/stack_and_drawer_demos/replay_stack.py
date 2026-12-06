"""Replay and score all 21 native stack-block trajectories using the Lemon contact protocol."""
import argparse
import csv
import json
from pathlib import Path

import cv2
import numpy as np

from new_skill_1118_remote_runtime import read
from prepare_stack import action_receipt, load_verified
from capture_replay_gate import meets_threshold, threshold_for
from stack_physics import StackScene, build_scene, replay, scripted, video
from transport import digest, json_write


FIELDS = ("episode", "success", "two_finger_contact", "lifted", "placed_stable", "resting_on_green",
          "complete_grasp_cycle", "source_frames", "valid_actions", "replayed_source_frames",
          "max_lift_mm", "lift_with_two_fingers_s", "stable_release_s", "final_center_distance_mm",
          "gripper_table_contact", "peak_table_force_n", "control_success", "failure_stage", "error")


def result_for(out, fixture, dimensions, original, index, action, geometry,
               *, directory="replay", profile="lemon_fixture"):
    ep = original["episode"]
    scene_dir = out / directory / ep
    if geometry is None:
        cause = "reset_geometry"
        details = json.loads((out / "geometry_status.json").read_text())["errors"]
        return dict(episode=ep, source_frames=original["frames"], success=False,
                    failure_stage=cause, error=details.get(ep, "No reconstructed scene"))
    if action is None:
        cause = "action_extraction"
        details = json.loads((out / "action_status.json").read_text())["errors"]
        return dict(episode=ep, source_frames=original["frames"], success=False,
                    failure_stage=cause, error=details.get(ep, "No verified original action sequence"))

    source_sha = action["actions_sha256"]
    geom_sha = digest(geometry)
    dimensions_sha = digest(out / "dimensions.json")
    fixture_sha = digest(fixture / "scene.xml")
    physics_sha = digest(Path(__file__).with_name("stack_physics.py"))
    saved = scene_dir / "result.json"
    trace = scene_dir / "trace.npz"
    hashes = dict(source_actions_sha256=source_sha, reset_geometry_sha256=geom_sha, gripper_profile=profile,
                  dimensions_sha256=dimensions_sha, fixture_scene_sha256=fixture_sha,
                  physics_source_sha256=physics_sha)
    if saved.is_file() and trace.is_file():
        row = json.loads(saved.read_text())
        if all(row.get(k) == value for k, value in hashes.items()) and row["trace_sha256"] == digest(trace):
            return row

    env = None
    control = None
    try:
        record = json.loads(geometry.read_text())
        build_scene(fixture, scene_dir, record, dimensions, profile=profile)
        env = StackScene(scene_dir)
        seq = read(out / "actions" / ep / "actions_marker_ours.npz")
        try:
            control = scripted(env, index).report(env)
        except (ValueError, RuntimeError, AssertionError) as err:
            control = dict(success=False, error=str(err))
        json_write(scene_dir / "scripted_control.json", control)
        trial, row = replay(env, index, seq)
        if trial.data.warning.number.any() or not np.isfinite(trial.pose_trace).all():
            raise RuntimeError("MuJoCo reported a numerical warning or nonfinite state")
        np.savez_compressed(
            trace, qpos=np.asarray(trial.pose_trace), commands=np.asarray(trial.actions),
            source_frames=seq["frame_index"], source_timestamps_ns=seq["head_image_timestamp_ns"],
            source_T_marker_grasp=seq["T_marker_grasp"], source_grasp_state=seq["grasp_state"],
            source_valid=seq["action_valid"],
        )
    except (ValueError, RuntimeError, AssertionError) as err:
        return dict(episode=ep, source_frames=original["frames"], success=False,
                    failure_stage="physics", error=str(err),
                    control_success=bool(control and control["success"]), **hashes)
    finally:
        if env is not None:
            env.close()

    stage = None
    if not row["success"]:
        stage = ("incomplete_action_cycle" if not row["complete_grasp_cycle"] else
                 "no_sustained_lift" if not row["lifted"] else "release_or_stack")
    row.update(episode=ep, failure_stage=stage, control_success=control["success"],
               trace_sha256=digest(trace), scene_xml_sha256=digest(scene_dir / "scene.xml"), **hashes)
    json_write(saved, row)
    return row


def summarize(replay, expected, rows, profile):
    successes = sum(bool(row["success"]) for row in rows)
    complete = len(rows) == len(expected)
    totals = {field: sum(bool(row.get(field)) for row in rows) for field in
              ("two_finger_contact", "lifted", "placed_stable", "complete_grasp_cycle", "control_success")}
    counts = {field: sum(int(row.get(field, 0)) for row in rows) for field in
              ("source_frames", "valid_actions", "replayed_source_frames")}
    threshold = threshold_for(replay.parent.parent)
    status = dict(mode="recorded_1118", gripper_profile=profile, total=len(expected), processed=len(rows),
                  replayed=sum("error" not in row for row in rows), successes=successes, complete=complete,
                  success_rate=successes / len(expected) if complete else None,
                  replay_threshold_pct=threshold, training_qualified=complete and meets_threshold(successes, len(expected), threshold),
                  lift_m=.030, two_finger_lift_hold_s=.10, stable_stack_s=.50,
                  **totals, **counts, results=rows)
    json_write(replay / "summary.json", status)
    partial = replay / "trials.csv.partial"
    with partial.open("w") as file:
        csv_writer = csv.DictWriter(file, fieldnames=FIELDS, extrasaction="ignore")
        csv_writer.writeheader()
        csv_writer.writerows(rows)
    partial.replace(replay / "trials.csv")
    return status


def previews(replay, rows):
    eligible = [row for row in rows if "error" not in row]
    samples = []
    pools = (eligible, [row for row in eligible if row["success"]],
             [row for row in eligible if not row["success"] and row["lifted"]])
    for pool in pools:
        if pool and pool[0]["episode"] not in samples:
            samples.append(pool[0]["episode"])
    for ep in samples:
        directory = replay / ep
        with np.load(directory / "trace.npz") as trace:
            outcome = "stacked" if next(row for row in rows if row["episode"] == ep)["success"] else "failed"
            video(directory, directory / "preview.mp4", trace["qpos"],
                  f"Recorded 1118   {ep.split('_')[2]}   {outcome}")
    json_write(replay / "preview_manifest.json", dict(episodes=samples))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "out", "fixture"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--skip-previews", action="store_true")
    args = parser.parse_args()
    cv2.setNumThreads(1)
    gate, expected = load_verified(args.data, args.out)
    profile_path = args.out / "replay_profile.json"
    profile = json.loads(profile_path.read_text())["selected"] if profile_path.is_file() else "lemon_fixture"
    attempts = [("replay", profile)]
    if profile != "lemon_fixture":
        attempts.insert(0, ("replay_lemon_fixture", "lemon_fixture"))
    dimensions = json.loads((args.out / "dimensions.json").read_text())
    records = gate["episodes"]
    for directory, tested in attempts:
        dest = args.out / directory
        dest.mkdir(exist_ok=True)
        rows = []
        for index, src in enumerate(records):
            ep = src["episode"]
            geometry = args.out / "reset_geometry" / f"{ep}.json"
            row = result_for(args.out, args.fixture, dimensions, src, index,
                             action_receipt(args.out, src), geometry if geometry.is_file() else None,
                             directory=directory, profile=tested)
            rows.append(row)
            summarize(dest, expected, rows, tested)
            print(json.dumps(dict(profile=tested, episode=ep, success=row["success"],
                                  failure_stage=row["failure_stage"])), flush=True)
        summary = summarize(dest, expected, rows, tested)
        print(json.dumps({k: v for k, v in summary.items() if k != "results"}), flush=True)
        if directory == "replay" and not args.skip_previews:
            previews(dest, rows)



if __name__ == "__main__":
    main()
