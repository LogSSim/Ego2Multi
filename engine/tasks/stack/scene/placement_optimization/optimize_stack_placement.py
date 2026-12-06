"""Compare object-guided waypoint variants against the verified 1118 stack replays."""

import argparse
from collections import Counter
import csv
import json
from pathlib import Path
import shutil

import mujoco
import numpy as np

from best_post_process.filtering import first_grasp_cycle
from new_skill_1118_remote_runtime import read
from pickplace_trajectory_optimization import PickPlaceConfig, optimize_pick_place
from prepare_stack import action_receipt, load_verified
from stack_physics import StackScene, replay
from transport import digest, json_write


def read_json(path):
    return json.loads(path.read_text())


def phase_rows(actions, baseline):
    start, stop = baseline["first_source_row"], baseline["exclusive_stop_row"]
    selection = slice(start, stop)
    _, _, cycle = first_grasp_cycle(
        actions["time_s"][selection], actions["frame_index"][selection],
        actions["grasp_state"][selection], actions["grasp_valid"][selection])
    if not baseline["complete_grasp_cycle"] or cycle["status"] != "selected_first_cycle":
        return None
    frames = actions["frame_index"]
    return tuple(int(np.searchsorted(frames, cycle[key])) for key in
                 ("close_frame_index", "reopen_frame_index"))


def trace_objects(env, qpos):
    data = mujoco.MjData(env.model)
    states = []
    for q in qpos:
        data.qpos[:] = q
        mujoco.mj_forward(env.model, data)
        red, green = data.body("red_body"), data.body("green_body")
        contacts, _ = env.contact(data)
        states.append((red.xpos.copy(), green.xpos.copy(), env.hand_pose(data),
                       float(red.xmat[8]), env.jaws <= contacts,
                       bool(env.hand_geoms & contacts), env.green in contacts))
    return dict(zip(("red", "green", "hand", "red_up", "bilateral", "hand_contact", "green_contact"),
                    (np.asarray(v) for v in zip(*states))))


def release_observation(actions, tracks, baseline, cycle):
    if cycle is None:
        return None
    reopen = cycle[1]
    start = baseline["first_source_row"]
    records = []
    for row in range(max(start, reopen - 15), min(reopen + 5, baseline["exclusive_stop_row"])):
        sample = row - start
        red_green = tracks["red"][sample] - tracks["green"][sample]
        hand_red = tracks["hand"][sample, :3, 3] - tracks["red"][sample]
        records.append(dict(
            frame=int(actions["frame_index"][row]), relative_time_s=round(
                float(actions["time_s"][row] - actions["time_s"][reopen]), 6),
            red_green_mm=np.round(1000 * red_green, 3).tolist(),
            horizontal_mm=round(float(np.linalg.norm(red_green[:2])) * 1000, 3),
            tcp_red_mm=np.round(1000 * hand_red, 3).tolist(),
            red_up=round(float(tracks["red_up"][sample]), 5),
            bilateral=bool(tracks["bilateral"][sample]),
            green_contact=bool(tracks["green_contact"][sample]),
        ))
    return records


def radial(actions, env, baseline, cycle):
    poses = actions["T_marker_grasp"]
    if cycle is None:
        return poses, dict(status="skipped_incomplete_cycle", changed_frames=0)
    # Each target is a fixed pinch-point reference above a measured reset center.
    pick = np.r_[env.meta["red_xyz_m"][:2], 2 * env.half_edge - .003]
    place = np.r_[env.meta["green_xyz_m"][:2], 4 * env.half_edge - .003]
    result, report = optimize_pick_place(
        actions["time_s"], actions["frame_index"], poses, actions["action_valid"],
        actions["grasp_state"], actions["grasp_valid"], pick, place,
        PickPlaceConfig(max_change_m=.015))
    return result["T_marker_grasp"], report


def updated_actions(original, poses, method, source_sha):
    result = original.copy()
    result["T_marker_grasp"] = poses
    position = poses[:, :3, 3].copy()
    result["position_marker_m"] = position
    result["action"] = original["action"].copy()
    result["action"][:, :3] = position
    metadata = json.loads(str(original["metadata_json"]))
    metadata.update(placement_optimization=method, original_1118_actions_sha256=source_sha)
    result["metadata_json"] = np.array(json.dumps(metadata, ensure_ascii=False))
    np.testing.assert_array_equal(poses[:, :3, :3], original["T_marker_grasp"][:, :3, :3])
    np.testing.assert_array_equal(poses[:, 3], original["T_marker_grasp"][:, 3])
    return result


def save_replay(root, folder, env, row, trial, actions):
    root.mkdir(parents=True, exist_ok=True)
    for name in ("scene.xml", "reconstruction.json", "scripted_control.json"):
        shutil.copyfile(folder / name, root / name)
    shutil.copytree(folder / "assets", root / "assets", dirs_exist_ok=True)
    commands = np.asarray(trial.actions)
    qpos = np.asarray(trial.pose_trace)
    start, stop = row["first_source_row"], row["exclusive_stop_row"]
    if trial.data.warning.number.any() or not np.isfinite(qpos).all():
        raise RuntimeError("Numerical warning or invalid poses in experimental replay")
    np.testing.assert_allclose(commands[:stop - start - 1, :3],
                               actions["T_marker_grasp"][start + 1:stop, :3, 3], atol=1e-10, rtol=0)
    np.testing.assert_array_equal(commands[:stop - start - 1, 7], actions["grasp_state"][start + 1:stop])
    trace_path = root / "trace.npz"
    np.savez_compressed(trace_path, qpos=qpos, commands=commands, source_frames=actions["frame_index"],
                        source_timestamps_ns=actions["head_image_timestamp_ns"],
                        source_T_marker_grasp=actions["T_marker_grasp"],
                        source_grasp_state=actions["grasp_state"], source_valid=actions["action_valid"])
    return digest(trace_path)


def evaluate(args, index, source, baseline):
    name = source["episode"]
    orig_file = args.source / "actions" / name / "actions_marker_ours.npz"
    folder = args.source / "replay" / name
    if not action_receipt(args.source, source):
        raise ValueError(f"Missing verified source actions for {name}")
    for label, file in (("source_actions", orig_file), ("trace", folder / "trace.npz"),
                        ("scene_xml", folder / "scene.xml"),
                        ("reset_geometry", args.source / "reset_geometry" / (name + ".json"))):
        if digest(file) != baseline[label + "_sha256"]:
            raise ValueError(f"{label} changed for {name}")

    original = read(orig_file)
    start, stop = baseline["first_source_row"], baseline["exclusive_stop_row"]
    with np.load(folder / "trace.npz", allow_pickle=False) as trace:
        for a, b in (("source_T_marker_grasp", "T_marker_grasp"), ("source_frames", "frame_index"),
                     ("source_grasp_state", "grasp_state"), ("source_timestamps_ns", "head_image_timestamp_ns")):
            np.testing.assert_array_equal(trace[a], original[b])
        qpos = trace["qpos"][:stop - start]

    # Replay the exact same XML, object placements, contact model, and timestep.
    env = StackScene(folder)
    try:
        or_tracks = trace_objects(env, qpos)
        cycle = phase_rows(original, baseline)
        if args.variant == "radial":
            poses, opt = radial(original, env, baseline, cycle)
        else:
            from stack_release_waypoints import optimize_release
            poses, opt = optimize_release(env, index, original, baseline, cycle, or_tracks)
        actions = updated_actions(original, poses, args.variant, baseline["source_actions_sha256"])
        delta = np.linalg.norm(poses[:, :3, 3] - original["position_marker_m"], axis=1)
        moved = delta > 1e-9
        if (moved & ~actions["action_valid"]).any():
            raise ValueError(f"Optimization changed an invalid frame for {name}")
        trial, row = replay(env, index, actions)
        np.testing.assert_equal([row["first_source_row"], row["exclusive_stop_row"]], [start, stop])
        traces = trace_objects(env, np.asarray(trial.pose_trace)[:stop - start])
        if not moved.any() and not np.array_equal(qpos, np.asarray(trial.pose_trace)[:stop - start]):
            raise ValueError(f"Unmodified replay changed its physics outcome for {name}")
        if args.variant == "radial":
            assert np.nanmax(delta) <= .015 + 1e-8
            if cycle is not None:
                assert not moved[cycle[1]:].any()
        action_dir = args.out / "actions" / name
        action_dir.mkdir(parents=True, exist_ok=True)
        action_path = action_dir / "actions_marker_ours.npz"
        np.savez_compressed(action_path, **actions)
        target = args.out / "replay" / name
        trace_sha = save_replay(target, folder, env, row, trial, actions)
    finally:
        env.close()

    stage = None
    if not row["success"]:
        stage = ("incomplete_action_cycle" if not row["complete_grasp_cycle"] else
                 "no_sustained_lift" if not row["lifted"] else "release_or_stack")
    row.update(episode=name, failure_stage=stage, mode=args.variant,
               original_success=baseline["success"], original_failure_stage=baseline["failure_stage"],
               original_final_center_distance_mm=baseline["final_center_distance_mm"],
               original_actions_sha256=baseline["source_actions_sha256"],
               original_trace_sha256=baseline["trace_sha256"], original_replay_stage=baseline["failure_stage"],
               source_actions_sha256=digest(action_path), trace_sha256=trace_sha,
               scene_xml_sha256=baseline["scene_xml_sha256"], gripper_profile=baseline["gripper_profile"],
               control_success=baseline["control_success"], reset_geometry_sha256=baseline["reset_geometry_sha256"],
               changed_frames=int(moved.sum()), max_xyz_delta_mm=1000 * float(np.nanmax(delta)),
               rotation_and_grasp_labels_preserved=True)
    evidence = dict(optimization=opt, original=release_observation(original, or_tracks, baseline, cycle),
                    optimized=release_observation(actions, traces, baseline, cycle))
    json_write(target / "placement_evidence.json", evidence)
    json_write(target / "result.json", row)
    return row


def summarize(args, rows, count, baseline_rows, split):
    successful = sum(r["success"] for r in rows)
    complete = len(rows) == count and not args.episode
    started = sum(r["original_success"] for r in rows)
    same = sum(r["original_success"] == r["success"] for r in rows)
    summary = dict(mode=args.variant, gripper_profile=rows[0]["gripper_profile"],
                   total=count, processed=len(rows), complete=complete,
                   successes=successful, original_successes=started,
                   success_rate=successful / len(rows), original_success_rate=started / len(rows),
                   recovered=[r["episode"] for r in rows if not r["original_success"] and r["success"]],
                   regressed=[r["episode"] for r in rows if r["original_success"] and not r["success"]],
                   unchanged_outcomes=same, failures=dict(Counter(r["failure_stage"] for r in rows
                                                                  if not r["success"])),
                   training_qualified=complete and 100 * successful >= 95 * count,
                   modified_episodes=sum(r["changed_frames"] > 0 for r in rows),
                   original_source_frames=sum(r["source_frames"] for r in rows),
                   scored_source_frames=sum(r["replayed_source_frames"] for r in rows),
                   splits={group: dict(total=sum(r["episode"] in split[group] for r in rows),
                                       successes=sum(r["episode"] in split[group] and r["success"] for r in rows),
                                       original_successes=sum(baseline_rows[r["episode"]]["success"]
                                                              for r in rows if r["episode"] in split[group]))
                           for group in ("train", "validation", "test")}, results=rows)
    if args.episode:
        json_write(args.out / "pilot_summary.json", summary)
    else:
        json_write(args.out / "replay" / "summary.json", summary)
        with (args.out / "replay" / "trials.csv").open("w") as stream:
            fields = ("episode", "original_success", "success", "original_failure_stage", "failure_stage",
                      "changed_frames", "max_xyz_delta_mm", "original_final_center_distance_mm",
                      "final_center_distance_mm", "stable_release_s", "lift_with_two_fingers_s",
                      "peak_table_force_n", "complete_grasp_cycle")
            writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(rows)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "source", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--variant", choices=("radial", "placement"), required=True)
    choice = parser.add_mutually_exclusive_group()
    choice.add_argument("--episode")
    choice.add_argument("--first")
    args = parser.parse_args()
    gate, _ = load_verified(args.data, args.source)
    baselines = {r["episode"]: r for r in read_json(args.source / "replay" / "summary.json")["results"]}
    split = read_json(args.source / "split.json")
    records = list(enumerate(gate["episodes"]))
    assert list(baselines) == [item["episode"] for _, item in records]
    if args.episode:
        records = [(i, item) for i, item in records if item["episode"] == args.episode]
    elif args.first:
        records.sort(key=lambda pair: pair[1]["episode"] != args.first)
    if not records:
        raise ValueError("No matching episodes to replay")
    rows = []
    for index, src in records:
        row = evaluate(args, index, src, baselines[src["episode"]])
        rows.append(row)
        print(json.dumps({k: row[k] for k in ("episode", "original_success", "success", "failure_stage",
                                               "changed_frames", "max_xyz_delta_mm",
                                               "final_center_distance_mm", "stable_release_s")}), flush=True)
    if not args.episode:
        order = {name: i for i, name in enumerate(baselines)}
        rows.sort(key=lambda row: order[row["episode"]])
    summary = summarize(args, rows, len(records), baselines, split)
    print(json.dumps({k: v for k, v in summary.items() if k != "results"}), flush=True)


if __name__ == "__main__":
    main()
