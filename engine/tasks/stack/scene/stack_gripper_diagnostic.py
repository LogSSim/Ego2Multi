"""Isolate the effects of fingertip geometry and closing force with identical recorded commands."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import shutil
from xml.etree import ElementTree as ET

from new_skill_1118_remote_runtime import read
from stack_physics import GRIPPER_PROFILES, StackScene, adjust_gripper, replay, scripted
from transport import digest, json_write

def with_profile(source, profile, destination):
    destination.mkdir(parents=True, exist_ok=True)
    tree = ET.parse(source / "scene.xml")
    root = tree.getroot()
    adjust_gripper(root, profile)
    tree.write(destination / "scene.xml", encoding="utf-8", xml_declaration=True)
    for file in ("reconstruction.json", "trajectory.npz"):
        shutil.copyfile(source / file, destination / file)
    link = destination / "assets"
    if not link.exists():
        link.symlink_to(source / "assets", target_is_directory=True)


def check(task):
    base, name, episode = task
    frozen = base / "scene_control_preflight" / episode
    directory = base / "gripper_diagnostic" / name / episode
    with_profile(frozen, name, directory)
    env = StackScene(directory)
    actions = base / "actions" / episode / "actions_marker_ours.npz"
    control_ok = False
    try:
        control_ok = bool(scripted(env, 0).success)
        trial, result = replay(env, 0, read(actions))
        if trial.data.warning.number.any():
            raise ValueError("Numerical warning in exact replay")
    except (ValueError, RuntimeError, AssertionError) as err:
        return dict(profile=name, episode=episode, control_success=control_ok, success=False,
                    peak_table_force_n=None, error=str(err))
    finally:
        env.close()
    r = {field: result[field] for field in ("success", "lifted", "stable_release_s", "max_lift_mm",
                                            "complete_grasp_cycle", "final_center_distance_mm",
                                            "peak_table_force_n", "replayed_source_frames")}
    return dict(profile=name, episode=episode, control_success=control_ok,
                source_actions_sha256=digest(actions), **r)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--episode", action="append", required=True)
    parser.add_argument("--select", action="store_true")
    args = parser.parse_args()
    directory = args.out / "gripper_diagnostic"
    directory.mkdir(exist_ok=True)
    split = json.loads((args.out / "split.json").read_text())
    if not set(args.episode) <= set(split["train"]):
        raise ValueError("Gripper calibration must use training captures")
    if args.select and len(args.episode) < 6:
        raise ValueError("Shared gripper selection requires at least six training clips")
    work = [(args.out, profile, ep) for profile in GRIPPER_PROFILES for ep in args.episode]
    with ProcessPoolExecutor(max_workers=6) as pool:
        records = list(pool.map(check, work))
    summary = directory / ("comparison_" + str(len(args.episode)) + ".json")
    json_write(summary, dict(profiles=GRIPPER_PROFILES, records=records))
    if args.select:
        import statistics

        scores = []
        for profile in GRIPPER_PROFILES:
            cases = [row for row in records if row["profile"] == profile]
            scores.append(dict(profile=profile, scripted=sum(r["control_success"] for r in cases),
                               recorded=sum(r["success"] for r in cases),
                               median_peak_table_force_n=statistics.median(r["peak_table_force_n"] or 0. for r in cases)))
        feasible = [row for row in scores if row["scripted"] == len(args.episode)]
        best = max(feasible, key=lambda row: (row["recorded"], -row["median_peak_table_force_n"]))
        decision = dict(selected=best["profile"], calibration_episodes=args.episode, candidates=scores,
                        calibration_sha256=digest(summary), exact_source_commands=True)
        json_write(args.out / "replay_profile.json", decision)
        print(json.dumps(decision), flush=True)
    for row in records:
        print({k:v for k,v in row.items() if k != "source_actions_sha256"},flush=True)


if __name__ == "__main__":
    main()
