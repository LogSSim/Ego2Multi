"""Replay the full previous Stack Blocks batch with the wider support."""
import argparse
from pathlib import Path
import sys

from assemble_paired_replay_runs import link
from prepare_new_capture_batch import read, sha, write


def main():
    import cv2
    import prepare_stack

    from replay_stack import result_for, summarize

    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("prior", "out", "fixture"):
        parser.add_argument("--" + name, required=True, type=Path)
    parser.add_argument("--recorded", type=Path, help="Original verified capture preprocessing directory")
    parser.add_argument("--green-growth-m", required=True, type=float)
    args = parser.parse_args()
    cv2.setNumThreads(1)

    split = read(args.prior / "data_selection.json")["split"]
    recorded = args.recorded or args.prior.parent
    before = read(recorded / "replay" / "summary.json")
    before_by_name = {r["episode"]: r for r in before["results"]}
    upload = read(recorded / "upload_verified.json")["episodes"]
    if upload != read(args.prior / "upload_verified.json")["episodes"]:
        raise ValueError("Raw capture receipts differ between the prior experiment and original preprocessing")
    names = {row["episode"] for row in upload}
    if names != set(before_by_name) or not set(split["train"] + split["validation"] + split["test"]) <= names:
        raise ValueError("The previous replay and capture inventory disagree")
    dimensions = read(args.prior / "dimensions.json")
    dimensions["green_edge_xy_m"] = dimensions["edge_m"] + args.green_growth_m
    write(args.out / "dimensions.json", dimensions)
    fixture_sha = sha(args.fixture / "scene.xml")
    profile = before["gripper_profile"]
    rows = []
    for index, original in enumerate(upload):
        name = original["episode"]
        original_action = recorded / "actions" / name / "actions_marker_ours.npz"
        original_scene = recorded / "replay" / name
        previous = before_by_name[name]
        evidence = read(original_action.parent / "receipt.json")
        if (evidence["actions_sha256"] != previous["source_actions_sha256"]
                or evidence["verified_original_hdf5_sha256"] != original["files"]["episode.hdf5"]["sha256"]
                or sha(original_action) != previous["source_actions_sha256"]
                or sha(original_scene / "scene.xml") != previous["scene_xml_sha256"]):
            raise ValueError(f"The previous replay is inconsistent for {name}")
        scene = read(original_scene / "reconstruction.json")
        if scene["fixture_scene_sha256"] != fixture_sha or scene["gripper_profile"] != profile:
            raise ValueError(f"The previous scene used a different fixture or gripper for {name}")
        action_dir = args.out / "actions" / name
        old_action = args.prior / "actions" / name / original_action.name
        if action_dir.is_symlink():
            if action_dir.resolve() not in (original_action.parent.resolve(), old_action.parent.resolve()):
                raise ValueError(f"Unexpected action directory for {name}")
            action_dir.unlink()
        alias = action_dir / original_action.name
        if alias.is_symlink() and alias.resolve() != original_action.resolve():
            if alias.resolve() != old_action.resolve():
                raise ValueError(f"Unexpected previous input for {name}")
            alias.unlink()
        link(original_action, alias)
        write(action_dir / "receipt.json", dict(actions_sha256=previous["source_actions_sha256"],
              verified_original_hdf5_sha256=original["files"]["episode.hdf5"]["sha256"]))
        geometry = args.out / "reset_geometry" / (name + ".json")
        write(geometry, scene["fixed_geometry"])
        row = result_for(args.out, args.fixture, dimensions, original, index,
                         dict(actions_sha256=previous["source_actions_sha256"]), geometry, profile=profile)
        rows.append(row)
        print(dict(episode=name, success=row["success"], failure_stage=row["failure_stage"]), flush=True)
    if set(r["episode"] for r in rows) != names:
        raise ValueError("Resized replays do not cover the original capture inventory")
    summary = summarize(args.out / "replay", names, rows, profile)
    sys.path.append(str(Path(prepare_stack.__file__).with_name("placement_optimization")))
    from repair_stack_replays import repair

    qualified = repair(args.out, args.out / "qualified", summary, upload)
    print(dict(recorded_successes=summary["successes"], replay_successes=qualified["successes"],
               total=summary["total"],
               green_edge_xy_m=dimensions["green_edge_xy_m"]), flush=True)


if __name__ == "__main__":
    main()
