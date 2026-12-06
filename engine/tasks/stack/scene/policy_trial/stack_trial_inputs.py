"""Bind verified captures and optimized actions to an isolated policy trial."""

import argparse
import json
from pathlib import Path

from transport import digest, json_write


def read_json(path):
    return json.loads(path.read_text())


def training_replays(out, *, allow_below_threshold=False):
    summary = read_json(out / "replay" / "summary.json")
    rows = summary["results"]
    upload = read_json(out / "upload_verified.json")
    names = [row["episode"] for row in rows]
    successes = sum(row["success"] for row in rows)
    if (not summary["complete"] or upload["status"] != "verified"
            or not len(rows) == summary["total"] == upload["episode_count"]
            or names != [row["episode"] for row in upload["episodes"]]
            or len(set(names)) != len(names) or successes != summary["successes"]):
        raise ValueError("Replay summary and verified capture manifest disagree")
    meets_threshold = 100 * successes >= 95 * len(rows)
    if summary["training_qualified"] != meets_threshold:
        raise ValueError("Replay threshold receipt and measured counts disagree")
    if not meets_threshold and not allow_below_threshold:
        raise ValueError("Replay is below the 95% training threshold")
    return summary


def bind_inputs(args):
    """Expose inputs read-only by convention. All generated files live in out."""
    out = args.out
    if out.resolve() != out or not out.is_relative_to("/opt/ego2multi/workspace/others"):
        raise ValueError(f"Output must be an independent canonical H20 result directory: {out}")
    originals = ("baseline", "dimensions.json", "split.json", "transfer", "upload_verified.json")
    for parent, names in ((args.original, originals), (args.optimized, ("actions", "replay"))):
        for name in names:
            origin = parent / name
            path = out / name
            if not origin.exists() or origin.resolve() != origin:
                raise ValueError(f"Missing or noncanonical source {origin}")
            if path.is_symlink() and path.resolve() == origin:
                continue
            path.symlink_to(origin, target_is_directory=origin.is_dir())
    summary = training_replays(out, allow_below_threshold=args.allow_below_replay_threshold)
    if summary["mode"] != "placement":
        raise ValueError("Expected the verified release-waypoint replays")
    if read_json(args.optimized.parent / "batch_verification.json")["variants"]["placement"]["verified_replays"] != summary["total"]:
        raise ValueError("The optimized replay batch has not been checked")
    split = read_json(out / "split.json")
    groups = {part: split[part] for part in ("train", "validation", "test")}
    flattened = [name for names in groups.values() for name in names]
    if len(flattened) != len(set(flattened)) or set(flattened) != {r["episode"] for r in summary["results"]}:
        raise ValueError("The frozen recording splits overlap or omit source episodes")
    passed = {r["episode"]: r for r in summary["results"] if r["success"]}
    fit = {part: [name for name in groups[part] if name in passed] for part in ("train", "validation")}
    if not all(fit.values()):
        raise ValueError("Each fitting split needs successful replay data")
    for name in flattened:
        row = next(r for r in summary["results"] if r["episode"] == name)
        action = out / "actions" / name / "actions_marker_ours.npz"
        scene = out / "replay" / name / "scene.xml"
        trace = scene.with_name("trace.npz")
        if (digest(action) != row["source_actions_sha256"] or digest(scene) != row["scene_xml_sha256"]
                or digest(trace) != row["trace_sha256"]):
            raise ValueError(f"Replay or optimized action provenance mismatch for {name}")
    manifest = dict(replay_source=str(args.optimized),
                    replay_summary_sha256=digest(out / "replay" / "summary.json"),
                    replay_successes=summary["successes"], replay_total=summary["total"],
                    meets_original_95_percent=summary["training_qualified"],
                    authorized_trial_below_threshold=bool(args.allow_below_replay_threshold
                                                         and not summary["training_qualified"]),
                    eligible_fit_capture_count=sum(map(len, fit.values())),
                    split={**fit, "test": groups["test"]},
                    fit_actions_sha256={name: passed[name]["source_actions_sha256"]
                                        for names in fit.values() for name in names})
    json_write(out / "data_selection.json", manifest)
    print(json.dumps(manifest), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("out", "original", "optimized"):
        parser.add_argument("--" + field, type=Path, required=True)
    parser.add_argument("--allow-below-replay-threshold", action="store_true")
    bind_inputs(parser.parse_args())
