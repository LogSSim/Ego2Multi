"""Read and verify the replay criterion shared by both capture experiments."""
from pathlib import Path

from prepare_new_capture_batch import read


def threshold_for(experiment):
    config = read(experiment / "experiment.json")
    threshold = config["replay_threshold_pct"]
    if not isinstance(threshold, int) or not 0 < threshold <= 100 or Path(config["out"]) != experiment:
        raise ValueError(f"Invalid replay threshold configuration for {experiment}")
    return threshold


def meets_threshold(successes, total, threshold):
    return total > 0 and successes * 100 >= threshold * total


def training_replays(out):
    replay = read(out / "replay" / "summary.json")
    uploads = read(out / "upload_verified.json")
    rows = replay["results"]
    names = [r["episode"] for r in rows]
    successes = sum(r["success"] for r in rows)
    threshold = threshold_for(out.parent)
    if (not replay["complete"] or uploads["status"] != "verified" or not replay["training_qualified"]
            or len(rows) != len(set(names)) or len(rows) != replay["total"] or len(rows) != uploads["episode_count"]
            or names != [r["episode"] for r in uploads["episodes"]] or replay["successes"] != successes
            or replay["replay_threshold_pct"] != threshold or not meets_threshold(successes, len(rows), threshold)):
        raise ValueError(f"Unqualified Stack Blocks training inputs at the configured {threshold}% replay threshold")
    return replay
