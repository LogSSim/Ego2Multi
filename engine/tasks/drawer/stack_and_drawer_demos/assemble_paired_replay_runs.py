"""Combine the qualified new replays with the frozen prior training and test splits."""
import argparse
from pathlib import Path

from capture_replay_gate import meets_threshold, threshold_for
from prepare_new_capture_batch import read, sha, write


def link(source, destination):
    source = source.resolve(strict=True)
    if destination.is_symlink() and destination.resolve() == source:
        return
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.symlink_to(source, target_is_directory=source.is_dir())


def coverage(summary, upload, names):
    rows = summary["results"]
    count = len(names)
    successes = sum(r["success"] for r in rows)
    if (upload["status"] != "verified" or len(rows) != count or set(names) != {r["episode"] for r in rows}
            or count != len({r["episode"] for r in rows}) or summary["successes"] != successes):
        raise ValueError("The physical replay does not cover the registered captures")
    return rows


def stack(args):
    previous = args.previous
    new = args.new
    out = args.out
    optimized = args.replays
    prior_replays = args.prior_replays / "qualified" if args.prior_replays else previous
    old_split = read(previous / "data_selection.json")["split"]
    old_replay = read(prior_replays / "replay" / "summary.json")
    old_gate = read(previous / "upload_verified.json")
    old_rows = {r["episode"]: r for r in old_replay["results"]}
    old_uploads = {r["episode"]: r for r in old_gate["episodes"]}
    new_gate = read(new / "upload_verified.json")
    new_replay = read(optimized / "replay" / "summary.json")
    new_names = [r["episode"] for r in new_gate["episodes"]]
    new_rows = {r["episode"]: r for r in coverage(new_replay, new_gate, new_names)}
    old_names = sum((old_split[k] for k in ("train", "validation", "test")), [])
    additional_old = [name for name in old_uploads if name not in old_names] if args.prior_replays else []
    old_names += additional_old
    split = dict(train=old_split["train"] + additional_old + new_names,
                 validation=old_split["validation"], test=old_split["test"])
    if set(old_names) & set(new_names) or not set(old_names) <= set(old_rows):
        raise ValueError("The prior Stack Blocks split has invalid or overlapping sources")
    if args.prior_replays and (set(old_names) != set(old_rows) or not old_replay["complete"]
                               or sha(args.prior_replays / "dimensions.json") != sha(new / "dimensions.json")):
        raise ValueError("The prior replays must cover the prior split with the new fixture dimensions")
    rows = [old_rows[k] for k in old_names] + [new_rows[k] for k in new_names]
    count = len(rows)
    successes = sum(r["success"] for r in rows)
    threshold = threshold_for(out.parent)
    if not meets_threshold(successes, count, threshold):
        raise ValueError(f"Combined Stack Blocks replay was {successes}/{count}; the training threshold is {threshold}%")
    for parent, names in ((prior_replays, old_names), (optimized, new_names)):
        for name in names:
            for directory in ("actions", "replay"):
                origin = parent / directory / name
                if origin.exists():
                    link(origin, out / directory / name)
    uploads = [old_uploads[k] for k in old_names] + new_gate["episodes"]
    write(out / "split.json", split)
    link(new / "dimensions.json" if args.prior_replays else previous / "dimensions.json", out / "dimensions.json")
    write(out / "upload_verified.json", dict(status="verified", episode_count=count, episodes=uploads,
          source_receipts=[str(previous / "upload_verified.json"), str(new / "upload_verified.json")]))
    write(out / "replay" / "summary.json", dict(mode="combined_qualified_capture_replays", complete=True,
          successes=successes, total=count, success_rate=successes/count, training_qualified=True,
          replay_threshold_pct=threshold, results=rows))
    write(out / "data_selection.json", dict(split=split, prior_capture_count=len(old_names),
          prior_replay_summary=str(prior_replays / "replay" / "summary.json"),
          new_capture_replay_successes=new_replay["successes"], new_capture_replay_total=len(new_names),
          new_replay_summary=str(optimized / "replay" / "summary.json"),
          training_source_count=sum(r["success"] and r["episode"] in split["train"] for r in rows)))


def drawer(args):
    previous, new, out = args.previous, args.new, args.out
    old_split = read(previous / "split.json")
    old_gate = read(previous / "transfer" / "complete.json")
    new_gate = read(new / "transfer" / "complete.json")
    old_rows = read(previous / "replay" / "summary.json")["results"]
    new_replay = read(new / "replay" / "summary.json")
    new_rows = coverage(new_replay, new_gate, new_gate["episodes"])
    if set(old_gate["episodes"]) & set(new_gate["episodes"]):
        raise ValueError("The previous and new Drawer captures overlap")
    rows = old_rows + new_rows
    successes = sum(r["success"] for r in rows)
    threshold = threshold_for(out.parent)
    new_successes = new_replay["successes"]
    write(new / "replay" / "summary.json", dict(new_replay, replay_threshold_pct=threshold,
          replay_gate=meets_threshold(new_successes, len(new_rows), threshold)))
    if not meets_threshold(successes, len(rows), threshold):
        raise ValueError(f"Combined Drawer replay was {successes}/{len(rows)}; the training threshold is {threshold}%")
    actions = {}
    for root, uploads in ((previous, old_gate["episodes"]), (new, new_gate["episodes"])):
        for name in uploads:
            link(root / "measurements" / (name + ".json"), out / "measurements" / (name + ".json"))
            for directory in ("actions", "replay"):
                link(root / directory / name, out / directory / name)
            source = root / "actions" / name / "actions_marker_ours.npz"
            evidence = read(source.parent / "receipt.json")
            action_hash = sha(source)
            if action_hash != evidence["actions_sha256"]:
                raise ValueError(f"Drawer action hash differs for {name}")
            actions[name] = dict(sha256=action_hash)
    split = dict(old_split, train=old_split["train"] + list(new_gate["episodes"]))
    write(out / "split.json", split)
    write(out / "transfer" / "complete.json", dict(status="verified",
          episodes={**old_gate["episodes"], **new_gate["episodes"]}, frames=old_gate["frames"]+new_gate["frames"],
          original_bytes=old_gate["original_bytes"]+new_gate["original_bytes"],
          source_receipts=[str(previous / "transfer" / "complete.json"), str(new / "transfer" / "complete.json")]))
    write(out / "actions_summary.json", dict(results=actions))
    write(out / "replay" / "summary.json", dict(episodes=len(rows), successes=successes, success_rate=successes/len(rows),
          replay_gate=True, replay_threshold_pct=threshold, fixture_only=False, new_capture_replay_successes=new_successes, results=rows))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=("stack_blocks", "drawer"))
    for key in ("previous", "new", "out"):
        parser.add_argument("--" + key, required=True, type=Path)
    parser.add_argument("--replays", type=Path, help="Qualified Stack Blocks replay directory")
    parser.add_argument("--prior-replays", type=Path, help="Prior Stack Blocks replays on the updated fixture")
    args = parser.parse_args()
    if args.task == "stack_blocks":
        if args.replays is None:
            parser.error("Stack Blocks needs --replays")
        stack(args)
    else:
        drawer(args)


if __name__ == "__main__":
    main()
