"""Cross-check the finished paired simulation benchmarks and emit their measured results."""
from collections import Counter
from itertools import product
from pathlib import Path
import csv
import hashlib
import json
import sys

base = Path(sys.argv[1])
def load(path):
    return json.loads(path.read_text())

def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()

def roster(rows, present):
    names = [r["episode"] for r in present]
    assert len(rows) == len(names) == len(set(names))
    assert set(names) == {r["episode"] for r in rows}

def cells(rows, keys, expected, count):
    assert len(rows) == len(expected) == len({tuple(r[k] for k in keys) for r in rows})
    assert {tuple(r[k] for k in keys) for r in rows} == expected
    assert all(r["trials"] == count and 0 <= r["successes"] <= r["trials"] for r in rows)

robots = ("xarm7", "aloha2", "panda", "ur5e")
stack_methods = ("humanego", "single_fix", "ours")
stack_conditions = ("fixed", "moved", "fixed_screen", "fixed_black")
drawer_methods = ("humanego", "single", "dual")
drawer_conditions = ("clear", "occluded")
report = {}
selected_tasks = set(sys.argv[2:] or ("stack_blocks", "drawer"))
if not selected_tasks <= {"stack_blocks", "drawer"}:
    raise ValueError(f"Unknown tasks: {selected_tasks}")
for task, planned in (("stack_blocks", 30), ("drawer", 10)):
    if task not in selected_tasks:
        continue
    root = base / task
    status = load(root / "status.json")
    config = load(root / "experiment.json")
    assert status["stage"] == "complete"
    assert (root / "driver.exit").read_text().strip() == "0"
    comparison = Path(status["report"])
    assert comparison.is_relative_to(root) and sha(comparison) == status["sha256"]
    run = root / "run"
    training = load(run / "training_protocol.json")
    assert training["initialization"] == "random"
    assert training["same_marker_checkpoint_for_single_and_dual"]
    assert training["epochs"] == config["epochs"] and training["gradient_updates"] > 0
    requested = load(Path(config["inventory"]))[task]
    originals = Path(config["previous"])
    previous_transfer = load(originals / ("upload_verified.json" if task == "stack_blocks" else "transfer/complete.json"))
    assert previous_transfer["status"] == "verified"
    previous_uploads = (previous_transfer["episodes"] if task == "stack_blocks" else
                        list(previous_transfer["episodes"].values()))
    new_uploads = [load(Path(config["raw"]) / "_transfer" / (r["episode"] + ".json")) for r in requested]
    uploads = previous_uploads + new_uploads
    assert all(r["status"] == "verified" for r in new_uploads)
    assert len({r["files"]["episode.hdf5"]["sha256"] for r in uploads}) == len(uploads)
    direct = load(root / "intake" / "replay" / "summary.json")
    assert len(requested) == planned
    roster(requested, direct["results"])
    assert sum(int(r["success"]) for r in direct["results"]) == direct["successes"]
    prepared = load(run / "replay" / "summary.json")
    if task == "stack_blocks":
        selection = load(run / "data_selection.json")
        assert selection["new_capture_replay_total"] == planned
        gated = load(Path(selection["new_replay_summary"]))
        roster(requested, gated["results"])
        assert gated["complete"] and gated["total"] == planned
        admitted = gated["successes"]
        assert admitted == selection["new_capture_replay_successes"]
        assert admitted == sum(int(r["success"]) for r in gated["results"])
        old_upload = load(Path(config["previous_trial"]) / "upload_verified.json")["episodes"]
        old_direct = load(root / "resized_prior_replays" / "replay" / "summary.json")
        old_replay = load(Path(selection["prior_replay_summary"]))
        for stage in (old_direct, old_replay):
            roster(old_upload, stage["results"])
            assert stage["complete"] and stage["total"] == 21
            assert stage["successes"] == sum(int(r["success"]) for r in stage["results"])
        assert selection["prior_capture_count"] == 21 and old_direct["gripper_profile"] == direct["gripper_profile"]
        roster(old_upload + requested, prepared["results"])
        assert prepared["training_qualified"] and len(prepared["results"]) == 51
        assert admitted + old_replay["successes"] == prepared["successes"]
        original_prior, admitted_prior = old_direct["successes"], old_replay["successes"]
        audit_path = root / "native_evaluation" / "audit.json"
        audit = load(audit_path)
        assert audit["status"] == "verified" and audit["placement_count"] == 100
        assert audit["groups"] == 48 and audit["rollouts"] == 4800
        assert audit["repeat_prior_placements"] == 100
        bank = root / "native_evaluation" / "placements.json"
        prior = Path(config["previous_bank"]) / "placements.json"
        current_bank, prior_bank = load(bank), load(prior)
        assert sha(bank) == audit["placements_sha256"] and sha(prior) == current_bank["original_bank_sha256"]
        assert current_bank["validated_native_resets"] == 400
        nominal = ("id", "index", "source_episode", "red_spawn_xy_m", "green_spawn_xy_m")
        assert [[r[k] for k in nominal] for r in current_bank["placements"]] == [
            [r[k] for k in nominal] for r in prior_bank["placements"]]
        assert len(current_bank["placements"]) == 100 and float(current_bank["max_settled_coordinate_change_m"]) < 1e-8
        shape = current_bank["green_block_size_m"]
        assert all(abs(side - shape[2] - config["green_growth_m"]) < 1e-12 for side in shape[:2])
        cells(audit["by_body"], ("robot", "method", "condition"),
              set(product(robots, stack_methods, stack_conditions)), 100)
        cells(audit["pooled"], ("method", "condition"), set(product(stack_methods, stack_conditions)), 400)
        for method, condition in product(stack_methods, stack_conditions):
            body_total = sum(r["successes"] for r in audit["by_body"]
                             if r["method"] == method and r["condition"] == condition)
            assert body_total == next(r["successes"] for r in audit["pooled"]
                                      if r["method"] == method and r["condition"] == condition)
        ranked = audit["pooled"]
        original = direct["successes"]
        actual_placement_count = audit["placement_count"]
        checkpoint_consistent = audit["checkpoints"]["single_fix"] == audit["checkpoints"]["ours"]
        detail = dict(by_body=audit["by_body"], bearing=gated.get("mode"), placement_sha256=sha(bank),
                      native_models=list(current_bank["native_models"]), green_block_size_m=shape,
                      max_settled_coordinate_change_m=current_bank["max_settled_coordinate_change_m"])
    else:
        assert direct["episodes"] == planned and not direct["fixture_only"]
        admitted = direct["successes"]
        assert prepared["new_capture_replay_successes"] == admitted
        original = sum(int(r["raw"]["success"]) for r in direct["results"])
        old_replay = load(Path(config["previous_trial"]) / "replay" / "summary.json")
        assert old_replay["episodes"] == len(old_replay["results"]) == 7
        assert old_replay["successes"] == sum(int(r["success"]) for r in old_replay["results"])
        original_prior = sum(int(r["raw"]["success"]) for r in old_replay["results"])
        admitted_prior = old_replay["successes"]
        roster(requested + old_replay["results"], prepared["results"])
        assert len(prepared["results"]) == 17 and prepared["successes"] == admitted_prior + admitted
        audit_path = run / "verified_results.json"
        audit = load(audit_path)
        current = load(Path(config["processed"]) / "placements.json")
        prior = load(Path(config["previous_data"]) / "placements.json")
        assert len(current["test"]) == 100 and current["test"] == prior["test"]
        actual_placement_count = len(current["test"])
        assert audit["evaluations"] == 600 and audit["heldout_replay"] == 100
        ranked = audit["cells"]
        cells(ranked, ("method", "condition"), set(product(drawer_methods, drawer_conditions)), 100)
        checkpoint_consistent = len({sha for k, sha in audit["checkpoints"].items()
                                     if k.startswith(("single_", "dual_"))}) == 1
        detail = dict(bearing="geometry_retargeted_replay", heldout=audit["heldout_replay"])
    threshold = config["replay_threshold_pct"]
    assert (checkpoint_consistent and prepared["replay_threshold_pct"] == threshold
            and prepared["successes"] * 100 >= threshold * len(prepared["results"]))
    with comparison.open(newline="") as stream:
        text_rows = list(csv.DictReader(stream))
    assert {(r["method"], r["condition"], int(r["successes"]), int(r["trials"])) for r in text_rows} == {
            (r["method"], r["condition"], r["successes"], r["trials"]) for r in ranked}
    snapshots = [(r["episode"], bool(r["success"])) for r in prepared["results"]]
    direct_rows = (old_direct["results"] + direct["results"] if task == "stack_blocks" else
                   [dict(episode=r["episode"], success=r["raw"]["success"]) for r in prepared["results"]])
    initial_by_name = {r["episode"]: bool(r["success"]) for r in direct_rows}
    old_names = {r["episode"] for r in old_replay["results"]}
    failures = {r["episode"]: r.get("failure_stage") for r in prepared["results"] if not r["success"]}
    source_split = load(run / "split.json")
    roles = {name: role for role in ("train", "validation", "test") for name in source_split[role]}
    episode_details = [dict(episode=name, previous=name in old_names, role=roles[name],
                            direct=initial_by_name[name], calibrated=success, failure=failures.get(name))
                       for name, success in snapshots]
    assert len(episode_details) == len({r["episode"] for r in episode_details})
    report[task] = dict(episodes=episode_details, replay=dict(threshold_pct=threshold, trials=planned, original=original, qualified=admitted,
                                   prior_direct=original_prior, prior_qualified=admitted_prior, prior_trials=len(old_replay["results"]),
                                   combined_successes=prepared["successes"],
                                   combined_trials=len(prepared["results"]),
                                   failures=dict(Counter(r.get("failure_stage") or r.get("processing_error") or "unspecified"
                                                         for r in prepared["results"]
                                                         if not r["success"]))),
                        cells=ranked, training=training, placement_count=actual_placement_count,
                        source_paths=dict(audit=str(audit_path), comparison=str(comparison),
                                          raw_replay=str(root / "intake" / "replay" / "summary.json")),
                        **detail)
print(json.dumps(report, ensure_ascii=False, allow_nan=False))
