"""Verify complete paired Red R5 calibration results and export per-layout evidence."""
import argparse
from collections import Counter
import csv
from hashlib import file_digest
import json
from pathlib import Path


def read(path):
    return json.loads(path.read_text())


def sha(path):
    with path.open("rb") as handle:
        return file_digest(handle, "sha256").hexdigest()


def load_runs(root, receipt_name, authority, placements):
    rows = {}
    hashes = set()
    for path in sorted(root.glob("*/" + receipt_name)):
        receipt = read(path)
        file = path.with_name("trials.json")
        trials = read(file)
        if any(receipt.get(k) != v for k, v in authority.items()):
            raise ValueError(f"Unexpected run provenance in {path}")
        if (receipt["trials_sha256"] != sha(file) or receipt["trials"] != len(trials)
                or receipt["trial_indices"] != [row["trial"] for row in trials]):
            raise ValueError(f"Run receipt mismatch in {path}")
        for row in trials:
            index = row["trial"]
            if index in rows or row["episode"] != placements[index]["id"] or any(row.get("physics_warnings", [])):
                raise ValueError(f"Unexpected or duplicate trial in {path}: {index}")
            rows[index] = row
        code = receipt.get("adapter") or {k: receipt[k] for k in ("plan_source_sha256", "runner_source_sha256") if k in receipt}
        hashes.add(json.dumps(code, sort_keys=True))
    if sorted(rows) != list(range(100)) or len(hashes) != 1:
        raise ValueError(f"Expected 100 unique layouts from one runner under {root}; found {len(rows)}")
    return rows


def stats(rows):
    data = list(rows.values())
    metrics = ("success", "lifted", "two_finger_contact", "gripper_table_contact", "contacted_bowl")
    return {**{field: sum(row[field] for row in data) for field in metrics}, "trials": len(data)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prior", type=Path)
    parser.add_argument("calibration", type=Path)
    parser.add_argument("learned", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    bench = args.prior.parent / "paired_settings_20261202"
    bank = bench / "lemon_stack_diagnosis_20261203/training_region/red/red100.json"
    resets = args.prior / "red/arx_reset_v1/resets.json"
    checkpoint = bench / "red/free/marker/policy.pt"
    placements = read(bank)["placements"]
    certified = read(resets)
    initial = certified["robots"]["arx_r5"]
    authority = dict(task="red", robot="arx_r5", placements_sha256=sha(bank),
                     reset_models_sha256=sha(resets), geometry_sha256=certified["geometry_sha256"])
    policy = dict(**authority, setting="free", method="ours", condition="fixed", checkpoint_sha256=sha(checkpoint))
    previous = args.prior / "red/official_full"
    runs = {
        name: load_runs(previous / name / "arx_r5", "retest_receipt.json", dict(**policy, variant=name), placements)
        for name in ("direct", "early")
    }
    runs["old_known"] = load_runs(args.prior / "red/physical_reference/arx_r5", "reference_receipt.json",
                                 dict(**authority, variant="known_position_reference"), placements)
    runs["new_known"] = load_runs(args.calibration / "reference/full_v1", "reference_receipt.json",
                                 dict(**authority, variant="calibrated_known_position_reference",
                                      policy_used=False, native_table_guard=True, physics_contacts=True), placements)
    runs["new_learned"] = load_runs(args.learned, "receipt.json",
                                   dict(**policy, variant="calibrated_live_rgbd", policy_views="fix_right"), placements)
    summary = {name: stats(rows) for name, rows in runs.items()}
    summary["stage_status_learned"] = Counter()
    summary["stage_status_known"] = Counter()
    summary["groups"] = []
    lessons = []
    for p in placements:
        i, key = p["index"], p["id"]
        row = dict(trial=i, placement=key, capture=p["source_episode"])
        for name, rows in runs.items():
            trial = rows[i]
            if trial.get("settled_xyz_m") != initial[key]["red"]:
                raise ValueError(f"Reset mismatch for {name}: {key}")
            row.update({name + "_" + metric: int(trial[metric]) for metric in ("success", "lifted", "gripper_table_contact")})
        learned = runs["new_learned"][i]
        attempts = learned.get("adapter_attempts", [])
        row["learned_status"] = attempts[-1]["status"] if attempts else learned["adapter_final_phase"]
        row["learned_verified_trial_lift"] = int(any("trial_lift_verified_frame" in a for a in attempts))
        if attempts:
            row["learned_perception"] = attempts[-1]["perception"]
        else:
            row["learned_perception"] = ""
        row["learned_released"] = int(any(a["status"] == "released" for a in attempts))
        row["known_status"] = runs["new_known"][i]["calibrated_grasp"]["status"]
        summary["stage_status_learned"][row["learned_status"]] += 1
        summary["stage_status_known"][row["known_status"]] += 1
        lessons.append(row)
    for source in dict.fromkeys(p["source_episode"] for p in placements):
        group = [row for row in lessons if row["capture"] == source]
        summary["groups"].append({"capture": source, "trials": len(group), **{
            field: sum(row[field] for row in group)
            for field in ("old_known_success", "new_known_success", "new_learned_success", "new_learned_lifted",
                          "learned_verified_trial_lift", "learned_released")
        }})
    untouched = [row for row in lessons if row["trial"] % 20 not in (6, 14)]
    summary["learned_outside_pilot"] = dict(
        trials=len(untouched), success=sum(row["new_learned_success"] for row in untouched),
        lifted=sum(row["new_learned_lifted"] for row in untouched),
    )
    summary["learned_controlled_release_successes"] = sum(
        row["learned_released"] and row["new_learned_success"] for row in lessons
    )
    with args.output.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(lessons[0]))
        writer.writeheader()
        writer.writerows(lessons)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
