"""Audit Red Setting 1 view parity and produce the single/dual table."""

import argparse
from collections import defaultdict
from functools import lru_cache
from hashlib import file_digest
import itertools
import json
from pathlib import Path


ROOT = Path("/opt/ego2multi/workspace/others/humanego/setting1_aligned_20261203/red")
BENCHMARK = Path("/opt/ego2multi/workspace/others/humanego/paired_settings_20261202")
BANK = BENCHMARK / "lemon_stack_diagnosis_20261203/training_region/red/red100.json"
CHECKPOINT = BENCHMARK / "red/free/marker/policy.pt"
ROBOTS = ("xarm7", "panda", "ur5e", "arx_r5")
CONDITIONS = ("fixed", "moved", "fixed_screen", "fixed_black")
VIEWS = ("single", "dual")
FLAGS = {"successes": "success", "lifted": "lifted", "bilateral": "two_finger_contact",
         "table_contact": "gripper_table_contact", "contacted_bowl": "contacted_bowl",
         "placed_stable": "placed_stable"}
CONTROLLER_PROOF = ("adapter", "controller_source_sha256", "geometry_sha256", "reset_models_sha256",
                    "training_manifest_sha256", "runner_sha256")


def read(path):
    return json.loads(path.read_text())


@lru_cache(maxsize=None)
def sha(path):
    with path.open("rb") as handle:
        return file_digest(handle, "sha256").hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def load_shards(root, bank_rows):
    expected = list(itertools.product(ROBOTS, CONDITIONS, VIEWS))
    received = {key: {} for key in expected}
    controller = {}
    sources = defaultdict(list)
    for receipt_path in sorted((root / "full").glob("*/*/*/*/receipt.json")):
        receipt = read(receipt_path)
        path = receipt_path.with_name("trials.json")
        key = receipt["robot"], receipt["condition"], receipt["view"]
        robot, condition, view = key
        require(key in received, f"Unexpected Red evaluation cell {key}")
        require(tuple(receipt_path.relative_to(root / "full").parts[:3]) == key, f"Red directory identity differs in {path}")
        require(receipt["task"] == "red" and receipt["setting"] == "free", f"Expected Red Setting 1 for {path}")
        require(receipt["checkpoint_sha256"] == sha(CHECKPOINT) and receipt["placements_sha256"] == sha(BANK),
                f"Wrong frozen Red checkpoint or placement bank for {path}")
        require(receipt["runner_sha256"] == sha(root / "scripts/eval_red_setting1_aligned.py"), f"Unexpected runner for {path}")
        require(receipt["trials_sha256"] == sha(path), f"Red trials differ from receipt {path}")
        require(receipt["pose_rule"] == "front_rgbd_then_side_rgbd_if_permitted" and receipt["table_guard"] == "official_native"
                and receipt["front_mask_policy"] == "screened_in_rgb_depth_before_pose_fit", f"Unexpected observation scope for {path}")
        require(receipt["episode_limit_s"] == 14 and receipt["policy_seed"] == 341125 and receipt["policy_solver_batch"] == 8,
                f"Unexpected Red evaluation protocol for {path}")
        require(receipt["policy_layout"] == ("fix_right" if view == "dual" else "fix"), f"Wrong Red policy layout {path}")
        proof = {field: receipt[field] for field in CONTROLLER_PROOF}
        controller.setdefault(robot, proof)
        require(proof == controller[robot], f"Red execution changed across view/condition for {path}")
        rows = read(path)
        indices = receipt["trial_indices"]
        require(len(rows) == len(indices) == receipt["trials"], f"Wrong Red shard count {path}")
        require(indices == list(range(indices[0], indices[-1] + 1)) and indices[0] % 8 == 0 and
                (indices[-1] % 8 == 7 or indices[-1] == 99), f"Red shard splits a solver batch {path}")
        require(receipt["trial_order"] == [r["episode"] for r in rows], f"Red trace order differs from receipt {path}")
        require(all(receipt[out] == sum(bool(r[flag]) for r in rows) for out, flag in FLAGS.items()),
                f"Red phase counts differ from receipt {path}")
        for index, row in zip(indices, rows, strict=True):
            require(0 <= index < 100 and index not in received[key], f"Wrong or duplicate Red trial {index}: {path}")
            require(row["trial"] == index and row["episode"] == bank_rows[index]["id"], f"Wrong Red layout at {index}: {path}")
            require(row["reset"]["source_episode"] == bank_rows[index]["source_episode"], f"Wrong Red source capture {path}")
            require(all(o["view_count"] == 1 + (view == "dual") and o["front_depth"] and
                        o["front_occluder"] == (condition in ("fixed_screen", "fixed_black")) and
                        (view == "dual" or not (o["right_depth_valid"] or any(o["view_valid"][1])))
                        for o in row["observations"]), f"Incorrect Red mask or view inclusion {path}")
            received[key][index] = row
        sources[key].append({"trials": str(path), "receipt": str(receipt_path), "trials_sha256": receipt["trials_sha256"]})
    return received, controller, sources


def run(root, partial):
    bank_rows = read(BANK)["placements"]
    require([p["index"] for p in bank_rows] == list(range(100)), "Red audited bank is incomplete")
    received, controller, sources = load_shards(root, bank_rows)
    results = []
    comparisons = []
    for robot, condition in itertools.product(ROBOTS, CONDITIONS):
        cells = {view: received[robot, condition, view] for view in VIEWS}
        matched = sorted(cells["single"].keys() & cells["dual"].keys())
        for idx in matched:
            require(cells["single"][idx]["reset"] == cells["dual"][idx]["reset"],
                    f"Red reset, board or occlusion changed across views for {robot}/{condition}/{idx}")
        if len(matched) == 100:
            gains = [cells["dual"][i]["episode"] for i in matched if cells["dual"][i]["success"] and not cells["single"][i]["success"]]
            losses = [cells["single"][i]["episode"] for i in matched if cells["single"][i]["success"] and not cells["dual"][i]["success"]]
            comparisons.append(dict(robot=robot, condition=condition, paired_trials=len(matched), dual_gained=gains, dual_lost=losses))
        for view, cell in cells.items():
            indices = sorted(cell)
            require(partial or indices == list(range(100)), f"Red cell {robot}/{condition}/{view} is incomplete ({len(indices)}/100)")
            if len(indices) != 100:
                continue
            counts = {out: sum(bool(r[flag]) for r in cell.values()) for out, flag in FLAGS.items()}
            results.append(dict(task="red", robot=robot, condition=condition, view=view, trials=len(indices),
                                checkpoint_sha256=sha(CHECKPOINT), placements_sha256=sha(BANK),
                                trial_indices=indices, trial_ids=[cell[i]["episode"] for i in indices],
                                raw_shards=sources[robot, condition, view], **counts))
    result = dict(task="red", checkpoint=str(CHECKPOINT), placements=str(BANK), checkpoint_sha256=sha(CHECKPOINT),
                  placements_sha256=sha(BANK), controllers=controller, cells=results, paired_comparisons=comparisons,
                  requested_cells=32, sealed_trials=sum(len(cell) for cell in received.values()),
                  complete=len(results) == 32)
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=ROOT)
    p.add_argument("--partial", action="store_true")
    args = p.parse_args()
    run(args.root, args.partial)
