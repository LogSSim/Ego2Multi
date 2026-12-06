"""Combine the 30 + 20 trial windows and check pairing against the fresh 50-trial baseline."""
import argparse
import csv
import json
from pathlib import Path
from math import atan2, comb, degrees, hypot
from statistics import median


CONDITIONS = ("fixed", "moved", "fixed_screen")
MODELS = {"single": ("single_fix", "fix"), "dual": ("baseline", "fix_right"),
          "dual_pose": ("new", "fix_right"), "humanego": (None, "fix")}


def read(path):
    return json.loads(path.read_text())


def save_csv(path, rows):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def load_window(folder, ids, layout, condition):
    summary, rows, resets = (read(folder / (k + ".json")) for k in ("summary", "trials", "resets"))
    assert summary["layout"] == layout and summary["marker"] == condition
    assert [r["trial"] for r in rows] == [r["trial"] for r in resets] == list(ids)
    assert summary["trials"] == len(rows) and summary.get("first_trial", 0) == ids.start
    for key, field in (("successes", "success"), ("lifted", "lifted"), ("stable_placements", "placed_stable")):
        assert summary[key] == sum(r[field] for r in rows)
    assert all(r["initial_xy_m"] == reset["initial_xy_m"] for r, reset in zip(rows, resets))
    assert all(r["lifted"] == (r["lift_with_two_fingers_s"] + 1e-8 >= .1) and
               r["placed_stable"] == (r["stable_release_s"] + 1e-8 >= .5) and
               (not r["success"] or r["lifted"] and r["placed_stable"]) for r in rows)
    return rows, resets, summary["checkpoint_sha256"]


def compare(rows_a, rows_b):
    gained = sum(b["success"] and not a["success"] for a, b in zip(rows_a, rows_b, strict=True))
    lost = sum(a["success"] and not b["success"] for a, b in zip(rows_a, rows_b))
    n = gained + lost
    p = min(1., 2 * sum(comb(n, i) for i in range(min(gained, lost) + 1)) / 2**n)
    return dict(gained=gained, lost=lost, delta_percentage_points=100 * (gained - lost) / len(rows_a),
                exact_two_sided_p_unadjusted=p)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("root", "prior", "split"):
        parser.add_argument("--" + arg, type=Path, required=True)
    args = parser.parse_args()
    r = args.root
    split = read(r / "humanego_training/split.json")
    assert split == read(args.split) and len(split["train"]) == 49 and len(split["validation"]) == 1
    protocol = read(r / "prior_protocols/single.json")
    entries, stats, pairs, subgroups = [], [], {}, {}
    resets_by_condition, settled, data, hashes = {}, {}, {}, {}
    for c in CONDITIONS:
        for name, (prior_name, layout) in MODELS.items():
            windows = [(r / "humanego_lemon" / c, range(50))] if prior_name is None else [
                (args.prior / prior_name / c, range(30)),
                (r / "extension" / name / "ego_mixed" / layout / c, range(30, 50))]
            rows, resets = [], []
            for folder, ids in windows:
                records, initial, sha = load_window(folder, ids, layout, c)
                assert hashes.setdefault(name, sha) == sha
                rows.extend(records)
                resets.extend(initial)
            if prior_name:
                old = read(r / "prior_protocols" / (name + ".json"))
                new = read(r / "extension" / name / f"protocol_ego_mixed_{layout}_{c}_shard_0.json")
                assert old["initial_lemon_xy_m"] + new["initial_lemon_xy_m"] == [q["initial_xy_m"] for q in resets]
                for key in ("simulation", "scene_sha256", "lemon_seed", "board_seed", "fixed_solver_batch",
                            "initial_gripper", "screen_size_px", "fixed_extrinsics", "intrinsics", "right_camera",
                            "replanning_frames", "policy_s", "fps", "board_yaw_deg", "board_translation_per_axis_m"):
                    assert protocol[key] == old[key] == new[key], key
                assert old.get("ring_consensus", False) == new["ring_consensus"] == (layout == "fix_right")
            assert resets_by_condition.setdefault(c, resets) == resets
            assert settled.setdefault(c, [q["settled_xyz_m"] for q in rows]) == [q["settled_xyz_m"] for q in rows]
            data[c, name] = rows
            for q, reset in zip(rows, resets):
                board = reset["board_true"]
                first = q["observations"][0]
                assert first["frame"] == 0
                delta = q["tcp_minus_lemon_at_first_close_mm"]
                entries.append(dict(condition=c, model=name, trial=q["trial"], x_m=q["initial_xy_m"][0],
                                    y_m=q["initial_xy_m"][1], board_x_m=board[0][3], board_y_m=board[1][3],
                                    board_yaw_deg=degrees(atan2(board[1][0], board[0][0])),
                                    marker_ids=" ".join(map(str, reset["ids"])), success=int(q["success"]),
                                    lifted=int(q["lifted"]), stable_release=int(q["placed_stable"]),
                                    bilateral_contact=int(q["two_finger_contact"]), max_lift_mm=q["max_lift_mm"],
                                    closed=int(q["closed_at_least_once"]), first_close_xy_error_mm=None if delta is None else hypot(*delta[:2]),
                                    initial_pose_valid=int(first["lemon_valid"]), initial_center_error_mm=first["lemon_error_mm"]))
            obs = [o for q in rows for o in q["observations"]]
            count = sum(q["success"] for q in rows)
            stats.append(dict(condition=c, model=name, trials=len(rows), successes=count, sr_percent=100*count/len(rows),
                              successes_first30=sum(q["success"] for q in rows[:30]), successes_last20=sum(q["success"] for q in rows[30:]),
                              lifted=sum(q["lifted"] for q in rows), stable_release=sum(q["placed_stable"] for q in rows),
                              initial_pose_valid=sum(q["observations"][0]["lemon_valid"] for q in rows),
                              pose_valid_replans=sum(o["lemon_valid"] for o in obs), replans=len(obs),
                              center_error_median_mm=median(o["lemon_error_mm"] for o in obs if o["lemon_valid"]),
                              checkpoint_sha256=sha))
        for a, b in (("single", "dual"), ("dual", "dual_pose"), ("humanego", "single")):
            pairs.setdefault(c, {})[a + "_to_" + b] = compare(data[c, a], data[c, b])
    xy = [q["initial_xy_m"] for q in resets_by_condition["fixed"]]
    assert len(set(map(tuple, xy))) == len(xy) == 50
    assert all([q["initial_xy_m"] for q in rows] == xy for rows in resets_by_condition.values())
    assert hashes["single"] == hashes["dual"] != hashes["dual_pose"]
    for visible in (False, True):
        ids = [q["trial"] for q in data["fixed_screen", "single"] if q["observations"][0]["lemon_valid"] == visible]
        subgroups["FIX_valid" if visible else "FIX_missing"] = dict(
            trials=len(ids), ids=ids, successes={n: sum(data["fixed_screen", n][i]["success"] for i in ids) for n in MODELS})
    pose_rows = read(r / "reset_pose.json")
    pose_stats = {}
    for c in ("fixed", "fixed_screen"):
        for view, model in (("fix", "single"), ("fix_right", "dual")):
            group = sorted([q for q in pose_rows if q["condition"] == c and q["layout"] == view], key=lambda q: q["trial"])
            assert [o["trial"] for o in group] == list(range(50))
            for o, q in zip(group, data[c, model]):
                first = q["observations"][0]
                assert o["valid"] == first["lemon_valid"]
                assert not o["valid"] or abs(o["center_error_mm"] - first["lemon_error_mm"]) < .001
            common = [o for o in group if o["valid"] and data[c, "single"][o["trial"]]["observations"][0]["lemon_valid"]
                      and data[c, "dual"][o["trial"]]["observations"][0]["lemon_valid"]]
            pose_stats.setdefault(c, {})[view] = dict(valid=sum(o["valid"] for o in group), common=len(common),
                common_median_center_error_mm=median(o["center_error_mm"] for o in common),
                common_median_unsigned_long_axis_error_deg=median(o["unsigned_long_axis_error_deg"] for o in common))
    protocol.update(trials=50, initial_lemon_xy_m=xy)
    output = dict(protocol=protocol, cells=stats, paired=pairs, fixed_screen_by_initial_FIX_detection=subgroups,
                  paired_reset_pose=pose_stats, checkpoint_sha256=hashes, validation_recording=split["validation"][0])
    (r / "results.json").write_text(json.dumps(output, indent=2, allow_nan=False) + "\n")
    save_csv(r / "success_rates.csv", stats)
    save_csv(r / "trials.csv", entries)


if __name__ == "__main__":
    main()
