"""Verify matched resets and score the fixed-marker intervention on both sets of positions."""
import argparse
import csv
import json
from math import comb, hypot
from pathlib import Path
from statistics import median


def read(path):
    return json.loads(path.read_text())


def previous(file, model):
    with file.open() as stream:
        rows = [r for r in csv.DictReader(stream) if r["condition"] == "fixed" and r["model"] == model]
    return {int(r["trial"]): dict(xy=(float(r["x_m"]), float(r["y_m"])),
                closed=bool(int(r["closed"])), contact=bool(int(r["bilateral_contact"])),
                lift=bool(int(r["lifted"])), success=bool(int(r["success"])),
                close_xy=float(r["first_close_xy_error_mm"]) if r["first_close_xy_error_mm"] else None)
            for r in rows}


def load_run(path, ids, weight):
    summary = read(path / "summary.json")
    assert summary["marker"] == "fixed" and summary["checkpoint_sha256"] == weight
    records, resets = read(path / "trials.json"), read(path / "resets.json")
    assert [r["trial"] for r in records] == [r["trial"] for r in resets] == list(ids)
    trials = {}
    for row, reset in zip(records, resets, strict=True):
        assert row["initial_xy_m"] == reset["initial_xy_m"] and row["calibrated"]
        assert row["lifted"] == (row["lift_with_two_fingers_s"] + 1e-8 >= .10)
        assert row["placed_stable"] == (row["stable_release_s"] + 1e-8 >= .50)
        assert not row["success"] or row["lifted"] and row["placed_stable"]
        delta = row["tcp_minus_lemon_at_first_close_mm"]
        obs = row["observations"][0]
        assert obs["frame"] == 0
        trials[row["trial"]] = dict(xy=tuple(row["initial_xy_m"]), closed=row["closed_at_least_once"],
            contact=row["two_finger_contact"], lift=row["lifted"], success=row["success"],
            close_xy=hypot(*delta[:2]) if delta is not None else None,
            raw_axis_y=None if obs.get("raw_axis") is None else obs["raw_axis"][1])
    for k, field in (("successes", "success"), ("lifted", "lift")):
        assert summary[k] == sum(r[field] for r in trials.values())
    return trials, resets


def score(rows):
    return dict(n=len(rows), **{k: sum(r[k] for r in rows.values()) for k in ("closed", "contact", "lift", "success")},
                first_close_xy_median_mm=median(r["close_xy"] for r in rows.values() if r["close_xy"] is not None))


def paired(before, after):
    assert before.keys() == after.keys()
    gain = [i for i, r in before.items() if not r["success"] and after[i]["success"]]
    loss = [i for i, r in before.items() if r["success"] and not after[i]["success"]]
    discordant = len(gain) + len(loss)
    p = min(1., 2 * sum(comb(discordant, j) for j in range(min(len(gain), len(loss)) + 1)) / 2**discordant)
    return dict(gains=gain, losses=loss, delta_pp=100 * (len(gain) - len(loss)) / len(before),
                mcnemar_exact_two_sided_p=p)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--prior", type=Path, required=True)
    args = parser.parse_args()
    out = args.root
    plan = read(out / "selection.json")
    candidates = plan["full_dual_candidates_in_tie_break_order"]
    weight = plan["checkpoint_sha256"]
    groups = {"development": {}, "holdout": {}}
    reference_resets = {}

    def add(part, name, folder):
        bounds = plan["development_trial_ids_inclusive" if part == "development" else "confirmatory_trial_ids_inclusive"]
        data, resets = load_run(out / folder, range(bounds[0], bounds[1]+1), weight)
        assert reference_resets.setdefault(part, resets) == resets, (part, name, "unpaired resets")
        groups[part][name] = data

    for model in ("single", "dual"):
        groups["development"][model] = previous(args.prior / "trials.csv", model)
    for name in ("dual_pose_fix_rgb", "fix_pose_dual_rgb", "reproduce_dual"):
        add("development", name, "diagnosis/" + name)
    for name in candidates:
        add("development", name, "development/" + name)
    selected = max(candidates, key=lambda name: score(groups["development"][name])["success"])
    frozen = read(out / "chosen.json")
    assert frozen["selected"] == selected
    add("holdout", "dual", "holdout/base/ego_mixed/fix_right/fixed")
    add("holdout", "single", "holdout/mono/ego_mixed/fix/fixed")
    add("holdout", selected, "holdout/" + selected)
    source_run = read(out / "development" / selected / "protocol.json")
    test_run = read(out / "holdout" / selected / "protocol.json")
    for key in ("source_sha256", "checkpoint_sha256", "scene_sha256", "right_calibration_sha256",
                "align_axis", "grasp_offset_m", "grasp_offset_training_records", "pose_views",
                "rgb_views", "ring_consensus", "fps", "replan_frames", "max_seconds",
                "condition", "solver_batch", "lemon_seed", "board_seed"):
        assert source_run[key] == test_run[key], key
    assert test_run["source_sha256"] == frozen["selected_source_sha256"]
    control = read(out / "holdout/base/protocol_ego_mixed_fix_right_fixed_shard_0.json")
    for field, other in (("scene_sha256", "scene_sha256"), ("fps", "fps"), ("policy_s", "max_seconds"),
                         ("replanning_frames", "replan_frames"), ("fixed_solver_batch", "solver_batch"),
                         ("lemon_seed", "lemon_seed"), ("board_seed", "board_seed"),
                         ("ring_consensus", "ring_consensus")):
        assert control[field] == test_run[other], field

    scores, comparisons, subgroups, csv_rows = {}, {}, {}, []
    for part, cases in groups.items():
        base, chosen = cases["dual"], cases[selected]
        assert len(base) == len(set(r["xy"] for r in base.values())) == 50
        scores[part] = {name: score(data) for name, data in cases.items()}
        comparisons[part] = {name: paired(base, data) for name, data in cases.items() if name != "dual"}
        for name, data in cases.items():
            assert {(i, d["xy"]) for i, d in data.items()} == {(i, d["xy"]) for i, d in base.items()}, name
        source = cases["reproduce_dual"] if part == "development" else chosen
        assert all(r["raw_axis_y"] is not None for r in source.values())
        subgroups[part] = {}
        for sign in ("negative_y", "positive_y"):
            ids = [i for i, r in source.items() if (r["raw_axis_y"] < 0) == (sign == "negative_y")]
            subgroups[part][sign] = {name: dict(n=len(ids),
                **{key:sum(data[i][key] for i in ids) for key in ("closed", "contact", "lift", "success")})
                for name, data in cases.items()}
        for i, row in base.items():
            csv_rows.append(dict(split=part, trial=i, x_m=row["xy"][0], y_m=row["xy"][1],
                                 first_raw_long_axis_marker_y=source[i]["raw_axis_y"],
                                 **{f"{name}_{key}":int(data[i][key]) for name, data in cases.items()
                                    for key in ("closed", "lift", "success")}))
    old, new = groups["development"]["dual"], groups["holdout"]["dual"]
    assert {r["xy"] for r in old.values()}.isdisjoint(r["xy"] for r in new.values())
    parity = {k: [i for i in old if old[i][k] != groups["development"]["reproduce_dual"][i][k]]
              for k in ("closed", "contact", "lift", "success")}
    training = read(out / "training_inputs.json")["summary"]
    result = dict(selected=selected, scores=scores, versus_dual=comparisons, by_initial_axis=subgroups,
                  baseline_reproduction_disagreements=parity, training=training)
    (out / "metrics.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    with (out / "paired_trials.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(csv_rows[0]))
        writer.writeheader()
        writer.writerows(csv_rows)
    print(json.dumps(dict(selected=selected, development=scores["development"][selected],
                          holdout=scores["holdout"][selected], baseline_reproduction_disagreements=parity)))


if __name__ == "__main__":
    main()
