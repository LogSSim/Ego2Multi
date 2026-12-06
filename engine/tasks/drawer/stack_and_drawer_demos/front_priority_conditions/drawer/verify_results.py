"""Validate paired rollouts and write the drawer comparison table."""

import argparse
import csv
import hashlib
from pathlib import Path

import numpy as np

from measure import load_json, write_json


METHODS = ("humanego","single","dual")
CONDITIONS = ("clear","occluded")


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream,"sha256").hexdigest()


def check_trial(path, row):
    with np.load(path,allow_pickle=False) as trace:
        qpos, command, drawer = [trace[name] for name in ("qpos","commands","drawer_m")]
    if (len(qpos) != len(drawer) or len(qpos) != len(command)+1 or len(command)!=row["actions"]
            or not all(np.isfinite(value).all() for value in (qpos,command,drawer))
            or abs(drawer[0]*1000-row["initial_mm"])>.001 or abs(drawer[-1]*1000-row["final_mm"])>.001):
        raise ValueError(f"Invalid recorded rollout {path}")
    expected = (row["first_finger_contact_s"] is not None and
                row["q_at_contact_mm"]-row["final_mm"] >= row["initial_mm"]-9-1e-8 and
                row["final_mm"] <= 5 and row["final_unloaded_closed_seconds"] >= .5-1e-8)
    if expected != row["success"]:
        raise ValueError(f"Incorrect success flag in {path}")


def aggregate(run, data, conditions=CONDITIONS, layout_checks=None):
    path = data/"placements.json"
    load_pose_protocol = load_json(data/"marker/manifest.json").get("dual_rgbd_pose") if layout_checks else None
    bank = load_json(path)
    frozen = {r["name"]:r for r in bank["test"]}
    initial_manifest = sha(path)
    replay = load_json(run/"replay/summary.json")
    layout_rows = {}
    if layout_checks is not None:
        audit = load_json(layout_checks)
        for c in conditions:
            group = audit["conditions"][c]
            if group["trials"] != len(frozen) or 100*group["successes"] < audit["threshold_pct"]*group["trials"]:
                raise ValueError(f"Insufficient physical replay for {c}")
        layout_rows = {(r["condition"],r["name"]):r for r in audit["results"]}
    originals = load_json(run/"transfer/complete.json")
    actions = load_json(run/"actions_summary.json")
    if set(originals["episodes"]) != set(actions["results"]) or len(frozen)!=len(bank["test"]):
        raise ValueError("Inconsistent drawer inventory")
    for row in replay["results"]:
        source = row["episode"]
        check_trial(run/"replay"/source/"trace.npz",row)
        check_trial(run/"replay"/source/"raw_trace.npz",row["raw"])
        path = run/"actions"/source/"actions_marker_ours.npz"
        if sha(path)!=actions["results"][source]["sha256"]:
            raise ValueError(f"Source action receipt mismatches {source}")
    comparison, trials = [], []
    files = {}
    for method in METHODS:
        for condition in conditions:
            folder = run/"evaluation"/method/condition
            rows = {}
            shards = set()
            checkpoints = set()
            for file in sorted(folder.glob("shard_*/summary.json")):
                report = load_json(file)
                if (report["method"]!=method or report["condition"]!=condition or
                        report["placement_sha256"]!=initial_manifest or report["shard"] in shards):
                    raise ValueError(f"Invalid evaluation identity {file}")
                shards.add(report["shard"])
                checkpoints.add(report["checkpoint_sha256"])
                for row in report["results"]:
                    name = row["name"]
                    initial = frozen[name]
                    if name in rows or any(row[key]!=value for key,value in initial.items()):
                        raise ValueError(f"Reset mismatch in {file}: {name}")
                    if layout_rows:
                        ref = layout_rows[condition,name]
                        for key in ("simulated_cabinet","board_true","marker_ids","front_camera","secondary_camera",
                                    "patch_box","patch_color","initial_knob_pixels"):
                            if row["layout"][key] != ref[key]:
                                raise ValueError(f"Changed {key} in {file}: {name}")
                        if method == "dual" and row["visible"] and len(row.get("rgbd_view_visibility",[]))!=len(row["visible"]):
                            raise ValueError(f"Missing dual RGB-D observations in {file}: {name}")
                        if method == "dual" and load_pose_protocol == "front_first_visible_rgbd_drawer_v1":
                            selections = row.get("pose_sources", [])
                            if len(selections) != len(row["visible"]):
                                raise ValueError(f"Missing per-object camera choices in {file}: {name}")
                            for choice, (front, side) in zip(selections, row.get("rgbd_view_visibility", []), strict=True):
                                expected = {k: "front" if a else "side" if b else "missing" for k,a,b in
                                            zip(("cabinet","knob"), front, side, strict=True)}
                                if choice != expected:
                                    raise ValueError(f"Incorrect camera choice in {file}: {name}")
                    check_trial(file.parent/name/"trace.npz",row)
                    rows[name]=row
                if report["trials"]!=len(report["results"]) or report["successes"]!=sum(r["success"] for r in report["results"]):
                    raise ValueError(f"Inconsistent shard counts {file}")
            if set(rows)!=set(frozen) or len(checkpoints)!=1:
                raise ValueError(f"Incomplete evaluation for {method} {condition}")
            count=sum(r["success"] for r in rows.values())
            row=dict(method=method,condition=condition,trials=len(rows),successes=count,
                     success_rate=count/len(rows),table_contact=sum(r["table_contact"] for r in rows.values()),
                     initial_drawer_seen=sum(bool(r["visible"] and r["visible"][0][1]) for r in rows.values()),
                     median_final_mm=float(np.median([r["final_mm"] for r in rows.values()])))
            comparison.append(row)
            trials.extend(dict(method=method,condition=condition,**r) for r in rows.values())
            files[f"{method}_{condition}"]=next(iter(checkpoints))
    if (len({files[f"humanego_{c}"] for c in conditions})!=1
            or len({v for k,v in files.items() if not k.startswith("humanego")})!=1):
        raise ValueError("Vision comparison must use the shared Marker-ICT checkpoint")
    baseline = run/"training_humanego/latest.pt"
    marker = run/"training_marker/policy.pt"
    if sha(baseline)!=files[f"humanego_{conditions[0]}"] or sha(marker)!=files[f"dual_{conditions[0]}"]:
        raise ValueError("Current trained checkpoints differ from the evaluated weights")
    with (run/"comparison.csv").open("w",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=list(comparison[0]))
        writer.writeheader()
        writer.writerows(comparison)
    artifact=dict(original_episodes=len(originals["episodes"]),original_frames=originals["frames"],
                  original_bytes=originals["original_bytes"],replay=replay,
                  raw_success=sum(r["raw"]["success"] for r in replay["results"]),cells=comparison,
                  heldout_replay=load_json(run/"test_fixture.json")["successes"],
                  heldout_source=bank["sources"]["test"],source_split=bank["sources"],
                  evaluations=len(trials),checkpoints=files)
    write_json(run/"verified_results.json",artifact)
    write_json(run/"evaluation"/"trials.json",trials)
    return artifact


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run",type=Path,required=True)
    parser.add_argument("--data",type=Path,required=True)
    parser.add_argument("--conditions",nargs="+",default=CONDITIONS)
    parser.add_argument("--layout-checks",type=Path)
    args=parser.parse_args()
    result=aggregate(args.run,args.data,args.conditions,args.layout_checks)
    print(result["cells"])
