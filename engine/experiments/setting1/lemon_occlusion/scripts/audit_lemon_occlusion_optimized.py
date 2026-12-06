"""Verify updated Lemon cells against their original frozen runtime and pairing."""

import argparse
from collections import Counter
import hashlib
import itertools
import json
from pathlib import Path


ROOT = Path("/opt/ego2multi/workspace/others/humanego/lemon_occlusion_optimized_20261203")
OLD = ROOT.parent / "setting1_aligned_20261203/lemon/raw"
ROBOTS = ("xarm7", "panda", "ur5e", "arx_r5")
CONDITIONS = ("fixed", "moved", "fixed_screen", "fixed_black")
VIEWS = ("single", "dual")
SPANS = ((0, 24), (24, 48), (48, 72), (72, 100))
COMMON = ("checkpoint_sha256", "manifest_sha256", "placements_sha256", "scene_sha256",
          "initial_configuration_sha256", "profile_sha256", "native_model_sha256", "mujoco",
          "table_guard", "physics_contacts_enabled")


def read(path):
    return json.loads(path.read_text())


def digest(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def audit(partial):
    out = []
    progress = {}
    protocols = set()
    for robot, condition in itertools.product(ROBOTS, CONDITIONS):
        by_view = {view: {} for view in VIEWS}
        for view, (lo, hi) in itertools.product(VIEWS, SPANS):
            suffix = Path(robot) / condition / view / f"{lo:03}-{hi:03}"
            root = ROOT / "raw" / suffix
            receipt_path = root / "receipt.json"
            if not receipt_path.is_file():
                continue
            current = read(receipt_path)
            previous_path = OLD / suffix
            previous = read(previous_path / "receipt.json")
            if any(current[k] != previous[k] for k in COMMON):
                raise ValueError(f"Changed physics, scene, weight, or fixture at {root}")
            if current["execution"] != "native_ring_track_release" or not all(current["enables"].values()):
                raise ValueError(f"Unexpected execution version at {root}")
            protocols.add(json.dumps(current["component_sha256"], sort_keys=True))
            if ((current["view"], current["condition"], current["robot"], current["first"], current["stop"])
                    != (view, condition, robot, lo, hi)):
                raise ValueError(f"Wrong run receipt at {root}")
            if digest(root / "trials.json") != current["trials_sha256"]:
                raise ValueError(f"Changed trial file at {root}")
            data, before = (read(path / "trials.json") for path in (root, previous_path))
            if [d["trial"] for d in data] != list(range(lo, hi)):
                raise ValueError(f"Wrong trial order at {root}")
            if read(root / "resets.json") != read(previous_path / "resets.json"):
                raise ValueError(f"Different marker or fruit reset at {root}")
            for d, b in zip(data, before, strict=True):
                if d["initial_xy_m"] != b["initial_xy_m"] or d["settled_xyz_m"] != b["settled_xyz_m"]:
                    raise ValueError(f"Moved object reset at {root}")
                if d["observations"]:
                    start, old = (r["observations"][0]["identical_front_inputs"] for r in (d, b))
                    for key in ("raw_rgb_sha256", "policy_rgb_sha256", "masked_depth_sha256"):
                        if start[key] != old[key]:
                            raise ValueError(f"Different occlusion input in {root}/{d['trial']}")
                if view == "single" and any(
                    len(o["ring_detector"]) != 1 or 1 in o["source_ids"] or any(o["view_valid"][1])
                    for o in d["observations"]
                ):
                    raise ValueError(f"Side camera leak in {root}/{d['trial']}")
            for key in ("success", "lifted", "two_finger_contact", "gripper_table_contact"):
                if sum(d[key] for d in data) != current["counts"][key]:
                    raise ValueError(f"Receipt count mismatch at {root}")
            by_view[view].update({d["trial"]: d for d in data})
        if all(len(by_view[view]) == 100 for view in VIEWS):
            for view in VIEWS:
                rows = list(by_view[view].values())
                placements = [d["placement_controller"] for d in rows]
                approaches = [(d.get("adapter_attempt") or {}).get("robust_approach", {}) for d in rows]
                out.append(dict(robot=robot, condition=condition, view=view, trials=100,
                                success=sum(d["success"] for d in rows),
                                lifted=sum(d["lifted"] for d in rows),
                                ring_trials=sum(any(o["ring_valid"] for o in d["observations"]) for d in rows),
                                ring_initial=sum(bool(d["observations"] and d["observations"][0]["ring_valid"]) for d in rows),
                                placement_outcomes=Counter((p["attempt"] or {}).get("status", "not_triggered") for p in placements),
                                table_contacts=sum(d["gripper_table_contact"] for d in rows)))
        progress[f"{robot}/{condition}"] = {name: len(rows) for name, rows in by_view.items()}
    if len(protocols) > 1:
        raise ValueError("Mixed source snapshots")
    if not partial and len(out) != 32:
        raise ValueError(f"Need 32 complete paired cells, got {len(out)}")
    return {"complete": len(out)==32, "cells":out, "progress":progress, "components": [json.loads(p) for p in protocols]}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--partial", action="store_true")
    args = ap.parse_args()
    print(json.dumps(audit(args.partial), indent=2))


if __name__ == "__main__":
    main()
