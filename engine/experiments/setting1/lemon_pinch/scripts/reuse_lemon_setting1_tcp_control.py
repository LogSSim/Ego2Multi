"""Stage completed, matching previous TCP trials and record their archived provenance."""
import json
from pathlib import Path
import sys

import eval_lemon_transfer_h20 as paired


def main():
    prior, manifest, run = (Path(p).resolve(strict=True) for p in sys.argv[1:])
    benchmark, placement_hash, scene_hash = paired.benchmark_inputs()
    checkpoint = prior / "marker/policy.pt"
    expected = {
        "controller": "guard-off", "method": "ours", "condition": "fixed",
        "checkpoint_sha256": paired.sha256(checkpoint), "manifest_sha256": paired.sha256(manifest),
        "placements_sha256": placement_hash, "scene_sha256": scene_hash, "physics_contacts_enabled": True,
    }
    new_root = run / "eval_fixed/tcp-direct/guard-off"
    old_root = prior / "eval_smoothed/smoothed/guard-off"
    missing = []
    reused = 0
    for robot in paired.ROBOTS:
        # The fixed-cell reset files live with the paired benchmark data.
        reset = Path("/opt/ego2multi/workspace/data/humanego/paired_settings_20261202/lemon/frozen_resets") / f"{robot}.json"
        for first in range(0, 100, 25):
            stop = first + 25
            shard = f"{first:03}-{stop:03}"
            src = old_root / robot / "ours/fixed" / shard
            stamp = src / "receipt.json"
            if not stamp.is_file():
                missing.append([robot, first, stop])
                continue
            receipt = paired.read_json(stamp)
            check = dict(expected, model="smoothed", robot=robot, first=first, stop=stop,
                         initial_configuration_sha256=paired.sha256(reset))
            if any(receipt[key] != value for key, value in check.items()):
                raise ValueError(f"Original TCP archive metadata does not match {stamp}")
            if receipt["trials_sha256"] != paired.sha256(src / "trials.json"):
                raise ValueError(f"Original TCP archive trials fail hash verification {stamp}")
            trials = paired.read_json(src / "trials.json")
            if ([r["trial"] for r in trials] != list(range(first, stop))
                    or [r["initial_xy_m"] for r in trials] != benchmark["positions_m"][first:stop]
                    or any(sum(bool(row[key]) for row in trials) != receipt["counts"][key] for key in paired.METRICS)
                    or len(list(src.glob("trace_*.npz"))) != 25):
                raise ValueError(f"Original TCP archive content differs from the bank {src}")
            dest = new_root / robot / "ours/fixed" / shard
            if dest.exists():
                raise FileExistsError(f"Candidate destination exists {dest}")
            dest.parent.mkdir(parents=True, exist_ok=True)
            temporary = dest.with_name("." + dest.name + ".reuse")
            temporary.mkdir()
            for file in src.iterdir():
                if file.is_file() and (file.suffix in (".json", ".npz")) and file.name != "receipt.json":
                    (temporary / file.name).symlink_to(file)
            receipt.update(model="tcp-direct", representation="tcp", execution="direct",
                           archived_receipt=str(stamp), archived_receipt_sha256=paired.sha256(stamp))
            paired.write_json(temporary / "receipt.json", receipt)
            temporary.rename(dest)
            reused += 1
    paired.write_json(run / "tcp_baseline_reuse.json", {"reused_shards": reused, "missing": missing})
    print(json.dumps({"reused_shards": reused, "missing": missing}))


if __name__ == "__main__":
    main()
