#!/usr/bin/env python3
"""Run resumable, disjoint shards of the November 10 marker pipeline."""
from pathlib import Path
import argparse
import json
import os
import subprocess
import time


ROOT = Path(__file__).resolve().parents[1]
TASK = ROOT.parent
OUTPUT = ROOT / "our_data/1110_lemon_processed"


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    temporary.replace(path)


def inventories():
    source = json.loads((TASK / "intake/inventory.json").read_text())
    groups = [[] for _ in range(4)]
    totals = [0] * 4
    for episode in sorted(source["episodes"], key=lambda entry: -entry["committed_frames"]):
        shard = min(range(4), key=lambda index: totals[index])
        groups[shard].append(episode)
        totals[shard] += episode["committed_frames"]
    for shard, episodes in enumerate(groups):
        episodes.sort(key=lambda entry: entry["episode"])
        write_json(OUTPUT / "intake" / f"shard_{shard}.json",
                   dict(source, episodes=episodes, total_frames=totals[shard]))
    write_json(OUTPUT / "intake/shards.json", dict(frame_totals=totals, groups=groups))


def command(shard, stage):
    main = TASK / "runtime_main.sh"
    return [str(main), "-u", str(ROOT / "scripts/process_lemon_marker_batch.py"),
            "--inventory", str(OUTPUT / "intake" / f"shard_{shard}.json"),
            "--raw-root", str(Path(json.loads((TASK / "intake/inventory.json").read_text())["source_root"])),
            "--ready-manifest", str(TASK / "intake/ready_manifest.json"),
            "--output", str(OUTPUT / "processing" / f"shard_{shard}"),
            "--viewer-root", str(ROOT / "visualize/1110_fixed_reference" / f"shard_{shard}"),
            "--python", str(main), "--convert-python", str(main), "--wilor-python", str(main),
            "--sapiens-python", str(TASK / "runtime_sapiens.sh"),
            "--hand-calibration", str(OUTPUT / "calibration/hand_calibration.json"),
            "--postprocess-config", str(OUTPUT / "postprocess_config.json"),
            "--target-variant", "early_reference", "--marker-size-note",
            "Same 100 mm ID0/ID1 set and same left-hand operator as user-confirmed November 9 batch; head per-frame marker pose.",
            "--stage", stage, "--watch", "--strict-conversion"]


def run(shard, stage, gpu):
    log = TASK / "logs" / f"marker_shard_{shard}_{stage}.log"
    log.parent.mkdir(parents=True, exist_ok=True)
    environment = dict(os.environ, OMP_NUM_THREADS="4", OPENBLAS_NUM_THREADS="4",
                       PYTHONUNBUFFERED="1", CUDA_VISIBLE_DEVICES=str(gpu))
    arguments = command(shard, stage)
    write_json(OUTPUT / "launch" / f"shard_{shard}_{stage}.json", arguments)
    with log.open("a") as stream:
        result = subprocess.run(arguments, cwd=ROOT, env=environment,
                                stdout=stream, stderr=subprocess.STDOUT)
    return result.returncode


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepare", action="store_true")
    parser.add_argument("--gpu", type=int, choices=(0, 1))
    arguments = parser.parse_args()
    if arguments.prepare:
        inventories()
        processes = []
        for shard in range(4):
            arguments_list = [str(TASK / "runtime_main.sh"), str(Path(__file__)), "--prepare-shard", str(shard)]
            processes.append(subprocess.Popen(arguments_list, cwd=ROOT))
        codes = [process.wait() for process in processes]
        write_json(OUTPUT / "prepare_status.json", dict(returncodes=codes, completed=True))
        return int(any(codes))
    if arguments.gpu is None:
        parser.error("Use --prepare or --gpu")
    for shard in (arguments.gpu, arguments.gpu + 2):
        inventory = json.loads((OUTPUT / "intake" / f"shard_{shard}.json").read_text())["episodes"]
        receipts = [OUTPUT / "processing" / f"shard_{shard}" / "episodes" / episode["episode"]
                    / "receipts" / "geometry.json" for episode in inventory]
        while not all(path.is_file() and json.loads(path.read_text()).get("status") in ("passed", "failed")
                      for path in receipts):
            time.sleep(10)
        code = run(shard, "all", arguments.gpu)
        if code:
            return code
    return 0


if __name__ == "__main__":
    import sys
    if len(sys.argv) == 3 and sys.argv[1] == "--prepare-shard":
        raise SystemExit(run(int(sys.argv[2]), "prepare", 0))
    raise SystemExit(main())
