#!/usr/bin/env python3
"""Render original HumanEgo grippers as marker actions and head removal finish."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import time

from render_original_humanego_gripper import render_episode, write_json


def ready_paths(name: str, processing: Path, cleaned: Path):
    candidates = [processing / "episodes" / name]
    candidates.extend(sorted(processing.glob(f"shard_*/episodes/{name}")))
    existing = [path for path in candidates if path.is_dir()]
    if len(existing) > 1:
        raise ValueError(f"Episode appears in multiple processing roots: {name}")
    if not existing:
        return None
    episode = existing[0]
    clean = cleaned / name / "head"
    actions = episode / "baseline/actions_marker_raw.npz"
    geometry = episode / "geometry/geometry.npz"
    receipt = episode / "receipts/baseline.json"
    metadata = clean / "metadata.json"
    paths = [actions, geometry, receipt, metadata]
    if not all(path.is_file() for path in paths):
        return None
    if json.loads(receipt.read_text()).get("status") != "passed":
        return None
    if json.loads(metadata.read_text()).get("status") != "complete":
        return None
    return clean, actions, geometry


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inventory", type=Path, required=True)
    parser.add_argument("--processing", type=Path, required=True)
    parser.add_argument("--clean-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--watch", action="store_true")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    status_path = args.output / "batch_status.json"
    rows = json.loads(args.inventory.read_text())["episodes"]
    completed = {}
    while True:
        pending = []
        for row in rows:
            name = row["episode"]
            if name in completed:
                continue
            paths = ready_paths(name, args.processing, args.clean_root)
            if paths is None:
                pending.append(name)
                continue
            output = args.output / name / "head"
            write_json(status_path, dict(status="running", current=name, completed=completed,
                                         pending=pending, total=len(rows), pid=os.getpid()))
            try:
                report = render_episode(*paths, output, resume=True)
            except Exception as error:
                write_json(status_path, dict(status="failed", current=name, error=repr(error),
                                             completed=completed, pending=pending, total=len(rows), pid=os.getpid()))
                raise
            completed[name] = dict(frames=report["frames_processed"], rendered_frames=report["rendered_frames"],
                                    output=str(output), signature=report["signature"])
            print(json.dumps(dict(episode=name, status="complete", completed=len(completed), total=len(rows))), flush=True)
        finished = len(completed) == len(rows)
        write_json(status_path, dict(status="complete" if finished else "waiting_for_sources", completed=completed,
                                     pending=pending, total=len(rows), pid=os.getpid(),
                                     updated_utc=datetime.now(timezone.utc).isoformat()))
        if finished or not args.watch:
            return
        time.sleep(15)


if __name__ == "__main__":
    main()
