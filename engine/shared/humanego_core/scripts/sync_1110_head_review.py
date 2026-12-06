#!/usr/bin/env python3
"""Receive verified portable head viewers and merge both capture dates."""
from pathlib import Path
import argparse
import hashlib
import json
import subprocess
import sys
import time


ROOT = Path(__file__).resolve().parents[1]
LOCAL = ROOT / "our_data/1110_lemon_combined"
VIEWER = ROOT / "visualize/lemon_53_head/output"
HOST = "operator@example.invalid"
REMOTE = "/home/operator/Ego/Process_Ego/1110_lemon"
SSH = ["ssh", "-S", "/tmp/humanego1110-control.sock", "-o", "BatchMode=yes",
       "-o", "ConnectTimeout=12", "-o", "ServerAliveInterval=15", "-o", "ServerAliveCountMax=2"]


def write_json(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")
    temporary.replace(path)


def receive_index():
    result = subprocess.run(SSH + [HOST, "cat " + REMOTE + "/head_viewer/index.json"],
                            capture_output=True, text=True, timeout=60, check=True)
    data = json.loads(result.stdout)
    for row in data["episodes"]:
        name = row["episode"]
        if not name.startswith("episode_") or not all(character.isalnum() or character == "_" for character in name):
            raise ValueError("Unsafe episode name")
    write_json(LOCAL / "viewer_index_1110_remote.json", data)
    return data


def synchronize():
    data = receive_index()
    command = ["rsync", "-ar", "--partial", "--timeout=120", "-e", " ".join(SSH)]
    shard_result = subprocess.run(SSH + [HOST, "cat " + REMOTE + "/repo/our_data/1110_lemon_processed/intake/shards.json"],
                                  capture_output=True, text=True, timeout=60, check=True)
    shard_data = json.loads(shard_result.stdout)
    owners = {episode["episode"]: shard for shard, group in enumerate(shard_data["groups"]) for episode in group}
    write_json(LOCAL / "remote_shards.json", shard_data)
    state_path = LOCAL / "received_1110_episodes.json"
    state = json.loads(state_path.read_text()) if state_path.is_file() else {}
    ready = [row for row in data["episodes"] if row.get("viewer")]
    for row in ready:
        name = row["episode"]
        identity = hashlib.sha256(json.dumps(row, sort_keys=True).encode()).hexdigest()
        if state.get(name) == identity:
            continue
        destination = VIEWER / "episodes" / name
        destination.mkdir(parents=True, exist_ok=True)
        subprocess.run(command + [HOST + ":" + REMOTE + "/head_viewer/episodes/" + name + "/",
                                  str(destination) + "/"], check=True)
        remote_episode = REMOTE + "/repo/our_data/1110_lemon_processed/processing/shard_" + str(owners[name]) + "/episodes/" + name
        results = LOCAL / "new_results" / name
        for relative in ("baseline", "geometry", "target_variants/early_reference", "hand/nn_v5/episodes/" + name):
            local_path = results / relative
            local_path.mkdir(parents=True, exist_ok=True)
            subprocess.run(command + [HOST + ":" + remote_episode + "/" + relative + "/", str(local_path) + "/"], check=True)
        state[name] = identity
        write_json(state_path, state)
    subprocess.run([sys.executable, str(ROOT / "visualize/lemon_53_head/merge_indices.py"),
                    "--index", str(LOCAL / "viewer_index_1109.json"),
                    "--index", str(LOCAL / "viewer_index_1110_remote.json"),
                    "--output", str(VIEWER)], check=True)
    merged = json.loads((VIEWER / "index.json").read_text())
    completed = sum(row.get("status") == "complete" and bool(row.get("viewer")) for row in merged["episodes"])
    write_json(LOCAL / "viewer_sync_status.json", dict(status="complete" if completed == 53 else "running",
               total_episodes=53, complete=completed, pointcloud_ready=merged["ready"], updated_unix_s=time.time()))
    return completed == 53


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--watch", action="store_true")
    arguments = parser.parse_args()
    LOCAL.mkdir(parents=True, exist_ok=True)
    while True:
        try:
            if synchronize() or not arguments.watch:
                return 0
        except (OSError, subprocess.SubprocessError, ValueError) as error:
            write_json(LOCAL / "viewer_sync_status.json", dict(status="retry", error=str(error), updated_unix_s=time.time()))
            print(str(error), flush=True)
            if not arguments.watch:
                return 1
        time.sleep(30)


if __name__ == "__main__":
    raise SystemExit(main())
