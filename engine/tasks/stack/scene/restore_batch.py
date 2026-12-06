"""Restore both native camera packs and verify all original file hashes."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import fcntl
import json
from pathlib import Path
import time

from transport import digest, json_write, unpack


def path_version(path):
    if path.is_file():
        status = path.stat()
        return status.st_size, status.st_mtime_ns
    return None


def pack_version(pack, repair_folder):
    parts = [pack, pack.with_suffix(".json")]
    parts.extend(sorted(repair_folder.glob(pack.stem + ".*")))
    return tuple((path.name, path_version(path)) for path in parts)


def restore(data, out):
    transfer = out / "transfer"
    inventory = transfer / "inventory.json"
    description = json.loads(inventory.read_text())
    entries = description["episodes"]
    previous = None
    failures = {}
    pending = {}
    repairs = transfer / "repairs"
    started = time.monotonic()
    with ThreadPoolExecutor(max_workers=8) as workers:
        while True:
            for key, (future, version) in tuple(pending.items()):
                if not future.done():
                    continue
                del pending[key]
                try:
                    future.result()
                    failures.pop(key, None)
                except Exception as err:
                    failures[key] = (version, str(err))

            head = {
                ep for ep in entries
                if (out / "head_input" / ep / "head_verified.json").is_file()
            }
            full = {
                ep for ep in entries
                if (transfer / f"{ep}.verified.json").is_file()
            }
            for episode in entries:
                for role in ("head", "fix"):
                    if len(pending) >= 8 or episode in full:
                        break
                    if (episode in head) != (role == "fix"):
                        continue
                    key = (episode, role)
                    if key in pending:
                        continue
                    pack = transfer / f"{episode}.{role}.pack"
                    if not pack.is_file() or not pack.with_suffix(".json").is_file():
                        continue
                    version = pack_version(pack, repairs)
                    if key in failures and failures[key][0] == version:
                        continue
                    pending[key] = workers.submit(unpack, pack, description, data, out), version

            status = {
                "total": len(entries),
                "head_verified": len(head),
                "originals_verified": len(full),
                "unpacking": [list(key) for key in pending],
                "transfer_errors": {
                    ":".join(key): error for key, (_, error) in failures.items()
                    if key[0] not in full
                },
                "complete": len(full) == len(entries),
            }
            if status != previous:
                print(json.dumps(status, sort_keys=True), flush=True)
                previous = status.copy()
            status["updated_utc"] = datetime.now(timezone.utc).isoformat()
            json_write(out / "pipeline_status.json", status)
            if status["complete"]:
                verified = [json.loads((transfer / f"{ep}.verified.json").read_text()) for ep in entries]
                for record, (episode, entry) in zip(verified, entries.items()):
                    if record["episode"] != episode or record["frames"] != entry["frames"]:
                        raise ValueError(f"Incorrect original receipt for {episode}")
                    for filename, info in record["files"].items():
                        if info["bytes"] != entry["files"][filename]["bytes"]:
                            raise ValueError(f"Incorrect size in receipt for {episode}/{filename}")
                        if (data / episode / filename).stat().st_size != info["bytes"]:
                            raise ValueError(f"Incorrect size for {episode}/{filename}")
                json_write(out / "upload_verified.json", dict(
                    status="verified",
                    source=description["root"],
                    destination=str(data),
                    episode_count=len(verified),
                    frames=sum(row["frames"] for row in verified),
                    original_file_count=sum(len(row["files"]) for row in verified),
                    original_bytes=sum(f["bytes"] for row in verified for f in row["files"].values()),
                    source_inventory_sha256=digest(inventory),
                    episodes=verified,
                ))
                return
            if time.monotonic() - started > 43200:
                raise TimeoutError("Waiting for camera packs exceeded twelve hours")
            time.sleep(8)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    with (args.out / "restore.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        restore(args.data, args.out)


if __name__ == "__main__":
    main()
