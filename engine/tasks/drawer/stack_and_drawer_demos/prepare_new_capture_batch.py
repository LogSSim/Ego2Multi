"""Register verified uploads and measure head-only Stack Blocks and Drawer captures."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import json
from pathlib import Path
import shutil

import h5py


def read(path):
    return json.loads(path.read_text())


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(path.suffix + ".partial")
    partial.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    partial.replace(path)


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def register(args):
    expected = read(args.inventory)[args.task]
    reference_inventory = read(args.previous / "transfer" / "inventory.json")["episodes"]
    serial = next(iter(reference_inventory.values()))["metadata"]["cameras"]["head"]["serial"]
    entries, receipts = {}, {}
    for row in expected:
        name = row["episode"]
        original = args.raw / name
        evidence = read(args.raw / "_transfer" / (name + ".json"))
        if (evidence["status"] != "verified" or evidence["episode"] != name
                or evidence["cameras"] != ["head"] or name in entries):
            raise ValueError(f"Unexpected upload receipt for {name}")
        files = {f["name"]: {"bytes": f["bytes"], "mtime_ns": int(f["mtime_ns"])} for f in row["files"]}
        achieved = {key: {n: value[n] for n in ("bytes", "mtime_ns")}
                    for key, value in evidence["files"].items()}
        if achieved != files or any((original / n).stat().st_size != f["bytes"] for n, f in files.items()):
            raise ValueError(f"Upload differs from the pinned inventory for {name}")
        with h5py.File(original / "episode.hdf5", "r") as capture:
            metadata = json.loads(capture.attrs["metadata_json"])
            frames = int(capture.attrs["committed_frames"])
            if frames != evidence["frames"] or frames != len(capture["frames"]):
                raise ValueError(f"Frame count differs for {name}")
            if metadata["cameras"]["head"]["serial"] != serial:
                raise ValueError(f"The HEAD serial changed since the hand-scale calibration for {name}")
        entries[name] = dict(episode=name, frames=frames, files=files, metadata=metadata)
        receipts[name] = evidence
        head = args.out / "head_input" / name
        head.mkdir(parents=True, exist_ok=True)
        preview = head / "episode.hdf5"
        source = original / preview.name
        if not preview.is_symlink():
            preview.symlink_to(source)
        if not preview.samefile(source):
            raise ValueError(f"Unexpected HEAD link for {name}")
        write(head / "head_verified.json", dict(episode=name, role="head", frames=frames,
              hashes={n: value["sha256"] for n, value in evidence["files"].items()}))
        write(args.out / "transfer" / (name + ".verified.json"), evidence)
    inventory = args.out / "transfer" / "inventory.json"
    write(inventory, dict(task=args.task, episodes=entries, head_serial=serial))
    gate = dict(status="verified", destination=str(args.raw), episode_count=len(entries),
                frames=sum(r["frames"] for r in entries.values()),
                original_bytes=sum(f["bytes"] for r in entries.values() for f in r["files"].values()),
                source_inventory_sha256=sha(inventory))
    if args.task == "drawer":
        write(args.out / "transfer" / "complete.json", dict(gate, episodes=receipts))
    else:
        write(args.out / "upload_verified.json", dict(gate, episodes=list(receipts.values())))
        for file in ("dimensions.json", "replay_profile.json"):
            shutil.copyfile(args.previous / file, args.out / file)
    write(args.out / "split.json", dict(train=list(entries), validation=[], test=[]))
    shutil.copyfile(args.previous / "hand_calibration.json", args.out / "hand_calibration.json")
    write(args.out / "hand_calibration_source.json", dict(source=str(args.previous / "hand_calibration.json"),
          sha256=sha(args.out / "hand_calibration.json"), camera="head", serial=serial))
    print(dict(task=args.task, verified=len(entries), total_frames=sum(r["frames"] for r in entries.values()),
               head_serial=serial), flush=True)


def measure_episode(job):
    import cv2

    args, name = job
    cv2.setNumThreads(1)
    if args.task == "drawer":
        from measure import ENDPOINT_SAMPLES, capture_endpoints, estimate

        row, _ = estimate(name, *capture_endpoints(args.raw / name), ENDPOINT_SAMPLES,
                          fixed_reference=read(args.reference))
        evidence = read(args.raw / "_transfer" / (name + ".json"))
        row["capture_original_sha256"] = evidence["files"]["episode.hdf5"]["sha256"]
        write(args.out / "measurements" / (name + ".json"), row)
        return dict(episode=name, visible=row["marker_valid_frames"], travel_m=row["recorded_travel_m"])

    import stack_geometry

    stack_geometry.ROLES = ("head",)
    entries = read(args.out / "transfer" / "inventory.json")["episodes"]
    folder = args.out / "reset_geometry"
    folder.mkdir(parents=True, exist_ok=True)
    row = stack_geometry.fit_episode(args.raw, args.out, name, entries[name])
    row["cameras"]["fix"] = read(args.reference)["cameras"]["fix"]
    row["fix_calibration_reference"] = str(args.reference)
    write(folder / (name + ".json"), row)
    return dict(episode=name, red=row["red"]["fit"]["parameters"][:2], green=row["green"]["fit"]["parameters"][:2])


def measure(args):
    names = [args.episode] if args.episode else list(read(args.out / "transfer" / "inventory.json")["episodes"])
    rows = {}
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(measure_episode, (args, name)): name for name in names}
        for future in as_completed(futures):
            name = futures[future]
            try:
                result = future.result()
            except (OSError, ValueError, RuntimeError) as error:
                result = dict(episode=name, error=str(error))
            rows[name] = result
            print(result, flush=True)
    errors = {name: row["error"] for name, row in rows.items() if "error" in row}
    write(args.out / "geometry_status.json", dict(results=rows, errors=errors, succeeded=len(rows) - len(errors)))
    return int(bool(errors) and args.task == "drawer")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("operation", choices=("register", "measure"))
    parser.add_argument("--task", required=True, choices=("stack_blocks", "drawer"))
    parser.add_argument("--raw", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--inventory", type=Path)
    parser.add_argument("--previous", type=Path)
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--episode")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if args.operation == "register":
        if args.inventory is None or args.previous is None:
            parser.error("register needs --inventory and --previous")
        return register(args)
    if args.reference is None:
        parser.error("measure needs --reference")
    return measure(args)


if __name__ == "__main__":
    raise SystemExit(main())
