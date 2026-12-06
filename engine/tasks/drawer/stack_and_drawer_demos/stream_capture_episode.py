"""Stream one collector episode and publish it after checking the original bytes."""
import argparse
from contextlib import redirect_stdout
import hashlib
import io
import json
import os
from pathlib import Path
import re
import shutil
import stat
import sys
import tarfile
import tempfile


FILES = {"episode.hdf5", "head_left_rgb.mp4", "head_right_rgb.mp4"}
OPTIONAL = {"fix_left_rgb.mp4", "fix_right_rgb.mp4"}
RECEIPT = "_source_receipt.json"


class FileHash:
    def __init__(self, stream):
        self.stream = stream
        self.hash = hashlib.sha256()

    def read(self, size):
        data = self.stream.read(size)
        self.hash.update(data)
        return data


def expected_files(row):
    if re.fullmatch(r"episode_\d{8}_\d{6}_\d{6}_[a-f0-9]{6}", row["episode"]) is None:
        raise ValueError("Invalid episode name")
    files = {value["name"]: dict(value, mtime_ns=int(value["mtime_ns"])) for value in row["files"]}
    if set(files) not in (FILES, FILES | OPTIONAL):
        raise ValueError("The camera files in the inventory are incomplete")
    return files


def pack(directory, row):
    files = expected_files(row)
    receipt = dict(episode=row["episode"], files={})
    with tarfile.open(fileobj=sys.stdout.buffer, mode="w|", bufsize=1 << 20, copybufsize=1 << 20) as archive:
        for name, expected in files.items():
            with (directory / row["episode"] / name).open("rb") as stream:
                before = os.fstat(stream.fileno())
                if not stat.S_ISREG(before.st_mode) or (before.st_size, before.st_mtime_ns) != (
                        expected["bytes"], expected["mtime_ns"]):
                    raise ValueError(f"Source changed since inventory: {name}")
                info = tarfile.TarInfo(name)
                info.size = before.st_size
                info.mtime = int(before.st_mtime)
                reader = FileHash(stream)
                archive.addfile(info, reader)
                after = os.fstat(stream.fileno())
                if (after.st_size, after.st_mtime_ns) != (before.st_size, before.st_mtime_ns):
                    raise ValueError(f"Source changed while reading: {name}")
                receipt["files"][name] = dict(bytes=before.st_size, mtime_ns=before.st_mtime_ns,
                                              sha256=reader.hash.hexdigest())
        content = json.dumps(receipt).encode()
        info = tarfile.TarInfo(RECEIPT)
        info.size = len(content)
        archive.addfile(info, io.BytesIO(content))


def check_hdf5(path):
    import h5py

    with h5py.File(path, "r") as capture:
        frames = int(capture.attrs["committed_frames"])
        camera_meta = json.loads(capture.attrs["metadata_json"])["cameras"]
        heads = tuple(capture[f"data/head_{key}"] for key in ("left_rgb", "right_rgb", "depth_m"))
        if frames <= 0 or "head" not in camera_meta or any(len(field) < frames for field in heads):
            raise ValueError("Incomplete head stereo RGB-D capture")
        for field in heads:
            field[0]
            field[frames - 1]
        return frames, sorted(camera_meta), sorted(capture["data"])


def pack_stereo(directory, row):
    import h5py
    from transport import copy_source

    files = expected_files(row)
    source = directory / row["episode"]
    with h5py.File(source / "episode.hdf5") as capture:
        cameras = json.loads(capture.attrs["metadata_json"])["cameras"]
        if set(cameras) != {"head"} or set(files) != FILES:
            raise ValueError("This packet format expects a head-only capture")
        frames = int(capture.attrs["committed_frames"])
    with tempfile.TemporaryDirectory(prefix="humanego-capture-") as scratch:
        scratch = Path(scratch)
        with redirect_stdout(sys.stderr):
            packed = copy_source(source, dict(files=files, frames=frames), scratch, "head")
        with (scratch / (packed["episode"] + ".head.pack")).open("rb") as stream:
            shutil.copyfileobj(stream, sys.stdout.buffer, length=1 << 20)


def skip_from_receipt(root, row, files):
    destination = root / row["episode"]
    receipt = root / "_transfer" / (row["episode"] + ".json")
    if not destination.is_dir() or not receipt.is_file():
        return False
    evidence = json.loads(receipt.read_text())
    return all((destination / name).is_file()
               and (destination / name).stat().st_size == item["bytes"]
               and evidence["files"][name]["mtime_ns"] == item["mtime_ns"]
               for name, item in files.items())


def publish(root, row, temporary, hashes):
    files = expected_files(row)
    frames, cameras, keys = check_hdf5(temporary / "episode.hdf5")
    target = root / row["episode"]
    if target.exists():
        if skip_from_receipt(root, row, files):
            return
        raise FileExistsError(f"Refusing to replace an existing unverified {target}")
    temporary.rename(target)
    evidence = dict(episode=row["episode"], files=hashes, frames=frames, cameras=cameras,
                    hdf5_datasets=keys, status="verified")
    receipt = root / "_transfer" / (row["episode"] + ".json")
    partial = receipt.with_suffix(".partial")
    partial.write_text(json.dumps(evidence, indent=2) + "\n")
    partial.replace(receipt)
    print(row["episode"], frames, ",".join(cameras), flush=True)


def receive(root, row):
    files = expected_files(row)
    receipts = root / "_transfer"
    staging = root / ".incoming"
    receipts.mkdir(parents=True, exist_ok=True)
    staging.mkdir(exist_ok=True)
    source_receipt = None
    hashes = {}
    with tempfile.TemporaryDirectory(prefix=row["episode"] + ".", dir=staging) as temporary:
        temporary = Path(temporary)
        with tarfile.open(fileobj=sys.stdin.buffer, mode="r|gz", bufsize=1 << 20) as archive:
            for member in archive:
                if not member.isfile():
                    raise ValueError(f"Unexpected archive type for {member.name}")
                with archive.extractfile(member) as stream:
                    if member.name == RECEIPT:
                        if source_receipt is not None or member.size > 16384:
                            raise ValueError("Invalid source receipt")
                        source_receipt = json.load(stream)
                    else:
                        if member.name not in files or member.name in hashes:
                            raise ValueError(f"Unexpected archive member {member.name}")
                        expected = files[member.name]
                        if member.size != expected["bytes"]:
                            raise ValueError(f"Source inventory size drift for {member.name}")
                        path = temporary / member.name
                        reader = FileHash(stream)
                        with path.open("xb") as output:
                            shutil.copyfileobj(reader, output, length=1 << 20)
                        if path.stat().st_size != member.size:
                            raise ValueError(f"Incomplete write: {member.name}")
                        os.utime(path, ns=(expected["mtime_ns"], expected["mtime_ns"]))
                        hashes[member.name] = dict(bytes=member.size, mtime_ns=expected["mtime_ns"],
                                                   sha256=reader.hash.hexdigest())
        if set(hashes) != set(files) or source_receipt != dict(episode=row["episode"], files=hashes):
            raise ValueError(f"Source SHA-256 verification failed for {row['episode']}")
        publish(root, row, temporary, hashes)


def receive_stereo(root, row):
    from transport import MAGIC, digest, unpack, validate_originals

    files = expected_files(row)
    episode = row["episode"]
    staging = root / ".incoming"
    staging.mkdir(parents=True, exist_ok=True)
    (root / "_transfer").mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=episode + ".", dir=staging) as scratch:
        scratch = Path(scratch)
        packed = scratch / (episode + ".head.pack")
        with packed.open("xb") as stream:
            shutil.copyfileobj(sys.stdin.buffer, stream, length=1 << 20)
        with packed.open("rb") as stream:
            if stream.read(len(MAGIC)) != MAGIC:
                raise ValueError(f"Missing stereo packet header for {episode}")
            header = json.loads(stream.readline(16384))
        if (header["episode"], header["role"], header["files"]) != (episode, "head", files):
            raise ValueError(f"Source inventory mismatch for {episode}")
        packed.with_suffix(".json").write_text(json.dumps(dict(episode=episode, role="head",
                                                               bytes=packed.stat().st_size,
                                                               sha256=digest(packed))))
        entry = dict(files=files, frames=header["frames"])
        unpack(packed, {"episodes": {episode: entry}}, scratch / "data", scratch / "out")
        restored = scratch / "data" / ".incoming" / episode
        validate_originals(restored, header, entry, None)
        for name, item in files.items():
            os.utime(restored / name, ns=(item["mtime_ns"], item["mtime_ns"]))
        publish(root, row, restored, {name: dict(item, sha256=header["hashes"][name])
                                     for name, item in files.items()})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("operation", choices=("pack", "receive", "pack-stereo", "receive-stereo", "verified"))
    parser.add_argument("directory", type=Path)
    parser.add_argument("inventory", type=json.loads)
    args = parser.parse_args()
    if args.operation == "pack":
        pack(args.directory, args.inventory)
    elif args.operation == "receive":
        receive(args.directory, args.inventory)
    elif args.operation == "pack-stereo":
        pack_stereo(args.directory, args.inventory)
    elif args.operation == "receive-stereo":
        receive_stereo(args.directory, args.inventory)
    elif not skip_from_receipt(args.directory, args.inventory, expected_files(args.inventory)):
        raise SystemExit(3)


if __name__ == "__main__":
    main()
