"""Lossless per-camera transport for the original, unfiltered RGB-D HDF5 captures."""
from concurrent.futures import ThreadPoolExecutor
import argparse
import ctypes
import hashlib
import json
import os
from pathlib import Path
import subprocess

import numpy as np

MAGIC = b"HUMANEGO-HDF5-1\n"
HDF5 = "episode.hdf5"
FRAME_BATCH = 16


def digest(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def json_write(path, value):
    partial = path.with_suffix(path.suffix + ".partial")
    partial.write_text(json.dumps(value, indent=2) + "\n")
    partial.replace(path)


def metadata(stream, value):
    stream.write(json.dumps(value, separators=(",", ":")).encode() + b"\n")


def encode_rgb(raw, shape):
    _, height, width, planes = shape
    assert planes == 3
    return subprocess.run(
        ["ffmpeg", "-v", "error", "-nostdin", "-f", "rawvideo", "-pixel_format", "rgb24",
         "-video_size", f"{width}x{height}", "-framerate", "15", "-i", "pipe:0",
         "-threads", "2", "-c:v", "ffv1", "-level", "3", "-f", "matroska", "pipe:1"],
        input=raw, stdout=subprocess.PIPE, check=True,
    ).stdout


def encode_depth(raw, shape):
    view = np.frombuffer(raw, dtype="<u4").reshape(shape)
    difference = view.copy()
    difference[..., 1:] ^= view[..., :-1]
    planes = difference.view("u1").reshape(*shape, 4).transpose(3, 0, 1, 2)
    return subprocess.run(
        ["zstd", "-q", "-7", "--long=26", "-c"], input=planes.tobytes(),
        stdout=subprocess.PIPE, check=True,
    ).stdout


def emit(stream, path, regions, raw, codec="raw", shape=None):
    if len(raw) != sum(count for _, count in regions):
        raise ValueError((path, regions, len(raw)))
    if codec == "ffv1":
        packed = encode_rgb(raw, shape)
    elif codec == "depth_xor":
        packed = encode_depth(raw, shape)
    else:
        packed = raw
    metadata(stream, dict(path=path, regions=regions, codec=codec, shape=shape,
                          size=len(packed), sha256=hashlib.sha256(raw).hexdigest()))
    stream.write(packed)


def copy_source(ep, row, folder, role):
    import h5py

    for filename, info in row["files"].items():
        source = ep / filename
        stat = source.stat()
        if source.is_symlink() or stat.st_size != info["bytes"] or stat.st_mtime_ns != info["mtime_ns"]:
            raise ValueError(f"Source changed since the inventory: {source}")
    stage = folder / f"{ep.name}.{role}.pack"
    receipt = stage.with_suffix(".json")
    if stage.is_file() and receipt.is_file():
        old = json.loads(receipt.read_text())
        if old["bytes"] == stage.stat().st_size and old["sha256"] == digest(stage):
            return old
    temporary = stage.with_suffix(".partial")
    with h5py.File(ep / HDF5, "r") as h5, (ep / HDF5).open("rb") as source, temporary.open("wb") as out:
        out.write(MAGIC)
        hashes = {name: digest(ep / name) for name in row["files"]} if role == "head" else {}
        metadata(out, dict(episode=ep.name, role=role, frames=row["frames"], files=row["files"], hashes=hashes))
        regions = {}
        for key, ds in h5["data"].items():
            if ds.compression is not None or ds.chunks != (1, *ds.shape[1:]):
                raise ValueError(f"Unsupported HDF5 chunk layout: {key}")
            expected_size = int(np.prod(ds.shape[1:])) * ds.dtype.itemsize
            data = [ds.id.get_chunk_info_by_coord((frame,) + (0,) * (ds.ndim - 1)) for frame in range(len(ds))]
            if any(x.size != expected_size or x.filter_mask != 0 for x in data):
                raise ValueError(f"Unsupported HDF5 filter layout: {key}")
            regions[key] = [(int(x.byte_offset), int(x.size)) for x in data]

        def read_positions(spans):
            return b"".join(os.pread(source.fileno(), size, at) for at, size in spans)

        if role == "head":
            gaps, pos = [], 0
            for at, length in sorted(span for spans in regions.values() for span in spans):
                if at < pos:
                    raise ValueError("Overlapping HDF5 chunks")
                if at > pos:
                    gaps.append((pos, at - pos))
                pos = at + length
            if pos < row["files"][HDF5]["bytes"]:
                gaps.append((pos, row["files"][HDF5]["bytes"] - pos))
            emit(out, HDF5, gaps, read_positions(gaps))
            for filename, entry in row["files"].items():
                if filename != HDF5:
                    emit(out, filename, [(0, entry["bytes"])], (ep / filename).read_bytes())
        for key, positions in regions.items():
            if not key.startswith(role + "_"):
                continue
            ds = h5["data"][key]
            for first in range(0, len(positions), FRAME_BATCH):
                spans = positions[first:first + FRAME_BATCH]
                codec = "ffv1" if ds.dtype == np.uint8 else "depth_xor"
                emit(out, HDF5, spans, read_positions(spans), codec=codec, shape=(len(spans), *ds.shape[1:]))
        metadata(out, dict(done=True))
    for filename, info in row["files"].items():
        if (ep / filename).stat().st_mtime_ns != info["mtime_ns"]:
            raise ValueError(f"Source changed during encoding: {ep / filename}")
    value = dict(episode=ep.name, role=role, bytes=temporary.stat().st_size, sha256=digest(temporary))
    temporary.replace(stage)
    json_write(receipt, value)
    print(json.dumps(value), flush=True)
    return value


def zstd_decode(encoded, count):
    lib = ctypes.CDLL("libzstd.so.1")
    lib.ZSTD_decompress.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p, ctypes.c_size_t]
    lib.ZSTD_decompress.restype = ctypes.c_size_t
    lib.ZSTD_getErrorName.argtypes = [ctypes.c_size_t]
    lib.ZSTD_getErrorName.restype = ctypes.c_char_p
    value = np.empty(count, dtype=np.uint8)
    written = lib.ZSTD_decompress(value.ctypes.data, count, encoded, len(encoded))
    if written != count:
        detail = lib.ZSTD_getErrorName(written).decode()
        raise ValueError(f"Zstd decode failed: {detail}, expected {count} bytes")
    return value


def decode(codec, encoded, shape):
    if codec == "raw":
        return encoded
    if codec == "ffv1":
        return subprocess.run(
            ["ffmpeg", "-v", "error", "-nostdin", "-threads", "1", "-i", "pipe:0",
             "-threads", "1", "-f", "rawvideo", "-pix_fmt", "rgb24", "-vsync", "0", "pipe:1"],
            input=encoded, stdout=subprocess.PIPE, check=True,
        ).stdout
    if codec != "depth_xor":
        raise ValueError(f"Unexpected codec {codec}")
    count = 4 * int(np.prod(shape))
    planes = zstd_decode(encoded, count).reshape((4, *shape))
    swapped = np.ascontiguousarray(planes.transpose(1, 2, 3, 0)).view("<u4")[..., 0]
    return np.bitwise_xor.accumulate(swapped, axis=-1).tobytes()


def unpack(pack, inventory, data, out):
    from contextlib import ExitStack

    pack_receipt = json.loads(pack.with_suffix(".json").read_text())
    if pack.stat().st_size != pack_receipt["bytes"] or digest(pack) != pack_receipt["sha256"]:
        raise ValueError(f"Transfer hash mismatch: {pack}")
    with pack.open("rb") as wire, ExitStack() as files:
        if wire.read(len(MAGIC)) != MAGIC:
            raise ValueError(f"Missing format marker: {pack}")
        info = json.loads(wire.readline())
        ep, role = info["episode"], info["role"]
        if ep != pack_receipt["episode"] or role != pack_receipt["role"] or role not in ("head", "fix"):
            raise ValueError(f"Pack identity mismatch: {pack}")
        entry = inventory["episodes"][ep]
        if info["files"] != entry["files"] or info["frames"] != entry["frames"]:
            raise ValueError(f"Pack differs from source inventory: {pack}")
        dest = data / ep
        partial = data / ".incoming" / ep
        view = out / "head_input" / ep
        head_receipt = view / "head_verified.json"
        full_receipt = out / "transfer" / f"{ep}.verified.json"
        if role == "head" and head_receipt.is_file():
            return
        if role == "fix":
            prior = json.loads(head_receipt.read_text())
            if full_receipt.is_file():
                return
            if dest.exists():
                validate_originals(dest, prior, entry, full_receipt)
                return
        partial.mkdir(parents=True, exist_ok=True)
        handles = {}
        packet = -1
        while True:
            packet += 1
            record = json.loads(wire.readline())
            if record.get("done"):
                if wire.read(1):
                    raise ValueError(f"Unexpected data at end of {pack}")
                break
            name = record["path"]
            if name not in entry["files"] or (role == "fix" and name != HDF5):
                raise ValueError(f"Unexpected packed file {name}")
            size = entry["files"][name]["bytes"]
            if name not in handles:
                path = partial / name
                mode = "r+b" if path.exists() else "x+b"
                fd = files.enter_context(path.open(mode, buffering=0))
                fd.truncate(size)
                handles[name] = fd
            encoded = wire.read(record["size"])
            if len(encoded) != record["size"]:
                raise ValueError("Truncated compressed packet")
            patch = out/"transfer"/"repairs"/f"{ep}.{role}.{packet:04d}.raw.zst"
            try:
                hash_expected = record["sha256"]
                if patch.is_file():
                    raw = zstd_decode(patch.read_bytes(), sum(n for _,n in record["regions"])).tobytes()
                    correction = patch.with_suffix(".json")
                    if correction.is_file():
                        provenance = json.loads(correction.read_text())
                        authoritative = info["hashes"] if role=="head" else prior["hashes"]
                        if (provenance["original_file_sha256"] != authoritative[name]
                                or provenance["pack_sha256"] != pack_receipt.get("source_initial_pack_sha256", pack_receipt["sha256"])
                                or provenance["original_span_sha256"] != record["sha256"]):
                            raise ValueError("Replacement disagrees with pinned original SHA-256")
                        hash_expected = provenance["raw_sha256"]
                else:
                    raw = decode(record["codec"], encoded, record["shape"])
                if hashlib.sha256(raw).hexdigest() != hash_expected:
                    raise ValueError("Decoded packet SHA-256 differs from source")
            except (ValueError, subprocess.SubprocessError) as error:
                raise ValueError(f"{ep}.{role} packet {packet:04d}: {error}") from error
            pos = 0
            for at, length in record["regions"]:
                if at < 0 or length < 0 or at + length > size:
                    raise ValueError(f"Write outside original HDF5: {ep}/{name}")
                handle = handles[name]
                handle.seek(at)
                if handle.write(memoryview(raw)[pos:pos + length]) != length:
                    raise OSError(f"Short write: {ep}/{name}")
                pos += length
            if pos != len(raw):
                raise ValueError(f"Inconsistent source span lengths: {ep}/{name}")
        for handle in handles.values():
            os.fsync(handle.fileno())
    if role == "head":
        for name in entry["files"]:
            if name != HDF5 and digest(partial / name) != info["hashes"][name]:
                raise ValueError(f"Original preview hash mismatch: {ep}/{name}")
        view.mkdir(parents=True, exist_ok=True)
        for name in entry["files"]:
            destination = view / name
            if not destination.exists():
                os.link(partial / name, destination)
            elif not os.path.samefile(partial / name, destination):
                raise ValueError(f"Unexpected replay input: {destination}")
        json_write(head_receipt, dict(episode=ep, frames=entry["frames"], role="head",
                                      codec="FFV1 RGB and reversible XOR depth; exact packet SHA-256",
                                      hashes=info["hashes"], pack_sha256=pack_receipt["sha256"]))
    else:
        validate_originals(partial, prior, entry, None)
        partial.rename(dest)
        validate_originals(dest, prior, entry, full_receipt, rehash=False)
    print(f"{ep} {role} verified", flush=True)


def validate_originals(folder, info, entry, receipt, rehash=True):
    hashes = info["hashes"]
    for name, value in entry["files"].items():
        path = folder / name
        if path.stat().st_size != value["bytes"] or (rehash and digest(path) != hashes[name]):
            raise ValueError(f"Original file hash mismatch: {path}")
    if receipt is not None:
        json_write(receipt, dict(episode=folder.name, files={key: dict(**value, sha256=hashes[key])
                                                           for key, value in entry["files"].items()},
                                 frames=entry["frames"]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="operation", required=True)
    sender = sub.add_parser("pack")
    for flag in ("source", "out", "inventory"):
        sender.add_argument("--" + flag, type=Path, required=True)
    sender.add_argument("--role", choices=("head", "fix"), required=True)
    sender.add_argument("--jobs", type=int, default=3)
    receiver = sub.add_parser("unpack")
    for flag in ("pack", "inventory", "data", "out"):
        receiver.add_argument("--" + flag, type=Path, required=True)
    args = parser.parse_args()
    inventory = json.loads(args.inventory.read_text())
    if args.operation == "unpack":
        unpack(args.pack, inventory, args.data, args.out)
        return
    with ThreadPoolExecutor(max_workers=args.jobs) as executor:
        jobs = [executor.submit(copy_source, args.source / ep, row, args.out, args.role)
                for ep, row in inventory["episodes"].items()]
        for job in jobs:
            job.result()


if __name__ == "__main__":
    main()
