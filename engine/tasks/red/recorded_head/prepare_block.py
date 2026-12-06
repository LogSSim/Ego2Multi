"""Adapt verified native HEAD arrays to the existing 1118 preprocessing entry point."""
import argparse
import json
from pathlib import Path
import sys

import cv2
import h5py
import numpy as np

from prepare import action_labels, running_hawor
from new_skill_1118_remote_runtime import sha, write
from scene_fit import reconstruct

HEAD_KEYS = ("head_left_rgb", "head_right_rgb", "head_depth_m")


def import_verified_head(raw, out, entry):
    source = raw / "episode.hdf5"
    transfer = raw / "head_verified.json"
    receipt = json.loads(transfer.read_text())
    if receipt["episode"] != raw.name or receipt["role"] != "head" or receipt["frames"] != entry["frames"]:
        raise ValueError(f"HEAD transfer verification differs from inventory: {raw.name}")
    if source.stat().st_size != entry["files"]["episode.hdf5"]["bytes"]:
        raise ValueError(f"Unexpected original HDF5 size: {source}")
    dest = out / "head_view" / raw.name
    dest.mkdir(parents=True, exist_ok=True)
    head_path = dest / "episode.hdf5"
    head_receipt = dest / "head_verified.json"
    if head_receipt.is_file():
        old = json.loads(head_receipt.read_text())
        if old["source_receipt_sha256"] != sha(transfer) or old["view_sha256"] != sha(head_path):
            raise ValueError(f"HEAD virtual dataset source changed: {raw.name}")
        return dest
    partial = head_path.with_suffix(".partial")
    with h5py.File(source, "r") as original, h5py.File(partial, "w") as subset:
        capture_meta = json.loads(original.attrs["metadata_json"])
        camera = capture_meta["cameras"]["head"]
        if camera != entry["metadata"]["cameras"]["head"]:
            raise ValueError(f"Capture metadata changed: {raw.name}")
        count = int(original.attrs["committed_frames"])
        if count != entry["frames"] or count != len(original["frames"]):
            raise ValueError(f"Capture count changed: {raw.name}")
        capture_meta["cameras"] = {"head": camera}
        capture_meta["settings"]["camera"] = "head"
        for key, value in original.attrs.items():
            subset.attrs[key] = value
        subset.attrs["metadata_json"] = json.dumps(capture_meta)
        original.copy("frames", subset)
        group = subset.create_group("data")
        for key in HEAD_KEYS:
            data = original["data/" + key]
            virtual = h5py.VirtualLayout(data.shape, data.dtype)
            virtual[:] = h5py.VirtualSource(str(source.resolve()), data.name, data.shape)
            group.create_virtual_dataset(key, virtual)
    partial.replace(head_path)
    with h5py.File(head_path, "r") as subset, h5py.File(source, "r") as original:
        for key in HEAD_KEYS:
            for index in (0, count//2, count-1):
                np.testing.assert_array_equal(subset["data/"+key][index].view("u1"),
                                              original["data/"+key][index].view("u1"))
    write(head_receipt, dict(status="verified", episode=raw.name, cameras=["head"], frames=count,
                            native_arrays_bitwise_equal=True, source_receipt_sha256=sha(transfer),
                            source_original_hdf5_sha256=receipt["hashes"]["episode.hdf5"],
                            view_sha256=sha(head_path)))
    return dest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("raw", "out", "inventory"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--episode", required=True)
    parser.add_argument("--geometry-only", action="store_true")
    args = parser.parse_args()
    cv2.setNumThreads(1)
    record = json.loads(args.inventory.read_text())["episodes"][args.episode]
    args.out.mkdir(parents=True, exist_ok=True)
    source = import_verified_head(args.raw/args.episode, args.out, record)
    geometry = args.out/"reset_geometry"/f"{args.episode}.json"
    if not geometry.is_file():
        with h5py.File(source/"episode.hdf5", "r") as file:
            rgbd = [file["data/"+field][[0, 2, 4, 6, 8, 10]] for field in HEAD_KEYS]
        scene = reconstruct(*rgbd, record["metadata"]["cameras"]["head"])
        scene["capture_head_transfer_sha256"] = sha(args.raw/args.episode/"head_verified.json")
        write(geometry, scene)
    if args.geometry_only:
        return
    action_labels(source.parent, args.out, args.episode, bootstrap=True)
    running_hawor(source.parent, args.out, args.episode)


if __name__ == "__main__":
    main()
