#!/usr/bin/env python3
"""Validate one locally processed head episode before publishing its review."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import time


ROOT = Path(__file__).resolve().parents[1]
COMBINED = ROOT / "our_data/1110_lemon_combined"
LOCAL = COMBINED / "local_processing"
VIEWER = ROOT / "visualize/lemon_53_head/output"
BUILDER = ROOT / "visualize/lemon_53_head"


def read(path):
    return json.loads(path.read_text())


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")
    temporary.replace(path)


def digest(path):
    result = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 << 20), b""):
            result.update(chunk)
    return result.hexdigest()


def manifests():
    inventory = read(ROOT / "our_data/1110_lemon_processed/intake/inventory.json")
    rows = []
    for item in inventory["episodes"]:
        name = item["episode"]
        if Path(name).name != name or not name.startswith("episode_"):
            raise ValueError("Unsafe episode name")
        base = LOCAL / "processing/episodes" / name
        rows.append(dict(episode=name, source_batch="1110_lemon",
                         raw_episode=str(LOCAL / "raw_cache" / name),
                         geometry=str(base / "geometry/geometry.npz"),
                         trajectory=str(base / "baseline/trajectory.npz"),
                         raw_actions=str(base / "baseline/actions_marker_raw.npz"),
                         optimized_actions=str(base / "target_variants/early_reference/optimized/actions_marker_optimized.npz"),
                         fit=str(base / "hand/nn_v5/episodes" / name / "nn_v5_stereo_fit.npz"),
                         humanego_head=str(LOCAL / "original_humanego" / name / "head"),
                         gripper_head=str(LOCAL / "gripper" / name / "head")))
    manifest = LOCAL / "head_viewer_manifest.json"
    write(manifest, dict(title="1110 · Head 点云与 HumanEgo 夹爪", episodes=rows))
    index_path = LOCAL / "viewer_index.json"
    if not index_path.exists():
        write(index_path, dict(episodes=[dict(episode=row["episode"], status="pending") for row in rows], ready=0))
    return manifest, rows, index_path


def publish_index(index_path):
    expected = [item["episode"] for item in read(COMBINED / "viewer_index_1109.json")["episodes"]]
    expected += [item["episode"] for item in read(ROOT / "our_data/1110_lemon_processed/intake/inventory.json")["episodes"]]
    actual = [item["episode"] for item in read(COMBINED / "viewer_index_1109.json")["episodes"]]
    actual += [item["episode"] for item in read(index_path)["episodes"]]
    if len(expected) != 53 or len(set(expected)) != 53 or len(actual) != 53 or set(actual) != set(expected):
        raise ValueError("Combined index must contain exactly the 53 expected episodes")
    subprocess.run([sys.executable, str(BUILDER / "merge_indices.py"),
                    "--index", str(COMBINED / "viewer_index_1109.json"),
                    "--index", str(index_path), "--output", str(VIEWER)], check=True)
    merged = read(VIEWER / "index.json")
    complete = sum(row.get("status") == "complete" and bool(row.get("viewer")) for row in merged["episodes"])
    write(COMBINED / "viewer_sync_status.json", dict(status="complete" if complete == 53 else "running",
          total_episodes=53, complete=complete, pointcloud_ready=merged["ready"],
          processing_host="local", updated_unix_s=time.time()))


def publish(name, head_qa):
    import cv2

    manifest, rows, index_path = manifests()
    row = next(item for item in rows if item["episode"] == name)
    base = LOCAL / "processing/episodes" / name
    expected = read(ROOT / "our_data/1110_lemon_processed/intake/ready_manifest.json")["episodes"][name]
    for receipt in [base / "baseline/verification.json",
                    base / "target_variants/early_reference/optimized/verification.json", head_qa]:
        if read(receipt).get("status") != "passed":
            raise ValueError("Verification has not passed: " + str(receipt))
    for key in ("humanego_head", "gripper_head"):
        if read(Path(row[key]) / "metadata.json").get("status") != "complete":
            raise ValueError("Incomplete image products: " + key)
    audit = read(head_qa)
    clean = read(Path(row["humanego_head"]) / "metadata.json")
    identity = (audit.get("episode") == name
                and Path(audit["product"]).resolve() == Path(row["humanego_head"]).resolve()
                and audit.get("expected_frames") == expected["committed_frames"]
                and audit.get("exact_original_rgb_frames") == expected["committed_frames"]
                and audit.get("source_sha256") == expected["sha256"]
                and audit.get("product_signature") == clean.get("signature"))
    if not identity:
        raise ValueError("Head audit does not identify this exact episode, product and source")
    source_hash = digest(LOCAL / "raw_cache" / name / "episode.hdf5")
    if source_hash != expected["sha256"]:
        raise ValueError("Source changed after the independent head audit")
    stage = LOCAL / "head_viewer_staging"
    subprocess.run([sys.executable, str(BUILDER / "build.py"), "--manifest", str(manifest),
                    "--output", str(stage), "--episode", name, "--portable"], check=True)
    subprocess.run([sys.executable, str(BUILDER / "validate.py"), "--manifest", str(manifest),
                    "--output", str(stage), "--episode", name], check=True)
    source = stage / "episodes" / name
    validation = read(source / "validation.json")
    if validation.get("status") != "passed":
        raise ValueError("Head cloud validation failed")
    new_row = next(item for item in read(stage / "index.json")["episodes"] if item["episode"] == name)
    if new_row.get("status") != "complete":
        raise ValueError("Both action variants, hand removal and gripper must be complete")
    published = read(source / "episode.json")
    video_validation = {}
    for key in ("gripper_video", "comparison_video"):
        video = source / published[key]
        capture = cv2.VideoCapture(str(video))
        decoded, shapes = 0, set()
        try:
            if not capture.isOpened():
                raise ValueError("Gripper video cannot be opened: " + str(video))
            while True:
                success, frame = capture.read()
                if not success:
                    break
                decoded += 1
                shapes.add(tuple(frame.shape))
        finally:
            capture.release()
        if decoded != validation["frames"] or len(shapes) != 1:
            raise ValueError("Gripper video decode or frame count mismatch: " + str(video))
        video_validation[key] = dict(decoded_frames=decoded, shapes=sorted(shapes))
    write(source / "gripper_video_validation.json", dict(status="passed", videos=video_validation))
    checksums = {str(path.relative_to(source)): dict(bytes=path.stat().st_size, sha256=digest(path))
                 for path in sorted(source.rglob("*")) if path.is_file()}
    if any(path.is_symlink() for path in source.rglob("*")):
        raise ValueError("Portable head viewer contains a symbolic link")
    write(source / "checksums.json", dict(algorithm="sha256", files=checksums))
    destination = VIEWER / "episodes" / name
    if destination.exists():
        raise ValueError("Published episode already exists; preserve it and investigate before replacing")
    destination.parent.mkdir(parents=True, exist_ok=True)
    source.replace(destination)
    index = read(index_path)
    index["episodes"] = [new_row if item["episode"] == name else item for item in index["episodes"]]
    index["ready"] = sum(bool(item.get("viewer")) for item in index["episodes"])
    write(index_path, index)
    write(base / "review_publication.json", dict(status="passed", episode=name,
          source_hdf5_sha256=source_hash,
          head_qa=str(head_qa), head_qa_sha256=digest(head_qa),
          viewer=str(destination), validation=validation, checked_files=len(checksums)))
    publish_index(index_path)


def prune_cache(name):
    if Path(name).name != name or not name.startswith("episode_"):
        raise ValueError("Unsafe episode name")
    base = LOCAL / "processing/episodes" / name
    publication = read(base / "review_publication.json")
    expected = read(ROOT / "our_data/1110_lemon_processed/intake/ready_manifest.json")["episodes"][name]["sha256"]
    if (publication.get("status") != "passed" or publication.get("episode") != name
            or publication["source_hdf5_sha256"] != expected):
        raise ValueError("Complete verified publication is required before pruning temporary input copies")
    head_qa = Path(publication["head_qa"])
    if read(head_qa).get("status") != "passed" or digest(head_qa) != publication["head_qa_sha256"]:
        raise ValueError("Head image verification is required before pruning")
    viewer = Path(publication["viewer"])
    if viewer.resolve() != (VIEWER / "episodes" / name).resolve():
        raise ValueError("Published viewer does not belong to this episode")
    checksums = read(viewer / "checksums.json")["files"]
    for relative, expected_file in checksums.items():
        path = viewer / relative
        if path.stat().st_size != expected_file["bytes"] or digest(path) != expected_file["sha256"]:
            raise ValueError("Published viewer changed: " + str(path))
    candidates = [LOCAL / "raw_cache" / name,
                  base / "converted" / name / "frames",
                  base / "hand/grasp" / name / "frames"]
    removed = []
    for directory in candidates:
        if not directory.exists():
            continue
        if directory.is_symlink() or not directory.resolve().is_relative_to(LOCAL.resolve()):
            raise ValueError("Temporary cache path must remain inside this task")
        if any(path.is_symlink() for path in directory.rglob("*")):
            raise ValueError("Temporary cache unexpectedly contains symbolic links")
        size = sum(path.stat().st_size for path in directory.rglob("*") if path.is_file())
        removed.append(dict(path=str(directory), bytes=size))
    write(base / "cache_pruning_plan.json", dict(episode=name, directories=removed,
          source_sha256=expected, remote_original_unchanged=True))
    for item in removed:
        shutil.rmtree(item["path"])
    write(base / "cache_pruning.json", dict(status="complete", episode=name, removed=removed,
          source_sha256=expected, remote_original_unchanged=True,
          retained="Actions, fits, keypoints, geometry, metadata, source hashes, images, videos, point clouds and verification receipts"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episode")
    parser.add_argument("--head-qa", type=Path)
    parser.add_argument("--prune-cache", action="store_true")
    args = parser.parse_args()
    if args.prune_cache:
        if not args.episode:
            parser.error("--prune-cache requires --episode")
        prune_cache(args.episode)
    elif args.episode:
        if args.head_qa is None:
            parser.error("--episode requires --head-qa")
        publish(args.episode, args.head_qa)
    else:
        _, _, index_path = manifests()
        publish_index(index_path)


if __name__ == "__main__":
    main()
