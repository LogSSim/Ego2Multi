#!/usr/bin/env python3
"""Independently audit completed original HumanEgo outputs without model inference."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import time
import traceback

for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[variable] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import cv2
import h5py
import numpy as np

cv2.setNumThreads(1)
REFERENCE_1109 = {
    "dinosam_config_sha256": "258719e148141d213b76da127a1367d5f22ab7fe92b023ed55847b0062e07aca",
    "lama_config_sha256": "75f6fa6941628c0d71cc4958cd90d0b43b647c6b4e103280025d0f61e22fabd0",
    "dinosam_source_sha256": "3f8193b7d215c51fffbea5e99f04bd66d31c3eba9355b5dfd5789ad59fd8ff14",
    "lama_source_sha256": "6b4ab7df327bdf4f07e9bc65d77b254b52ba703c844b78cb0a836c0c4da0a4b7",
}
IMPLEMENTATION_FILES = {
    "dinosam_config_sha256": "cfg/preprocess/base/DINOSAM.yaml",
    "lama_config_sha256": "cfg/preprocess/base/Lama.yaml",
    "dinosam_source_sha256": "preprocess/DINOSAM.py",
    "lama_source_sha256": "preprocess/Lama.py",
}
IMAGE_NAMES = ("rgb_original.png", "rgb_WoArm.png", "mask_arm.png", "mask_arm_dilated.png", "comparison.png")


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def read_json(path):
    return json.loads(path.read_text())


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    temporary.replace(path)


def digest(path):
    result = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            result.update(block)
    return result.hexdigest()


def add_issue(receipt, kind, frame=None, detail=None):
    entry = {"kind": kind}
    if frame is not None:
        entry["frame"] = frame
    if detail is not None:
        entry["detail"] = detail
    receipt["issues"].append(entry)


def verify_source_identity(receipt, metadata, source_hash, count):
    preprocessing = metadata["preprocessing"]
    recorded_hash = preprocessing.get("source_identity_sha256")
    if recorded_hash == source_hash:
        receipt["source_identity"] = {"type": "raw_hdf5", "verified": True}
        return
    converted = Path(preprocessing.get("source", ""))
    report_path = converted / "conversion_report.json"
    if not report_path.is_file():
        add_issue(receipt, "metadata_source_hash_mismatch")
        return
    conversion = read_json(report_path)
    checks = {
        "conversion_report_sha256": digest(report_path) == recorded_hash,
        "source_sha256": conversion.get("source_sha256") == source_hash,
        "status_passed": conversion.get("status") == "passed",
        "source_unchanged": conversion.get("source_unchanged") is True,
        "frame_count": conversion.get("frames") == count,
        "all_frames_bitwise_equal": conversion.get("all_frames_bitwise_equal") is True,
        "output_metadata_sha256": digest(converted / "metadata.json") == conversion.get("output_metadata_sha256"),
        "output_records_sha256": digest(converted / "frames.jsonl") == conversion.get("output_records_sha256"),
    }
    files = conversion.get("files", [])
    checks["file_sequence"] = len(files) == count and [entry.get("row") for entry in files] == list(range(count))
    checks["per_frame_bitwise_verification"] = all(entry.get("all_arrays_bitwise_equal") is True for entry in files)
    mismatches = []
    for entry in files:
        path = converted / entry["file"]
        if not path.is_file() or path.stat().st_size != entry["bytes"] or digest(path) != entry["sha256"]:
            mismatches.append(entry["row"])
    checks["all_current_npz_hashes_match_conversion"] = not mismatches
    receipt["source_identity"] = dict(type="converted_npz", conversion_report=str(report_path),
                                      checks=checks, mismatching_npz_rows=mismatches, verified=all(checks.values()))
    if not all(checks.values()):
        add_issue(receipt, "conversion_source_identity_chain_failed", detail=receipt["source_identity"])


def sample_rows(task, episode, count, event_path=None):
    matches = [Path(event_path)] if event_path and Path(event_path).is_file() else sorted(
        (task / "repo/our_data/1110_lemon_processed/processing").glob(
            f"shard_*/episodes/{episode}/hand/nn_v5/episodes/{episode}/gripper_events.json"))
    events = read_json(matches[0]).get("events", []) if matches else []
    close = next((event["source_frame"] for event in events if event["command"] == "close"), None)
    if close is None:
        return {"first": 0, "midpoint_proxy": count // 2, "final": count - 1}, None
    opening = next((event["source_frame"] for event in events
                    if event["command"] == "open" and event["source_frame"] > close), count - 1)
    return {"first": 0, "closure": close, "carry_midpoint": (close + opening) // 2, "final": count - 1}, str(matches[0])


def contact_sheet(task, episode, product, count, event_path=None):
    selected, event_source = sample_rows(task, episode, count, event_path)
    panel_width, panel_height, label_height = 400, 225, 32
    canvas = np.full((48 + len(selected) * (panel_height + label_height), 1200, 3), 24, np.uint8)
    cv2.putText(canvas, episode, (10, 22), cv2.FONT_HERSHEY_SIMPLEX, .6, (250, 250, 250), 1, cv2.LINE_AA)
    cv2.putText(canvas, "Original | Raw mask overlay | Original LaMa", (10, 43), cv2.FONT_HERSHEY_SIMPLEX, .5, (250, 250, 250), 1, cv2.LINE_AA)
    for sample_index, (phase, frame_index) in enumerate(selected.items()):
        frame_path = product / "frames" / f"{frame_index:06d}"
        original = cv2.imread(str(frame_path / "rgb_original.png"))
        mask = cv2.imread(str(frame_path / "mask_arm.png"), cv2.IMREAD_GRAYSCALE)
        cleaned = cv2.imread(str(frame_path / "rgb_WoArm.png"))
        if original is None or mask is None or cleaned is None:
            continue
        overlay = original.copy()
        overlay[mask > 0] = (overlay[mask > 0] * .5 + np.array([30, 30, 255]) * .5).astype(np.uint8)
        top = 48 + sample_index * (panel_height + label_height)
        cv2.putText(canvas, f"{phase}: frame {frame_index}", (10, top + 23), cv2.FONT_HERSHEY_SIMPLEX, .55, (250, 250, 250), 1, cv2.LINE_AA)
        for column, image in enumerate((original, overlay, cleaned)):
            canvas[top + label_height:top + label_height + panel_height,
                   column * panel_width:(column + 1) * panel_width] = cv2.resize(image, (panel_width, panel_height), interpolation=cv2.INTER_AREA)
    destination = task / "head_removal_qa_assets" / f"{episode}.jpg"
    destination.parent.mkdir(exist_ok=True)
    if not cv2.imwrite(str(destination), canvas, [cv2.IMWRITE_JPEG_QUALITY, 93]):
        raise IOError(f"Cannot write contact sheet {destination}")
    return dict(path=str(destination), samples=selected, event_source=event_source, visually_reviewed=False)


def audit_episode(task, row, checksum, actual_hashes, source_path=None, product_path=None, event_path=None):
    episode = row["episode"]
    count = row["committed_frames"]
    source = Path(source_path) if source_path else Path(checksum["files"]["episode.hdf5"]["path"])
    product = Path(product_path) if product_path else task / "original_humanego" / episode / "head"
    receipt = dict(episode=episode, started_utc=utc_now(), status="running", expected_frames=count,
                   source=str(source), product=str(product), issues=[], source_frames_compared=0,
                   exact_original_rgb_frames=0, decoded_png_counts={name: 0 for name in IMAGE_NAMES},
                   quality_records_checked=0, zero_mask_frames=[], mask_area_over_70percent_frames=[])
    try:
        before = source.stat()
        source_hash = digest(source)
        receipt["source_sha256"] = source_hash
        receipt["manifest_sha256"] = checksum["sha256"]
        receipt["source_hash_matches_manifest"] = source_hash == checksum["sha256"]
        if not receipt["source_hash_matches_manifest"]:
            add_issue(receipt, "source_sha256_mismatch")
            return receipt
        if before.st_size != checksum["bytes"] or before.st_size != row["bytes"]:
            add_issue(receipt, "source_size_mismatch")
        metadata = read_json(product / "metadata.json")
        report = read_json(product / "report.json")
        receipt["product_signature"] = metadata.get("signature")
        receipt["report_mtime_ns"] = (product / "report.json").stat().st_mtime_ns
        if metadata.get("status") != "complete" or report.get("status") != "complete":
            add_issue(receipt, "product_not_complete")
        if any(value.get("frames_processed") != count or value.get("frames_source") != count for value in (metadata, report)):
            add_issue(receipt, "metadata_count_mismatch")
        if metadata.get("rows") != list(range(count)) or len(metadata.get("frames", [])) != count:
            add_issue(receipt, "metadata_rows_mismatch")
        preprocessing = metadata["preprocessing"]
        receipt["preprocessing"] = preprocessing
        receipt["implementation_hash_matches_1109"] = {
            name: preprocessing.get(name) == expected == actual_hashes[name]
            for name, expected in REFERENCE_1109.items()}
        if not all(receipt["implementation_hash_matches_1109"].values()):
            add_issue(receipt, "original_implementation_hash_mismatch")
        verify_source_identity(receipt, metadata, source_hash, count)
        if preprocessing.get("prompt") != "human arms . human hands ." or preprocessing.get("camera") != "head" or metadata.get("source_image_key") != "head_left_rgb":
            add_issue(receipt, "prompt_or_camera_mismatch")
        directories = sorted(int(path.name) for path in (product / "frames").iterdir() if path.is_dir() and path.name.isdigit())
        if directories != list(range(count)):
            add_issue(receipt, "frame_directory_sequence_mismatch")
        mask_areas = []
        dilated_areas = []
        with h5py.File(source, "r") as store:
            if int(store.attrs["committed_frames"]) != count or len(store["frames"]) != count or len(store["data/head_left_rgb"]) != count:
                add_issue(receipt, "hdf5_frame_count_mismatch")
            for frame_index in range(count):
                frame_path = product / "frames" / f"{frame_index:06d}"
                images = {}
                for name in IMAGE_NAMES:
                    image = cv2.imread(str(frame_path / name), cv2.IMREAD_UNCHANGED)
                    expected_shape = (720, 1280) if name.startswith("mask_") else ((390, 1920, 3) if name == "comparison.png" else (720, 1280, 3))
                    if image is None or image.shape != expected_shape or image.dtype != np.uint8:
                        add_issue(receipt, "png_decode_shape_or_dtype", frame_index, name)
                    else:
                        receipt["decoded_png_counts"][name] += 1
                        images[name] = image
                source_rgb = np.asarray(store["data/head_left_rgb"][frame_index])
                receipt["source_frames_compared"] += 1
                if "rgb_original.png" in images and np.array_equal(images["rgb_original.png"][..., ::-1], source_rgb):
                    receipt["exact_original_rgb_frames"] += 1
                else:
                    add_issue(receipt, "same_frame_original_rgb_mismatch", frame_index)
                quality = read_json(frame_path / "quality.json")
                receipt["quality_records_checked"] += 1
                record = json.loads(store["frames"][frame_index])
                if quality.get("row") != frame_index or quality.get("frame_index") != record.get("index", frame_index) or quality.get("signature") != metadata["signature"]:
                    add_issue(receipt, "quality_frame_identity_mismatch", frame_index)
                if quality.get("object_protection") is not False or quality.get("source_rgb_to_original_bgr") is not True:
                    add_issue(receipt, "quality_original_contract_mismatch", frame_index)
                raw = images.get("mask_arm.png")
                dilated = images.get("mask_arm_dilated.png")
                if raw is not None and dilated is not None:
                    if np.any((raw != 0) & (raw != 255)) or np.any((dilated != 0) & (dilated != 255)):
                        add_issue(receipt, "nonbinary_mask", frame_index)
                    if not np.array_equal(cv2.dilate(raw, np.ones((9, 9), np.uint8), iterations=2), dilated):
                        add_issue(receipt, "mask_dilation_mismatch", frame_index)
                    area = float(np.count_nonzero(raw) / raw.size)
                    dilated_area = float(np.count_nonzero(dilated) / dilated.size)
                    mask_areas.append(area)
                    dilated_areas.append(dilated_area)
                    if abs(quality.get("mask_fraction", -1) - area) > 1e-12 or abs(quality.get("dilated_mask_fraction", -1) - dilated_area) > 1e-12:
                        add_issue(receipt, "mask_area_metadata_mismatch", frame_index)
                    if area == 0:
                        receipt["zero_mask_frames"].append(frame_index)
                    if area > .7:
                        receipt["mask_area_over_70percent_frames"].append(frame_index)
        after = source.stat()
        if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
            add_issue(receipt, "source_changed_during_audit")
        capture = cv2.VideoCapture(str(product / "comparison.mp4"))
        decoded = 0
        shapes = set()
        fps = capture.get(cv2.CAP_PROP_FPS)
        while True:
            success, image = capture.read()
            if not success:
                break
            decoded += 1
            shapes.add(tuple(image.shape))
        capture.release()
        receipt["video"] = dict(decoded_frames=decoded, shapes=sorted(shapes), fps=fps)
        if decoded != count or shapes != {(390, 1920, 3)} or abs(fps - 15) > .01:
            add_issue(receipt, "comparison_video_decode_mismatch")
        if mask_areas:
            receipt["mask_fraction"] = dict(min=min(mask_areas), median=float(np.median(mask_areas)), max=max(mask_areas), dilated_max=max(dilated_areas))
        receipt["contact_sheet"] = contact_sheet(task, episode, product, count, event_path)
    except Exception as error:
        add_issue(receipt, "audit_exception", detail=f"{type(error).__name__}: {error}")
        receipt["traceback"] = traceback.format_exc()
    finally:
        receipt["status"] = "failed" if receipt["issues"] else "passed"
        receipt["finished_utc"] = utc_now()
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", type=Path, required=True)
    parser.add_argument("--watch", action="store_true")
    arguments = parser.parse_args()
    task = arguments.task.resolve()
    inventory = read_json(task / "intake/inventory.json")
    checksums = read_json(task / "intake/source_checksums.json")
    actual_hashes = {name: digest(task / "repo" / filename) for name, filename in IMPLEMENTATION_FILES.items()}
    receipts_dir = task / "head_removal_qa_receipts"
    receipts_dir.mkdir(exist_ok=True)
    while True:
        receipts = []
        pending = []
        for row in inventory["episodes"]:
            episode = row["episode"]
            receipt_path = receipts_dir / f"{episode}.json"
            if receipt_path.exists():
                receipts.append(read_json(receipt_path))
                continue
            report_path = task / "original_humanego" / episode / "head/report.json"
            if not report_path.exists() or read_json(report_path).get("status") != "complete":
                pending.append(episode)
                continue
            print(json.dumps(dict(event="audit_start", episode=episode, utc=utc_now())), flush=True)
            receipt = audit_episode(task, row, checksums["episodes"][episode], actual_hashes)
            write_json(receipt_path, receipt)
            receipts.append(receipt)
            print(json.dumps(dict(event="audit_finish", episode=episode, status=receipt["status"], exact_frames=receipt["exact_original_rgb_frames"], issues=receipt["issues"], utc=utc_now())), flush=True)
            aggregate(task, inventory, receipts_dir, actual_hashes)
        result = aggregate(task, inventory, receipts_dir, actual_hashes)
        if not result["pending_episodes"] or not arguments.watch:
            print(json.dumps({key: result[key] for key in ("status", "audited_episodes", "passed_episodes", "failed_episodes", "pending_episodes")}), flush=True)
            return int(bool(result["failed_episodes"]))
        time.sleep(20)


def aggregate(task, inventory, receipts_dir, actual_hashes):
    receipts = [value for path in sorted(receipts_dir.glob("episode_*.json"))
                if "expected_frames" in (value := read_json(path))]
    audited = {receipt["episode"] for receipt in receipts}
    pending = [row["episode"] for row in inventory["episodes"] if row["episode"] not in audited]
    failed = [receipt["episode"] for receipt in receipts if receipt["status"] != "passed"]
    value = dict(generated_utc=utc_now(), status="failed" if failed else ("running" if pending else "complete"),
                 expected_episodes=len(inventory["episodes"]), expected_frames=inventory["total_frames"],
                 audited_episodes=len(receipts), passed_episodes=len(receipts) - len(failed), failed_episodes=failed,
                 pending_episodes=pending, exact_original_rgb_frames=sum(receipt["exact_original_rgb_frames"] for receipt in receipts),
                 original_1109_hashes=REFERENCE_1109, current_implementation_hashes=actual_hashes,
                 execution="Sequential CPU only; OpenCV and numerical threads limited to one. No model inference.",
                 scope="Fresh complete HDF5 SHA256 before all-frame same-row RGB comparison; all output PNGs decoded; binary masks, exact original dilation and area metadata; full sequential video decode. No strict outside-mask pixel equality gate: original LaMa uses a Gaussian blend.",
                 failure_policy="Existing failed receipts are retained and never automatically converted to pass.",
                 visual_review={"status": "pending_manual_review", "sampling": "First/mid/final proxy until saved closure events become available."},
                 receipts=receipts)
    write_json(task / "head_removal_qa.json", value)
    return value


if __name__ == "__main__":
    raise SystemExit(main())
