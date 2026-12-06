#!/usr/bin/env python3
"""Rebuild a threshold variant from verified 0.85 results with bounded CPU workers."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import os
from pathlib import Path
import traceback

import numpy as np

import reprocess_lemon_gripper_close085 as helper
from export_lemon_validation_bundle import publish as export_bundle

ROOT = helper.ROOT
REFERENCE = helper.DEFAULT_OUTPUT
REFERENCE_VIEWER = ROOT / "visualize/lemon_close085/output"


def check_hash(path, expected):
    if expected is None or helper.sha(path) != expected:
        raise ValueError("Reference data changed: " + str(path))


def process(name, output_root, viewer_root, close, reopen):
    import cv2
    cv2.setNumThreads(1)
    reference = REFERENCE / "episodes" / name
    old_receipt_path = reference / "completion.json"
    receipt = helper.read(old_receipt_path)
    if receipt.get("status") != "passed" or receipt.get("episode") != name:
        raise ValueError("Reference episode has no passed receipt: " + name)
    output = output_root / "episodes" / name
    receipt_path = output / "completion.json"
    if receipt_path.is_file():
        completed = helper.read(receipt_path)
        if completed.get("status") != "passed":
            raise ValueError("Incomplete receipt: " + name)
        for path, expected in completed["artifacts_sha256"].items():
            check_hash(Path(path), expected)
        return completed["index"]
    if output.exists():
        raise FileExistsError("Inspect retained incomplete output before retrying: " + str(output))
    base, manifest_row = helper.paths_for(name)
    for folder in ("baseline", "optimized"):
        for path in (reference / folder).iterdir():
            if path.is_file() and path.suffix in (".npz", ".csv", ".json"):
                check_hash(path, receipt["artifacts_sha256"].get(str(path.resolve())))
    metadata = helper.read(reference / "baseline/report.json")["metadata"]
    for path in (base / "geometry/geometry.npz",
                 base / "hand/nn_v5/episodes" / name / "grasp_center_camera_nn_v5_raw.npz",
                 base / "hand/work_v6/episodes" / name / "sapiens2_depth_fused_actions.npz"):
        check_hash(path, metadata["source_files_sha256"].get(str(path.resolve())))
    targets = reference / "targets/targets.json"
    if not targets.is_file():
        targets = base / "target_variants/early_reference/targets/targets.json"
    old_optimization = helper.read(reference / "optimized/optimization_report.json")
    check_hash(targets, old_optimization["source_files_sha256"].get(str(targets.resolve())))
    output.mkdir(parents=True)
    comparison = helper.derive_baseline(name, base, output / "baseline", close=close, reopen=reopen,
                                        previous_baseline=reference / "baseline")
    helper.derive_optimized(base, output / "baseline", output / "optimized",
                            previous_optimized=reference / "optimized", targets=targets)
    old_actions = helper.load_npz(reference / "baseline/actions_marker_raw.npz")
    new_actions = helper.load_npz(output / "baseline/actions_marker_raw.npz")
    same_render = all(np.array_equal(old_actions[key], new_actions[key], equal_nan=True) for key in
        ("frame_index", "head_image_timestamp_ns", "T_marker_grasp", "pose_valid", "grasp_state", "grasp_valid"))
    if same_render:
        media = reference / "gripper/head"
        for filename in ("gripper_geometry.npz", "metadata.json", "gripper.mp4", "comparison.mp4"):
            path = media / filename
            check_hash(path, receipt["artifacts_sha256"].get(str(path.resolve())))
        (output / "gripper").mkdir()
        (output / "gripper/head").symlink_to(media.resolve(), target_is_directory=True)
        helper.write(output / "media_reuse.json", dict(status="passed", source=str(media.resolve()),
            source_completion_sha256=helper.sha(old_receipt_path), raw_pose_state_validity_timestamps_exactly_equal=True,
            reason="Every renderer input array is identical; source media and provenance remain unchanged."))
    else:
        head = reference / "humanego/head"
        if not head.is_dir():
            head = Path(manifest_row["humanego_head"])
        helper.render_episode(head, output / "baseline/actions_marker_raw.npz",
                              base / "geometry/geometry.npz", output / "gripper/head")
    helper.validate_media(output)
    for relative in ("baseline/verification.json", "baseline/independent_validation.json", "optimized/verification.json"):
        if helper.read(output / relative).get("status") != "passed":
            raise ValueError("Independent validation did not pass: " + relative)
    index = helper.publish(name, base, output, viewer_root, source_viewer=REFERENCE_VIEWER, close=close)
    paths = {path.resolve() for path in output.rglob("*") if path.is_file()}
    paths.update((output / "gripper/head" / filename).resolve() for filename in
                 ("gripper_geometry.npz", "metadata.json", "gripper.mp4", "comparison.mp4"))
    artifacts = {str(path): helper.sha(path) for path in sorted(paths)}
    helper.write(receipt_path, dict(status="passed", completed_utc=helper.now(), episode=name, index=index,
        threshold_comparison=comparison, artifacts_sha256=artifacts, media_reused=same_render,
        reference_completion_sha256=helper.sha(old_receipt_path),
        validation="Independent marker/pick-place checks; exact original raw pose; full video decoding; verified media reuse only when all renderer input arrays match."))
    return index


def run(args):
    preview = helper.read(args.output / "threshold_preview.json")
    if preview["close_ratio"] != args.close or preview["reopen_ratio"] != args.reopen:
        raise ValueError("Preview threshold does not match requested threshold")
    source = helper.read(REFERENCE_VIEWER / "index.json")
    qualified = [row["episode"] for row in source["episodes"] if row.get("status") == "complete"]
    selected = [row["episode"] for row in preview["episodes"] if row["status"] == "selected_first_cycle"]
    if set(qualified) != set(selected):
        raise ValueError("New threshold changes qualified episodes; review those sources before rebuilding")
    exclusions = helper.read(REFERENCE_VIEWER / "review_exclusions.json")
    exclusions.update(recorded_utc=helper.now(), threshold=dict(close=args.close,reopen=args.reopen))
    for row in preview["episodes"]:
        if row["episode"] not in exclusions["episodes"]:
            continue
        item = exclusions["episodes"][row["episode"]]
        item["phase_selection_status"] = row["status"]
        if item["status"] == "needs_phase_review":
            item["reason"] = (f"按闭合{args.close:.2f}、重开{args.reopen:.1f}及原有两遍滤波，"
                f"抓放周期检查未通过（{row['status']}）；原观测保留，未收录合格数据包。")
    helper.write(args.viewer_output / "review_exclusions.json", exclusions)
    state = dict(status="running", pid=os.getpid(), close=args.close, reopen=args.reopen, workers=args.workers,
                 expected=len(source["episodes"]), eligible=len(qualified), completed=0, failed=0, episodes={},
                 started_utc=helper.now())
    def publish_progress():
        rows = [item["index"] for item in state["episodes"].values() if item["status"] == "complete"]
        state.update(completed=len(rows), failed=sum(item["status"] == "failed" for item in state["episodes"].values()),
                     updated_utc=helper.now())
        helper.publish_index(args.viewer_output, rows, source_viewer=REFERENCE_VIEWER, close=args.close, reopen=args.reopen)
        helper.write(args.output / "status.json", state)
        export_bundle(args.output, args.viewer_output / "index.json", args.viewer_output / "validation_data",
                      close=args.close, reopen=args.reopen, viewer_url=args.viewer_url)
    publish_progress()
    # Publish unchanged signals first so verification data becomes available quickly.
    changes = {row["episode"]: row.get("changed_frames",0) for row in preview["episodes"]}
    qualified.sort(key=lambda name: (changes[name] != 0, name))
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        pending = {pool.submit(process,name,args.output,args.viewer_output,args.close,args.reopen): name for name in qualified}
        for future in as_completed(pending):
            name = pending[future]
            try:
                index = future.result()
                state["episodes"][name] = dict(status="complete", index=index, completed_utc=helper.now())
            except Exception as error:
                traceback.print_exc()
                state["episodes"][name] = dict(status="failed", error=repr(error))
            publish_progress()
            print(json.dumps(dict(episode=name,completed=state["completed"],failed=state["failed"])),flush=True)
    state.update(status="completed_with_review_exclusions" if not state["failed"] else "failed",finished_utc=helper.now())
    publish_progress()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--close", type=float, default=.90)
    parser.add_argument("--reopen", type=float, default=1.)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--output", type=Path, default=helper.COMBINED / "gripper_close090")
    parser.add_argument("--viewer-output", type=Path, default=ROOT / "visualize/lemon_close090/output")
    parser.add_argument("--viewer-url", default="http://127.0.0.1:8916/")
    args = parser.parse_args()
    if not 0 < args.close < args.reopen or not 1 <= args.workers <= 4:
        parser.error("Require 0 < close < reopen and 1..4 workers")
    run(args)


if __name__ == "__main__":
    main()
