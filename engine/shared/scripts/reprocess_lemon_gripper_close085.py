#!/usr/bin/env python3
"""Derive a lower-close-threshold comparison without repeating model inference."""
from __future__ import annotations

import argparse
from dataclasses import asdict
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shutil
import sys
import os
import time
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from best_post_process.filtering import FilterConfig, first_grasp_cycle, rotation_distance
from convert_wilor_to_robot_actions import smooth_grasp_like_wilor, reference_grasp_smoothing
from postprocess_head_marker import export_actions, filter_marker_trajectory, load_npz, verify_result
from process_pickplace_optimization import run as optimize
from render_original_humanego_gripper import render_episode
from validate_marker_actions import validate_episode
from validate_pickplace_actions import validate_export

COMBINED = ROOT / "our_data/1110_lemon_combined"
DEFAULT_OUTPUT = COMBINED / "gripper_close085"
SOURCE_VIEWER = ROOT / "visualize/lemon_53_head/output"


def now():
    return datetime.now(timezone.utc).isoformat()


def read(path):
    return json.loads(path.read_text())


def plain(value):
    if isinstance(value, dict):
        return {str(key): plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [plain(item) for item in value]
    if isinstance(value, np.ndarray):
        return plain(value.tolist())
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        return float(value) if np.isfinite(value) else None
    return value


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(plain(value), ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def threshold_states(ratio, distance, palm, valid, close=.85, reopen=1.):
    if not 0 < close < reopen:
        raise ValueError("Require 0 < close < reopen")
    ratio, distance, palm = [np.asarray(value, float) for value in (ratio, distance, palm)]
    valid = np.asarray(valid, bool)
    if not (ratio.shape == distance.shape == palm.shape == valid.shape) or valid.ndim != 1:
        raise ValueError("Gripper measurements must be aligned vectors")
    normalized = np.where(palm > .01, ratio, distance / .105)
    present = valid & np.isfinite(normalized)
    raw = np.full(len(valid), -1, np.int8)
    state = 0
    for index in range(len(valid)):
        if not present[index]:
            state = 0
            continue
        if state == 0 and normalized[index] < close:
            state = 1
        elif state == 1 and normalized[index] >= reopen:
            state = 0
        raw[index] = state
    first = smooth_grasp_like_wilor(raw, present)
    final = smooth_grasp_like_wilor(first, present)
    for passes, result in ((1, first), (2, final)):
        np.testing.assert_array_equal(reference_grasp_smoothing(raw, present, passes), result)
    return dict(grasp_state_raw=raw, grasp_state_smoothed_pass1=first, grasp_state=final,
                grasp_valid=present, normalized_gap=normalized)


def edges(states):
    return [dict(row=int(index), state=int(states[index])) for index in range(1, len(states))
            if states[index] >= 0 and states[index - 1] >= 0 and states[index] != states[index - 1]]


def paths_for(name):
    prior = name.startswith("episode_20261109_")
    base = ((ROOT / "our_data/1109_10_demos_processed") if prior else COMBINED / "local_processing")
    episode = base / "processing/episodes" / name
    manifest = COMBINED / "viewer_manifest_1109.json" if prior else COMBINED / "local_processing/head_viewer_manifest.json"
    row = next((item for item in read(manifest)["episodes"] if item["episode"] == name), None) if manifest.is_file() else None
    return episode, row


def derive_baseline(name, base, output, *, close=.85, reopen=1., previous_baseline=None):
    source = base / "hand/nn_v5/episodes" / name / "grasp_center_camera_nn_v5_raw.npz"
    fused = base / "hand/work_v6/episodes" / name / "sapiens2_depth_fused_actions.npz"
    geometry_path = base / "geometry/geometry.npz"
    previous_baseline = previous_baseline or base / "baseline"
    old_trajectory_path = previous_baseline / "trajectory.npz"
    object_path = previous_baseline / "object_positions.npz"
    camera, original, geometry, previous, objects = [load_npz(path) for path in
        (source, fused, geometry_path, old_trajectory_path, object_path)]
    for values in (camera, original, geometry, objects):
        np.testing.assert_array_equal(values["frame_index"], previous["frame_index"])
    labels = threshold_states(original["pinch_ratio"], original["pinch_distance_m"],
                              original["palm_length_m"], original["grasp_valid"], close=close, reopen=reopen)
    camera["grasp_state"], camera["grasp_valid"] = labels["grasp_state"], labels["grasp_valid"]
    output.mkdir(parents=True, exist_ok=True)
    tag = f"{close:.2f}".replace(".", "")
    camera_path = output / f"camera_trajectory_close{tag}.npz"
    np.savez_compressed(camera_path, **camera)
    signal_path = output / "gripper_threshold_signals.npz"
    np.savez_compressed(signal_path, frame_index=previous["frame_index"], time_s=previous["time_s"],
                        old_grasp_state=previous["grasp_state"], **labels)
    meta = json.loads(str(previous["metadata_json"]))
    config = FilterConfig(**meta["filter_config"])
    selected, _, selection = first_grasp_cycle(camera["time_s"], camera["frame_index"],
        camera["grasp_state"], camera["grasp_valid"], config.max_frame_gap_s)
    if selection["status"] != "selected_first_cycle":
        raise ValueError("Lower threshold has no complete first cycle: " + selection["status"])
    objects["constraint_valid"] &= selected
    result, selection = filter_marker_trajectory(camera, geometry, objects, config)
    np.testing.assert_array_equal(result["T_marker_grasp_raw"], previous["T_marker_grasp_raw"])
    identities = {str(path.resolve()): sha(path) for path in
                  (source, camera_path, fused, geometry_path, old_trajectory_path, object_path, signal_path, Path(__file__))}
    previous_threshold = meta.get("gripper_threshold", {}).get("close_ratio", 1.)
    meta.update(version=f"ego_marker_gripper_close{tag}_v1", phase_selection=selection,
                gripper_definition=f"0=open,1=closed; close normalized WiLoR tip gap <{close:.2f}; reopen >={reopen:.1f}; original two-pass filter",
                gripper_threshold=dict(close_ratio=close, reopen_ratio=reopen, fallback_close_distance_m=.105*close,
                    fallback_reopen_distance_m=.105*reopen, invalid_measurement_resets_to_open=True,
                    state_source="Original WiLoR gap / wrist-to-middle-MCP palm length; not stereo fingertip depth",
                    filtering="Original WiLoR two passes, size5, >0.5, runs<=5 flip"),
                source_files_sha256=identities,
                derived_from_previous_baseline=str(previous_baseline.resolve()),
                object_measurements_reused=str(object_path.resolve()),
                object_measurement_limitation="Only existing verified color/depth observations are reused; unavailable rows remain invalid.",
                code_sha256={str(Path(__file__).relative_to(ROOT)): sha(Path(__file__))})
    result["metadata_json"] = np.asarray(json.dumps(meta, ensure_ascii=False, allow_nan=False))
    np.savez_compressed(output / "trajectory.npz", **result)
    np.savez_compressed(output / "object_positions.npz", **objects)
    export_actions(output, result, meta)
    verification = verify_result(load_npz(output / "trajectory.npz"), camera, geometry, config)
    write(output / "verification.json", verification)
    independent = validate_episode(output, geometry_path)
    write(output / "independent_validation.json", independent)
    old_edges, new_edges = edges(previous["grasp_state"]), edges(result["grasp_state"])
    old_close = next((item["row"] for item in old_edges if item["state"] == 1), None)
    new_close = next((item["row"] for item in new_edges if item["state"] == 1), None)
    comparison = dict(episode=name, frames=len(selected), old_edges=old_edges, new_edges=new_edges,
        changed_state_frames=int(np.sum(result["grasp_state"] != previous["grasp_state"])),
        close_delay_frames=None if old_close is None or new_close is None else new_close-old_close,
        close_delay_s=None if old_close is None or new_close is None else float(previous["time_s"][new_close]-previous["time_s"][old_close]),
        raw_pose_exactly_preserved=True, old_threshold=previous_threshold, close_threshold=close, reopen_threshold=reopen,
        interpretation="A smaller distance threshold closes later and rejects shallow pinches; it does not command lower physical force.")
    write(output / "threshold_comparison.json", comparison)
    write(output / "report.json", dict(metadata=meta, verification=verification, threshold_comparison=comparison,
        position_repaired_frames=result["frame_index"][result["position_repaired"]],
        rotation_repaired_frames=result["frame_index"][result["rotation_repaired"]],
        review_frames=result["frame_index"][result["review_required"]]))
    return comparison


def derive_optimized(base, baseline, output, *, previous_optimized=None, targets=None):
    original = (previous_optimized or base / "target_variants/early_reference/optimized") / "optimization_report.json"
    config = read(original)["config"]
    targets = targets or base / "target_variants/early_reference/targets/targets.json"
    geometry = base / "geometry/geometry.npz"
    arguments = SimpleNamespace(source_actions=baseline / "actions_marker_smoothed.npz",
        raw_actions=baseline / "actions_marker_raw.npz", targets=targets, geometry=geometry,
        output=output, skip_plots=True, **{key: config[key] for key in
        ("max_change_m", "smoothing_strength", "max_frame_gap_s", "position_scale_m", "acceleration_scale_m_s2")})
    optimize(arguments)
    receipt = validate_export(output, arguments.source_actions, arguments.raw_actions, targets, geometry)
    write(output / "verification.json", receipt)


def publish(name, base, output, viewer_root, *, source_viewer=None, close=.85):
    old_path = (source_viewer or SOURCE_VIEWER) / "episodes" / name
    old_report = read(old_path / "episode.json")
    trajectory = load_npz(output / "baseline/trajectory.npz")
    optimized = load_npz(output / "optimized/actions_marker_optimized.npz")
    gripper = load_npz(output / "gripper/head/gripper_geometry.npz")
    destination = viewer_root / "episodes" / name
    destination.mkdir(parents=True, exist_ok=True)
    for link_name, target in (("source", old_path), ("gripper", output / "gripper/head")):
        link = destination / link_name
        if not link.exists():
            link.symlink_to(target.resolve(), target_is_directory=True)
    np.testing.assert_array_equal(trajectory["frame_index"], [frame["index"] for frame in old_report["frames_data"]])
    for index, frame in enumerate(old_report["frames_data"]):
        for field in ("cloud", "rgb", "hand_mask", "clean", "mask"):
            if frame.get(field):
                frame[field] = "source/" + frame[field]
        for label, field, valid in (("raw", "T_marker_grasp_raw", "source_pose_valid"),
                                    ("baseline", "T_marker_grasp", "pose_valid")):
            frame[label] = trajectory[field][index] if trajectory[valid][index] else None
        frame["optimized"] = optimized["T_marker_grasp"][index] if optimized["pose_valid"][index] else None
        frame.update(grasp_state=trajectory["grasp_state"][index], grasp_valid=trajectory["grasp_valid"][index],
                     phase=trajectory["phase"][index], review_required=trajectory["review_required"][index],
                     gripper=f"gripper/frames/{index:06d}/rgb_WoArm_WArmObjKpts.png",
                     gripper_segments=gripper["segments_marker_m"][index] if gripper["valid"][index] else None)
        for field in ("cloud", "rgb", "hand_mask", "clean", "mask", "gripper"):
            if frame.get(field) and not (destination / frame[field]).is_file():
                raise FileNotFoundError(destination / frame[field])
        np.testing.assert_array_equal(gripper["T_marker_grasp_raw"][index], trajectory["T_marker_grasp_raw"][index])
    report = read(output / "optimized/optimization_report.json")
    old_report.update(gripper_video="gripper/gripper.mp4", comparison_video="gripper/comparison.mp4",
        clean_video="source/"+old_report["clean_video"] if old_report.get("clean_video") else None,
        variant="gripper_close"+f"{close:.2f}".replace(".", ""), source_episode_json_sha256=sha(old_path / "episode.json"),
        cloud_assets_reused_from=str(old_path.resolve()),
        threshold_comparison=read(output / "baseline/threshold_comparison.json"),
        optimization_status=report["status"], rejected_optimization_blocks=report.get("rejected_blocks",0))
    write(destination / "episode.json", old_report)
    html = (ROOT / "visualize/lemon_53_head/viewer.html").read_text()
    html = html.replace("Head 原始 RGB-D → marker 坐标轨迹", f"闭爪阈值 {close:.2f} · Head RGB-D → marker 动作")
    (destination / "viewer.html").write_text(html)
    return dict(episode=name, frames=old_report["frames"], status="complete", clean_ready=True,
        gripper_ready=True, optimized_ready=True, viewer=f"episodes/{name}/viewer.html",
        marker_invalid_frames=old_report["marker_invalid_frames"],
        rejected_optimization_blocks=old_report["rejected_optimization_blocks"])


def validate_media(output):
    import cv2
    geometry = load_npz(output / "gripper/head/gripper_geometry.npz")
    actions = load_npz(output / "baseline/actions_marker_raw.npz")
    np.testing.assert_array_equal(geometry["grasp_state"], actions["grasp_state"])
    np.testing.assert_array_equal(geometry["T_marker_grasp_raw"], actions["T_marker_grasp"])
    count = len(actions["frame_index"])
    videos = []
    for filename in ("gripper.mp4", "comparison.mp4"):
        path = output / "gripper/head" / filename
        capture = cv2.VideoCapture(str(path))
        decoded = 0
        try:
            while True:
                success, image = capture.read()
                if not success:
                    break
                if image is None or image.ndim != 3:
                    raise ValueError("Invalid decoded gripper video frame")
                decoded += 1
        finally:
            capture.release()
        if decoded != count:
            raise ValueError(f"Gripper video frame mismatch: {path}: {decoded}/{count}")
        videos.append(dict(file=str(path.resolve()), frames=decoded, sha256=sha(path)))
    receipt = dict(status="passed", frames=count, videos=videos, binary_state_matches_actions=True,
                   raw_pose_exactly_matches_actions=True, completed_utc=now())
    write(output / "gripper_media_validation.json", receipt)
    return receipt


def process(name, output_root, viewer_root):
    base, row = paths_for(name)
    if row is None:
        raise ValueError("No verified source manifest: " + name)
    output = output_root / "episodes" / name
    receipt_path = output / "completion.json"
    if receipt_path.is_file() and read(receipt_path).get("status") == "passed":
        return read(receipt_path)["index"]
    if output.exists():
        raise FileExistsError("Incomplete attempt retained, choose another output or inspect: " + str(output))
    output.mkdir(parents=True)
    comparison = derive_baseline(name, base, output / "baseline")
    derive_optimized(base, output / "baseline", output / "optimized")
    render_episode(Path(row["humanego_head"]), output / "baseline/actions_marker_raw.npz",
                   base / "geometry/geometry.npz", output / "gripper/head")
    validate_media(output)
    index = publish(name, base, output, viewer_root)
    artifacts = {str(path.resolve()): sha(path) for path in output.rglob("*") if path.is_file()}
    write(receipt_path, dict(status="passed", completed_utc=now(), episode=name, index=index,
        threshold_comparison=comparison, artifacts_sha256=artifacts,
        validation="Independent marker and pick/place validators; raw pose exact equality; full original gripper renderer; reused verified measured clouds.",
        source_viewer_sha256=sha(SOURCE_VIEWER / "episodes" / name / "episode.json")))
    return index


def comparison_review(comparison):
    delay = comparison.get("close_delay_s")
    old = comparison.get("old_threshold", 1.)
    close = comparison.get("close_threshold", .85)
    if delay is None:
        return dict(severity="review", notes=[
            f"原{old:g}阈值未形成完整抓放周期；本条直接按{close:.2f}阈值重建并通过独立校验。"
            "原始位姿保留；旧版没有可比的完整周期，请对照原图复查开合事件。"],
            frames=sorted({event["row"] for event in comparison["new_edges"][:2]}))
    direction = "提前" if delay < 0 else "延后" if delay > 0 else "变化"
    timing = (f"{direction}{abs(comparison['close_delay_frames'])}帧（{abs(delay):.3f}秒）"
              if delay else "时刻不变")
    note = f"闭爪阈值{old:g}→{close:.2f}，首次闭合{timing}；原始位姿逐元素保留。"
    if abs(delay) > .5:
        note += "闭合时间变化较大，请重点对照原图确认；不代表准确性已改善。"
    return dict(severity="review" if abs(delay) > .5 else "info", notes=[note],
                frames=sorted({event["row"] for event in comparison["old_edges"][:1]+comparison["new_edges"][:1]}))


def publish_index(viewer_root, rows, *, source_viewer=None, close=.85, reopen=1.):
    viewer_root.mkdir(parents=True, exist_ok=True)
    source_index = read((source_viewer or SOURCE_VIEWER) / "index.json")
    exclusion_path = viewer_root / "review_exclusions.json"
    exclusions = read(exclusion_path).get("episodes", {}) if exclusion_path.is_file() else {}
    by_name = {row["episode"]: row for row in rows}
    result = []
    for source in source_index["episodes"]:
        name = source["episode"]
        row = dict(by_name.get(name, dict(episode=name, status="waiting_for_threshold_variant")))
        if name not in by_name and name in exclusions:
            exclusion = exclusions[name]
            row.update(status=exclusion["status"], error=exclusion["reason"],
                       visual_review=dict(severity="review", notes=[exclusion["reason"]], frames=[]))
        if name in by_name and source.get("visual_review"):
            row["visual_review"] = source["visual_review"]
        if row.get("viewer"):
            report = read(viewer_root / Path(row["viewer"]).parent / "episode.json")
            comparison = report["threshold_comparison"]
            previous = row.get("visual_review", {})
            review = comparison_review(comparison)
            severity = "review" if "review" in (review["severity"], previous.get("severity")) else review["severity"]
            row["visual_review"] = dict(severity=severity,
                notes=list(previous.get("notes",[]))+review["notes"],
                frames=sorted(set(previous.get("frames",[])+review["frames"])))
        result.append(row)
    write(viewer_root / "index.json", dict(title=f"Close {close:.2f} / open {reopen:.1f} · 两种 marker 动作", episodes=result,
        ready=sum(bool(row.get("viewer")) for row in result)))
    html = (ROOT / "visualize/lemon_53_head/index.html").read_text()
    html = html.replace("Head RGB-D · marker 动作 · HumanEgo 去手与夹爪", f"闭爪 {close:.2f} / 打开 {reopen:.1f} · marker 动作与夹爪")
    html = html.replace("使用头戴相机同帧图像、深度与掩码。逐条检查两种平滑方案；夹爪为合成可视符号。",
        f"闭合间距阈值 {close:.2f}，重开 {reopen:.1f}；原始位姿保持，两种平滑按新开合重新计算。点云和去手图复用已核验源；夹爪为合成符号。")
    html = html.replace("；其余等待处理，完成后自动加入。", "；未完成条目请查看复查说明。")
    html = html.replace("</nav>", '<a href="validation_data/actions_latest.zip" download>下载动作验证数据</a></nav>')
    (viewer_root / "index.html").write_text(html)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--viewer-output", type=Path, default=ROOT / "visualize/lemon_close085/output")
    parser.add_argument("--episode", action="append")
    parser.add_argument("--watch", action="store_true")
    parser.add_argument("--interval", type=float, default=30.)
    parser.add_argument("--retry-failed", action="store_true")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    state_path = args.output / "status.json"
    state = read(state_path) if state_path.is_file() else dict(episodes={})
    state.update(pid=os.getpid(), command=sys.argv)
    if args.retry_failed:
        for name, value in list(state["episodes"].items()):
            if value.get("status") == "failed" and (not args.episode or name in args.episode):
                failed = args.output / "episodes" / name
                if failed.exists():
                    archive = args.output / "failed_attempts" / (name+"_"+datetime.now().strftime("%Y%m%dT%H%M%S"))
                    archive.parent.mkdir(parents=True,exist_ok=True)
                    failed.rename(archive)
                state["episodes"].pop(name)
    while True:
        source = read(SOURCE_VIEWER / "index.json")
        for row in source["episodes"]:
            name = row["episode"]
            if args.episode and name not in args.episode:
                continue
            if row.get("status") != "complete" or state["episodes"].get(name, {}).get("status") in ("complete", "failed"):
                continue
            state.update(status="running", current_episode=name, updated_utc=now())
            write(state_path, state)
            try:
                index = process(name, args.output, args.viewer_output)
                state["episodes"][name] = dict(status="complete", index=index, completed_utc=now())
            except Exception as error:
                import traceback
                traceback.print_exc()
                state["episodes"][name] = dict(status="failed", error=repr(error), updated_utc=now())
            completed = [item["index"] for item in state["episodes"].values() if item.get("status") == "complete"]
            publish_index(args.viewer_output, completed)
            state.update(completed=len(completed), failed=sum(item.get("status") == "failed" for item in state["episodes"].values()), updated_utc=now())
            write(state_path, state)
            print(json.dumps(dict(episode=name, result=state["episodes"][name], completed=len(completed)),ensure_ascii=False), flush=True)
        if not args.watch or state.get("completed") == 53:
            break
        state.update(status="waiting_for_verified_source", updated_utc=now())
        write(state_path, state)
        time.sleep(args.interval)
    state.update(status="complete" if state.get("completed") == 53 else "selected_complete", updated_utc=now())
    write(state_path, state)


if __name__ == "__main__":
    main()
