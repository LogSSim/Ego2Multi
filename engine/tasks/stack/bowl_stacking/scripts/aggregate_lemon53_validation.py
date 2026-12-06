#!/usr/bin/env python3
"""Aggregate existing validation receipts for the exact 53-episode lemon batch."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
COMBINED = ROOT / "our_data/1110_lemon_combined"
OLD = ROOT / "our_data/1109_10_demos_processed"
LOCAL = COMBINED / "local_processing"
VIEWER = ROOT / "visualize/lemon_53_head/output"
STAGE_ARTIFACTS = {
    "geometry": ("geometry", ("geometry.npz", "report.json")),
    "baseline": ("baseline", ("actions_marker_raw.npz", "actions_marker_raw.csv", "actions_marker_smoothed.npz",
                                "actions_marker_smoothed.csv", "trajectory.npz", "report.json", "verification.json")),
    "optimized_early_reference": ("target_variants/early_reference/optimized",
        ("actions_marker_optimized.npz", "actions_marker_optimized.csv", "optimization_details.npz", "optimization_report.json", "verification.json")),
}


def read(path, default=None):
    return json.loads(path.read_text()) if path.is_file() else ({} if default is None else default)


def write(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")
    temporary.replace(path)


def sha256(path):
    result = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            result.update(chunk)
    return result.hexdigest()


def stage_identity(base, episode, source_hash):
    checks = {}
    expected = {}
    for stage, (directory, filenames) in STAGE_ARTIFACTS.items():
        receipt = read(base / "receipts" / (stage + ".json"))
        artifacts = {str(Path(path).resolve()): value for path, value in receipt.get("artifacts_sha256", {}).items()}
        required = [str((base / directory / filename).resolve()) for filename in filenames]
        checks[stage] = (receipt.get("status") == "passed" and receipt.get("episode") == episode
                         and receipt.get("identity", {}).get("source_sha256") == source_hash
                         and all(path in artifacts and Path(path).is_file() for path in required))
        if checks[stage]:
            expected.update({path: artifacts[path] for path in required})
    return checks, expected


def check_episode(item, source_hash, index, old_products, old_video, old_publication):
    name, count, batch = item["episode"], item["committed_frames"], item["batch"]
    prior = batch == "1109"
    base = (OLD if prior else LOCAL) / "processing/episodes" / name
    viewer = VIEWER / "episodes" / name
    head_path = Path(old_products[name]["humanego_head"]) if prior else LOCAL / "original_humanego" / name / "head"
    qa_path = (COMBINED / "head_removal_qa_1109_receipts" / (name + ".json") if prior
               else LOCAL / "qa" / name / "head_removal_qa.json")
    gripper_path = COMBINED / "gripper" / name / "head" if prior else LOCAL / "gripper" / name / "head"
    baseline = read(base / "baseline/verification.json")
    optimized = read(base / "target_variants/early_reference/optimized/verification.json")
    optimization = read(base / "target_variants/early_reference/optimized/optimization_report.json")
    targets = read(base / "target_variants/early_reference/targets/targets.json")
    head, clean = read(qa_path), read(head_path / "metadata.json")
    gripper = read(gripper_path / "metadata.json")
    fit = read(base / "hand/nn_v5/episodes" / name / "fit_report.json")
    cloud = read(viewer / "validation.json")
    published = read(viewer / "build_report.json")
    publication = read(base / "review_publication.json") if not prior else old_publication
    video = read(viewer / "gripper_video_validation.json") if not prior else old_video
    visual_path = (qa_path.parent / (name + "_visual_review.json") if prior
                   else qa_path.parent / "head_removal_visual_review.json")
    visual = read(visual_path)
    processing_issue = read(base / "processing_issue.json")
    index_row = index.get(name, {})
    target_values = [targets.get(kind, {}).get("position_marker_m", []) for kind in ("pick", "place")]
    checks = {
        "action_stage_identity": all(stage_identity(base, name, source_hash)[0].values()),
        "index_complete": index_row.get("status") == "complete" and index_row.get("frames") == count
                          and index_row.get("viewer") == f"episodes/{name}/viewer.html",
        "baseline_verification": baseline.get("status") == "passed" and baseline.get("frames") == count,
        "optimized_verification": optimized.get("status") == "passed"
            and all(optimized.get("variants", {}).get(variant, {}).get("frames") == count for variant in ("raw", "source", "optimized"))
            and optimized.get("source_data_hashes_match") is True,
        "both_metric_targets": all(len(position) == 3 and all(isinstance(value, (int, float)) and math.isfinite(value) for value in position) for position in target_values),
        "head_qa": head.get("status") == "passed" and head.get("episode") == name
            and head.get("expected_frames") == count and head.get("exact_original_rgb_frames") == count
            and head.get("source_sha256") == source_hash and head.get("manifest_sha256") == source_hash
            and head.get("product_signature") == clean.get("signature") and clean.get("status") == "complete"
            and Path(head.get("product", "/missing")).resolve() == head_path.resolve(),
        "head_video": head.get("video", {}).get("decoded_frames") == count,
        "gripper_identity": gripper.get("status") == "complete" and gripper.get("episode") == name
            and gripper.get("frames_processed") == count and gripper.get("camera") == "head"
            and gripper.get("future_smoothed_action_used") is False,
        "cloud_validation": cloud.get("status") == "passed" and cloud.get("episode") == name
            and cloud.get("frames") == count and cloud.get("checked_mask_frames") == count,
        "nn_v5_report": fit.get("version") == "nn_v5" and fit.get("episode") == name and fit.get("frames") == count
            and 0 <= fit.get("valid_stereo_observations", -1) <= fit.get("total_joint_frames", -2),
        "published_files": (viewer / "episode.json").is_file() and (viewer / "viewer.html").is_file(),
    }
    if prior:
        signatures = publication.get("signature", [])
        checks["publication_receipt"] = publication.get("complete") == 10 and any(entry[0] == name and entry[1] and entry[2] and "head" in entry[3] for entry in signatures)
        checks["gripper_videos"] = video.get("status") == "passed" and video.get("episodes") == 10 and video.get("frames") == 2156 and video.get("h264_videos_fully_decoded") == 20
    else:
        checks["publication_receipt"] = publication.get("status") == "passed" and publication.get("episode") == name and publication.get("source_hdf5_sha256") == source_hash and Path(publication.get("viewer", "/missing")).resolve() == viewer.resolve() and qa_path.is_file() and publication.get("head_qa_sha256") == sha256(qa_path)
        streams = video.get("videos", {})
        checks["gripper_videos"] = video.get("status") == "passed" and all(
            int(streams.get(key, {}).get("decoded_frames", streams.get(key, {}).get("nb_read_frames", -1))) == count
            for key in ("gripper_video", "comparison_video"))
    explicit_failures = [label for label, receipt in (("head", head), ("baseline", baseline), ("optimized", optimized), ("cloud", cloud), ("video", video)) if receipt.get("status") == "failed"]
    if processing_issue.get("status") in ("failed", "deferred_phase_review"):
        explicit_failures.append("processing_issue:" + processing_issue["status"])
    for stage in ("convert", "geometry", "hand", "baseline", "targets_early_reference", "optimized_early_reference", "comparison_early_reference"):
        if read(base / "receipts" / (stage + ".json")).get("status") == "failed":
            explicit_failures.append("processing_stage:" + stage)
    claims_complete = index_row.get("status") == "complete" or (not prior and publication.get("status") == "passed")
    status = "failed" if explicit_failures else ("validated" if all(checks.values()) else ("failed" if claims_complete else "in_progress"))
    valid_stereo, joint_frames = fit.get("valid_stereo_observations"), fit.get("total_joint_frames")
    return dict(episode=name, batch=batch, frames=count, status=status, checks=checks,
                unmet_checks=[key for key, passed in checks.items() if not passed], explicit_failures=explicit_failures,
                processing_issue=processing_issue,
                source_sha256=source_hash, head_qa=str(qa_path), base=str(base), viewer=str(viewer),
                publication_receipt=str(base / "review_publication.json") if not prior else str(OLD / "review_publication.json"),
                baseline_verification=baseline, optimized_verification=optimized,
                marker_invalid_frames=published.get("marker_invalid_frames", index_row.get("marker_invalid_frames", [])),
                raw_invalid_frames=published.get("raw_invalid_frames", []),
                gripper_invalid_frames=gripper.get("invalid_frame_indices", []),
                optimization_status=optimization.get("status"), rejected_optimization_blocks=optimization.get("rejected_blocks", 0),
                valid_actions=baseline.get("valid_actions"),
                head_exact_rgb_frames=head.get("exact_original_rgb_frames", 0),
                video_checks=dict(head=head.get("video"), gripper=video, prior_batch_receipt=prior),
                stereo=dict(valid_observations=valid_stereo, total_joint_frames=joint_frames,
                            support_fraction=valid_stereo / joint_frames if joint_frames else None,
                            per_joint_stereo_valid=fit.get("per_joint_stereo_valid"),
                            closure_pm5_stereo_valid=fit.get("close_pm5_stereo_valid"),
                            reprojection_left_median_px=fit.get("reprojection_left_median_px"),
                            reprojection_left_p95_px=fit.get("reprojection_left_p95_px"),
                            calibration_stereo_scale_supported=fit.get("calibration", {}).get("stereo_scale_supported")),
                contact_sheet=head.get("contact_sheet"),
                visual_review=str(visual_path) if visual_path.exists() else None,
                visual_issues=visual.get("issues", []))


def final_sha_check(rows):
    results = []
    for row in rows:
        base, viewer = Path(row["base"]), Path(row["viewer"])
        stage_checks, expected = stage_identity(base, row["episode"], row["source_sha256"])
        failures = ["missing_or_mismatched_stage_receipt:" + stage for stage, passed in stage_checks.items() if not passed]
        checksums = read(viewer / "checksums.json").get("files", {})
        published = read(viewer / "episode.json")
        selected = {"episode.json", "validation.json", "viewer.html", "gripper_video_validation.json"}
        selected.update(published.get(key) for key in ("clean_video", "gripper_video", "comparison_video") if published.get(key))
        frames = published.get("frames_data", [])
        for offset in sorted({0, len(frames) // 2, len(frames) - 1}):
            if offset < 0 or not frames:
                continue
            if row["batch"] == "1110" and any(not frames[offset].get(key) for key in ("cloud", "rgb", "hand_mask", "clean", "mask", "gripper")):
                failures.append("published_sample_paths_incomplete:" + str(offset))
            selected.update(frames[offset].get(key) for key in ("cloud", "rgb", "hand_mask", "clean", "mask", "gripper") if frames[offset].get(key))
        for relative in selected:
            if relative in checksums:
                expected[str(viewer / relative)] = checksums[relative]["sha256"]
            elif row["batch"] == "1110":
                failures.append("missing_published_checksum:" + relative)
        if row["batch"] == "1110" and len(frames) != row["frames"]:
            failures.append("published_frame_manifest_incomplete")
        if row["batch"] == "1110" and any(not published.get(key) for key in ("clean_video", "gripper_video", "comparison_video")):
            failures.append("published_video_manifest_incomplete")
        for filename, checksum in expected.items():
            path = Path(filename)
            if not path.is_file() or sha256(path) != checksum:
                failures.append(filename)
        results.append(dict(episode=row["episode"], checked_files=len(expected), failures=failures,
                            portable_media_sampled=row["batch"] == "1110",
                            status="passed" if expected and not failures else "failed"))
    return dict(status="passed" if all(result["status"] == "passed" for result in results) else "failed",
                scope="Full-byte SHA256 of all recorded geometry/baseline/optimized stage artifacts for every episode. For all new 1110 portable outputs, additionally verify published metadata, three videos and first/middle/final cloud/image/mask samples against mandatory publication checksums. Historical 1109 media have no portable checksum manifest and retain their existing full-decode and point-validation receipts; they are not included in the portable-media SHA sample. No repeated point-level or video decode validation.",
                episodes=results, checked_files=sum(result["checked_files"] for result in results))


def report_markdown(value):
    totals = value["totals"]
    lines = ["# 53 条 lemon 数据审计汇总", "", f"状态：**{value['status']}**。精确库存为 53 条、8,314 帧；当前已验证 {totals['validated_episodes']} 条、{totals['validated_frames']:,} 帧，未完成 {totals['in_progress_episodes']} 条，失败 {totals['failed_episodes']} 条。", "",
             "本报告聚合既有逐帧/逐点验证收据，不重复 GPU 推理或完整视频解码。完成要求包含两套轨迹 verification、两个有效 metric targets、同帧 head RGB 与受信 HDF5 完全一致、mask/视频审计、头相机点云验证及发布身份绑定。", "",
             "1110 仅统计本地逐集发布结果；远端预处理中的间歇哈希/读取异常及初次失败收据单独保留，不计入最终完成数量。", "",
             f"已验证片段质量标记：marker 无效 {totals['marker_invalid_frames']} 帧；raw pose 无效 {totals['raw_invalid_frames']} 帧；优化拒绝 {totals['rejected_optimization_blocks']} 个区块。拒绝区块保留原值，不计作优化成功。", "",
             f"nn_v5 双目支持：{totals['stereo_valid_observations']:,}/{totals['stereo_joint_frames']:,} 个关节帧有有效观测；其余含模型/时间推断。已有手尺寸标定使用先验，且整个拟合包含离线时间上下文；这些检查不证明物理精度。", "",
             "原版 DINOSAM + LaMa 的阴影、模糊填补、手表残留和物体边界侵蚀仍是质量限制。可视化夹爪是原版合成符号，不是实际机器人几何。", "",
             f"最终 SHA 抽检：{value['final_sha']['status']}。完整性最终 gate 仅在精确 53 条/8,314 帧均通过且最终 SHA 抽检通过后成立。", "",
             "| 片段 | 状态 | 帧数 | marker 无效 | 优化拒绝区块 | 双目支持 |", "|---|---|---:|---:|---:|---:|"]
    for row in value["episodes"]:
        support = row["stereo"]["support_fraction"]
        lines.append(f"| {row['episode']} | {row['status']} | {row['frames']} | {len(row['marker_invalid_frames'])} | {row['rejected_optimization_blocks']} | {support:.1%} |" if support is not None else f"| {row['episode']} | {row['status']} | {row['frames']} | — | — | — |")
    if value["inventory_errors"]:
        lines.extend(["", "库存/索引错误：" + "; ".join(value["inventory_errors"])])
    processing_issues = [(row["episode"], row["processing_issue"]) for row in value["episodes"]
                         if row.get("processing_issue", {}).get("status") in ("failed", "deferred_phase_review")]
    if processing_issues:
        lines.extend(["", "## 保留的处理异常", ""])
        lines.extend(f"- `{episode}` ({issue['status']}): {issue.get('reason', issue.get('error', 'See retained logs and receipts'))}"
                     for episode, issue in processing_issues)
    visual_issues = [(row["episode"], issue) for row in value["episodes"] for issue in row["visual_issues"]]
    if visual_issues:
        lines.extend(["", "## 已确认的视觉问题", ""])
        lines.extend(f"- `{episode}` frame {issue['frame']}: {issue.get('note_zh', issue['finding'])}" for episode, issue in visual_issues)
    return "\n".join(lines) + "\n"


def report_exit_code(value, report_only_status=False, required_episode=None):
    if value["inventory_errors"] or value["final_sha"]["status"] == "failed":
        return 1
    if required_episode is not None and not any(
            row["episode"] == required_episode and row["status"] == "validated" for row in value["episodes"]):
        return 1
    return 1 if value["status"] == "failed" and not report_only_status else 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--final-sha", action="store_true", help="Run full-byte checksum sampling only after all 53 receipt sets are valid")
    parser.add_argument("--report-only-status", action="store_true",
                        help="Keep episode failures in reports without failing report generation; inventory, checksum and script errors still fail")
    parser.add_argument("--require-episode-validated", help="Fail unless this exact episode passes every aggregation check")
    args = parser.parse_args()
    old_inventory = read(OLD / "intake/inventory.json")["episodes"]
    new_inventory = read(ROOT / "our_data/1110_lemon_processed/intake/inventory.json")["episodes"]
    inventory = [dict(item, batch="1109") for item in old_inventory] + [dict(item, batch="1110") for item in new_inventory]
    names = [item["episode"] for item in inventory]
    inventory_errors = []
    if len(old_inventory) != 10 or len(new_inventory) != 43 or len(set(names)) != 53 or sum(item["committed_frames"] for item in inventory) != 8314:
        inventory_errors.append("Inventory must be exactly 10 old + 43 new distinct episodes and 8314 frames")
    index_rows = read(VIEWER / "index.json").get("episodes", [])
    if len(index_rows) != 53 or {row["episode"] for row in index_rows} != set(names):
        inventory_errors.append("Published index does not contain the exact 53 inventory names")
    index = {row["episode"]: row for row in index_rows}
    old_hashes = {item["path"].split("/")[0]: item["sha256"] for item in read(OLD / "intake/remote_checksums.json")["files"] if item["path"].endswith("/episode.hdf5")}
    new_hashes = {name: item["sha256"] for name, item in read(ROOT / "our_data/1110_lemon_processed/intake/ready_manifest.json")["episodes"].items()}
    hashes = dict(old_hashes, **new_hashes)
    old_products = {row["episode"]: row for row in read(COMBINED / "viewer_manifest_1109.json")["episodes"]}
    rows = [check_episode(item, hashes[item["episode"]], index, old_products,
                          read(COMBINED / "gripper_validation_1109.json"), read(OLD / "review_publication.json")) for item in inventory]
    valid = [row for row in rows if row["status"] == "validated"]
    totals = dict(expected_episodes=53, expected_frames=8314, validated_episodes=len(valid),
                  validated_frames=sum(row["frames"] for row in valid),
                  in_progress_episodes=sum(row["status"] == "in_progress" for row in rows),
                  failed_episodes=sum(row["status"] == "failed" for row in rows),
                  marker_invalid_frames=sum(len(row["marker_invalid_frames"]) for row in valid),
                  raw_invalid_frames=sum(len(row["raw_invalid_frames"]) for row in valid),
                  rejected_optimization_blocks=sum(row["rejected_optimization_blocks"] for row in valid),
                  stereo_valid_observations=sum(row["stereo"]["valid_observations"] for row in valid),
                  stereo_joint_frames=sum(row["stereo"]["total_joint_frames"] for row in valid))
    gate = len(valid) == 53 and totals["validated_frames"] == 8314 and not inventory_errors
    final_sha = final_sha_check(rows) if args.final_sha and gate else dict(status="not_run" if not args.final_sha else "blocked_incomplete_receipts")
    status = "failed" if inventory_errors or totals["failed_episodes"] or final_sha["status"] == "failed" else ("complete_with_quality_flags" if gate and final_sha["status"] == "passed" else ("receipts_complete_pending_final_sha" if gate else "in_progress"))
    value = dict(generated_utc=datetime.now(timezone.utc).isoformat(), status=status,
                 exact_inventory_names=names, inventory_errors=inventory_errors, totals=totals,
                 final_sha=final_sha, all_53_final_gate_passed=gate and final_sha["status"] == "passed",
                 interpretation="Validation checks artifact integrity and provenance. Rejected optimization blocks, invalid marker poses and visual inpainting defects remain explicit quality flags; this is not physical-accuracy validation.", episodes=rows)
    write(COMBINED / "final_validation.json", value)
    (COMBINED / "quality_report.md").write_text(report_markdown(value))
    notes = {row["episode"]: dict(severity="review",
             notes=[issue.get("note_zh", issue["finding"]) for issue in row["visual_issues"]],
             frames=sorted({issue["frame"] for issue in row["visual_issues"]}))
             for row in rows if row["visual_issues"]}
    write(VIEWER / "quality_notes.json", dict(episodes=notes))
    print(json.dumps(dict(status=status, totals=totals, inventory_errors=inventory_errors, failed=[dict(episode=row["episode"], unmet=row["unmet_checks"]) for row in rows if row["status"] == "failed"]), indent=2))
    return report_exit_code(value, args.report_only_status, args.require_episode_validated)


if __name__ == "__main__":
    raise SystemExit(main())
