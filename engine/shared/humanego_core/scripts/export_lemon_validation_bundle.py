#!/usr/bin/env python3
"""Publish a small, checksum-verified action bundle as episodes finish."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import fcntl
import hashlib
import json
from pathlib import Path
import time
import zipfile


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SOURCE = ROOT / "our_data/1110_lemon_combined/gripper_close085"
DEFAULT_INDEX = ROOT / "visualize/lemon_close085/output/index.json"
DEFAULT_OUTPUT = DEFAULT_INDEX.parent / "validation_data"
ACTION_FILES = (
    "baseline/actions_marker_raw.npz",
    "baseline/actions_marker_smoothed.npz",
    "optimized/actions_marker_optimized.npz",
)


def now():
    return datetime.now(timezone.utc).isoformat()


def digest(data):
    return hashlib.sha256(data).hexdigest()


def read(path):
    return json.loads(path.read_text())


def encode(value):
    return (json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n").encode()


def write(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_bytes(encode(value))
    temporary.replace(path)


def completed_rows(source, index):
    rows = []
    for row in index["episodes"]:
        if row.get("status") != "complete" or not row.get("viewer"):
            continue
        name = row["episode"]
        if Path(name).name != name or not name.startswith("episode_"):
            raise ValueError("Unsafe episode name")
        receipt_path = source / "episodes" / name / "completion.json"
        receipt_bytes = receipt_path.read_bytes()
        receipt = json.loads(receipt_bytes)
        if receipt.get("status") != "passed" or receipt.get("episode") != name:
            raise ValueError("Episode has no matching passed completion receipt: " + name)
        rows.append((row, receipt, receipt_bytes))
    return rows


def verified_assets(source, row, receipt):
    episode = source / "episodes" / row["episode"]
    assets = {}
    for folder in ("baseline", "optimized"):
        for path in sorted((episode / folder).iterdir()):
            if path.is_file() and path.suffix in (".npz", ".csv", ".json"):
                assets[path.relative_to(episode).as_posix()] = path
    for relative in ("gripper_media_validation.json", "gripper/head/gripper_geometry.npz"):
        assets[relative] = episode / relative
    if not all(relative in assets for relative in ACTION_FILES):
        raise ValueError("Missing action variant: " + row["episode"])
    result = {}
    for relative, path in assets.items():
        expected = receipt["artifacts_sha256"].get(str(path.resolve()))
        data = path.read_bytes()
        if expected is None or digest(data) != expected:
            raise ValueError("Artifact does not match completion receipt: " + str(path))
        result[relative] = data
    for relative in ("baseline/verification.json", "baseline/independent_validation.json",
                     "optimized/verification.json", "gripper_media_validation.json"):
        if json.loads(result[relative]).get("status") != "passed":
            raise ValueError("Independent verification failed: " + row["episode"] + " " + relative)
    metadata = json.loads(result["baseline/report.json"])["metadata"]
    geometry = [(path, expected) for path, expected in metadata["source_files_sha256"].items()
                if path.endswith("/geometry/geometry.npz")]
    if len(geometry) != 1:
        raise ValueError("Expected exactly one source geometry: " + row["episode"])
    path, expected = geometry[0]
    data = Path(path).read_bytes()
    if digest(data) != expected:
        raise ValueError("Source geometry changed: " + path)
    result["geometry/geometry.npz"] = data
    return result


def publish(source, index_path, output, *, close=.85, reopen=1., viewer_url="http://127.0.0.1:8915/"):
    if not 0 < close < reopen:
        raise ValueError("Require 0 < close < reopen")
    output.mkdir(parents=True, exist_ok=True)
    index = read(index_path)
    rows = completed_rows(source, index)
    excluded = [{key: row[key] for key in ('episode', 'status', 'error') if key in row}
                for row in index['episodes'] if row.get('status') != 'complete']
    review_path = index_path.parent / 'review_exclusions.json'
    review_bytes = review_path.read_bytes() if review_path.is_file() else None
    signature = digest(encode(dict(completed=[(row, digest(receipt_bytes)) for row, _, receipt_bytes in rows],
                                   excluded=excluded, review_sha256=digest(review_bytes) if review_bytes else None,
                                   close_threshold=close, reopen_threshold=reopen, viewer_url=viewer_url)))
    manifest_path = output / "manifest.json"
    archive_path = output / "actions_latest.zip"
    if manifest_path.is_file() and archive_path.is_file() and read(manifest_path).get("signature") == signature:
        return read(manifest_path)
    tag = f"{close:.2f}".replace(".", "")
    manifest = dict(version=f"lemon_close{tag}_validation_v1", generated_utc=now(), signature=signature,
                    ready=len(rows), expected=len(index["episodes"]), total_frames=0,
                    close_threshold=close, reopen_threshold=reopen,
                    coordinate_frame="desk_marker", controlled_frame="grasp_center_not_flange",
                    position_units="metres", grasp_encoding={"open": 0, "closed": 1, "invalid": -1},
                    episodes=[], excluded_episodes=excluded)
    checksums = []
    temporary = archive_path.with_suffix(".zip.tmp")
    with zipfile.ZipFile(temporary, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=1) as archive:
        def add(relative, data):
            archive.writestr(relative, data)
            checksums.append(digest(data) + "  " + relative)

        for row, receipt, receipt_bytes in rows:
            name = row["episode"]
            prefix = "episodes/" + name + "/"
            assets = verified_assets(source, row, receipt)
            threshold = json.loads(assets["baseline/report.json"])["metadata"].get("gripper_threshold", {})
            if threshold.get("close_ratio") != close or threshold.get("reopen_ratio") != reopen:
                raise ValueError("Action threshold does not match requested bundle: " + name)
            for relative, data in assets.items():
                add(prefix + relative, data)
            add(prefix + "completion.json", receipt_bytes)
            review = row.get("visual_review", {})
            manifest["episodes"].append(dict(episode=name, frames=row["frames"],
                viewer=viewer_url.rstrip("/") + "/" + row["viewer"],
                files=[prefix + relative for relative in assets],
                marker_invalid_frames=row.get("marker_invalid_frames", []),
                rejected_optimization_blocks=row.get("rejected_optimization_blocks", 0),
                visual_review=review, completed_utc=receipt["completed_utc"]))
            manifest["total_frames"] += row["frames"]
        add("manifest.json", encode(manifest))
        if review_bytes is not None:
            add('review_exclusions.json', review_bytes)
        readme = f"""柠檬动作验证数据 / Close {close:.2f}, reopen {reopen:.1f}

本包逐条收录已通过独立检查且已发布的结果；未完成或失败的条目不收录。
重新下载 actions_latest.zip 可获取新增结果，manifest.json 列出条目、帧数和质量标记。
excluded_episodes 单独列出未收录条目及其状态、原因，不代表这些条目已通过校验。

每条 episodes/<episode>/ 包含：
  baseline/actions_marker_raw.npz        原始位姿，采用 {close:.2f} 开合信号
  baseline/actions_marker_smoothed.npz   按新开合阶段重新平滑的动作
  optimized/actions_marker_optimized.npz 目标约束优化动作
  baseline/trajectory.npz               阶段、有效性、修复等逐帧信息
  baseline/gripper_threshold_signals.npz 新旧开合信号及测量值
  geometry/geometry.npz                 源 marker 几何，已与来源哈希核对
  gripper/head/gripper_geometry.npz      页面夹爪的几何和开合状态
  各种 CSV、校验记录、阈值变化对比及优化报告

坐标系为桌面 marker；平移单位米，旋转角单位弧度，受控点为抓握中心。
NPZ 使用 numpy.load(path, allow_pickle=False)；metadata_json 保存具体约定。
T_marker_grasp 为 (N,4,4)，frame_index、time_s 与每个动作逐行对应。
action 为 (N,10)：position_marker_m(3)、rotation_6d(6)、grasp_state(1)。
grasp_state: 0=打开，1=闭合，-1=无效；同时检查 action_valid/pose_valid/grasp_valid。
无效行和未接受的优化段保持原有标记；请结合 manifest.json 中的人工复查说明。

本包不包含体积较大的图片、视频和点云，可通过每条 viewer 链接查看。
SHA256SUMS 对应本包文件；completion.json 同时保留生产时全部产物的哈希，
其中也包含本包未收录的媒体路径。源记录和原版本未改写。
"""
        add("README.txt", readme.encode())
        archive.writestr("SHA256SUMS", "\n".join(checksums) + "\n")
    with zipfile.ZipFile(temporary) as archive:
        if archive.testzip() is not None:
            raise ValueError("Bundle CRC validation failed")
    temporary.replace(archive_path)
    write(manifest_path, manifest)
    write(output / "download.json", dict(status="ready", ready=len(rows), expected=manifest["expected"],
          total_frames=manifest["total_frames"], updated_utc=now(),
          archive=archive_path.name, bytes=archive_path.stat().st_size,
          sha256=digest(archive_path.read_bytes()), manifest=manifest_path.name))
    print(json.dumps(dict(status="published", ready=len(rows), bytes=archive_path.stat().st_size,
                          archive=str(archive_path)), ensure_ascii=False), flush=True)
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--index", type=Path, default=DEFAULT_INDEX)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--watch", action="store_true")
    parser.add_argument("--interval", type=float, default=15.)
    parser.add_argument("--close-threshold", type=float, default=.85)
    parser.add_argument("--reopen-threshold", type=float, default=1.)
    parser.add_argument("--viewer-url", default="http://127.0.0.1:8915/")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / "export.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        while True:
            try:
                result = publish(args.source, args.index, args.output, close=args.close_threshold,
                                 reopen=args.reopen_threshold, viewer_url=args.viewer_url)
                if not args.watch or result["ready"] == result["expected"]:
                    return
            except Exception as error:
                print(json.dumps(dict(status="export_failed", error=repr(error), updated_utc=now())), flush=True)
                if not args.watch:
                    raise
            time.sleep(args.interval)


if __name__ == "__main__":
    main()
