#!/usr/bin/env python3
"""Estimate 3D hand pose from the ZED left view with WiLoR-mini.

The input episodes contain rectified ZED RGB and depth in each frame NPZ.  This
script uses the existing WiLoR-mini detector/regressor and its local weights,
then converts the output into HumanEgo's MPS 21-point order and camera-frame
metric coordinates.  ZED depth is retained as a wrist-depth cross-check; WiLoR's
own metric 3D estimate is kept as the pose because individual depth samples can
land on the hand/background boundary.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
PREOURS = ROOT / "preours"
VENDOR = PREOURS / "vendor" / "WiLoR-mini"
MODEL_DIR = PREOURS / "hand_benchmark" / "models" / "WiLoR-mini"
import sys

sys.path.insert(0, str(VENDOR))
from wilor_mini.pipelines.wilor_hand_pose3d_estimation_pipeline import WiLorHandPose3dEstimationPipeline  # noqa: E402


MP_TO_MPS = [4, 8, 12, 16, 20, 0, 2, 3, 5, 6, 7, 9, 10, 11, 13, 14, 15, 17, 18, 19]
SIDES = ("left", "right")
POSE_EDGES = [(5, 6), (6, 7), (7, 0), (5, 8), (8, 9), (9, 10), (10, 1),
              (8, 11), (11, 12), (12, 13), (13, 2), (11, 14), (14, 15), (15, 16),
              (16, 3), (14, 17), (5, 17), (17, 18), (18, 19), (19, 4)]


def canonical(points: np.ndarray) -> np.ndarray:
    points = np.asarray(points, dtype=np.float32)
    out = np.full_like(points, np.nan)
    out[..., :20, :] = points[..., MP_TO_MPS, :]
    out[..., 20, :] = points[..., [0, 5, 9], :].mean(axis=-2)
    return out


def _pose_from_mps(xyz: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    nan_pose = np.full((4, 4), np.nan, dtype=np.float32)
    if not np.isfinite(xyz[[5, 8, 11, 17]]).all():
        return nan_pose, nan_pose.copy()
    wrist, index_mcp, middle_mcp, pinky_mcp = (xyz[i].astype(np.float64) for i in (5, 8, 11, 17))
    x, y = index_mcp - pinky_mcp, middle_mcp - wrist
    nx, ny = np.linalg.norm(x), np.linalg.norm(y)
    if nx < 1e-6 or ny < 1e-6:
        return nan_pose, nan_pose.copy()
    x /= nx
    y -= x * np.dot(x, y)
    ny = np.linalg.norm(y)
    if ny < 1e-6:
        return nan_pose, nan_pose.copy()
    y /= ny
    z = np.cross(x, y)
    nz = np.linalg.norm(z)
    if nz < 1e-6:
        return nan_pose, nan_pose.copy()
    z /= nz
    y = np.cross(z, x)
    rot = np.column_stack((x, y, z)).astype(np.float32)
    wrist_pose = np.eye(4, dtype=np.float32)
    wrist_pose[:3, :3], wrist_pose[:3, 3] = rot, wrist.astype(np.float32)
    palm_pose = wrist_pose.copy()
    palm_pose[:3, 3] = ((wrist + index_mcp + middle_mcp + pinky_mcp) / 4.0).astype(np.float32)
    return wrist_pose, palm_pose


def _midpoint_pose_from_mps(xyz: np.ndarray) -> np.ndarray:
    """HumanEgo virtual-gripper pose (thumb/index pinch midpoint)."""
    out = np.full((4, 4), np.nan, dtype=np.float32)
    ids = (0, 1, 5, 6, 8)  # thumb tip, index tip, wrist, thumb MCP, index MCP
    if not np.isfinite(xyz[list(ids)]).all():
        return out
    thumb_tip, index_tip, wrist, thumb_mcp, index_mcp = (xyz[i].astype(np.float64) for i in ids)
    x = index_mcp - thumb_mcp
    y = (thumb_mcp + index_mcp) * 0.5 - wrist
    nx = np.linalg.norm(x)
    if nx < 1e-6:
        return out
    x /= nx
    y -= x * np.dot(x, y)
    ny = np.linalg.norm(y)
    if ny < 1e-6:
        return out
    y /= ny
    z = np.cross(x, y)
    nz = np.linalg.norm(z)
    if nz < 1e-6:
        return out
    z /= nz
    y = np.cross(z, x)
    out[:3, :3] = np.column_stack((x, y, z)).astype(np.float32)
    out[:3, 3] = ((thumb_tip + index_tip) * 0.5).astype(np.float32)
    out[3, 3] = 1.0
    return out


def _sample_depth(depth: np.ndarray, u: float, v: float) -> float:
    x, y = int(round(float(u))), int(round(float(v)))
    if x < 0 or y < 0 or y >= depth.shape[0] or x >= depth.shape[1]:
        return float("nan")
    patch = depth[max(0, y - 2):min(depth.shape[0], y + 3), max(0, x - 2):min(depth.shape[1], x + 3)]
    valid = patch[np.isfinite(patch) & (patch > 0.05) & (patch < 10.0)]
    return float(np.median(valid)) if valid.size else float("nan")


def _project(xyz: np.ndarray, k: np.ndarray) -> np.ndarray:
    with np.errstate(divide="ignore", invalid="ignore"):
        uv = xyz[..., :2] / xyz[..., 2:3]
    uv = uv * np.asarray([k[0, 0], k[1, 1]]) + np.asarray([k[0, 2], k[1, 2]])
    uv[~np.isfinite(uv)] = np.nan
    return uv


def _overlay(rgb: np.ndarray, xyz: np.ndarray, present: np.ndarray, k: np.ndarray, idx: int) -> np.ndarray:
    image = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    uv = _project(xyz, k)
    for h, side in enumerate(SIDES):
        if not present[h]:
            continue
        colour = (40, 220, 40) if side == "left" else (40, 120, 255)
        for a, b in POSE_EDGES:
            if np.isfinite(uv[h, [a, b]]).all():
                cv2.line(image, tuple(np.round(uv[h, a]).astype(int)), tuple(np.round(uv[h, b]).astype(int)), colour, 2, cv2.LINE_AA)
        for u, v in uv[h]:
            if np.isfinite([u, v]).all():
                cv2.circle(image, (int(round(u)), int(round(v))), 3, (255, 255, 255), -1, cv2.LINE_AA)
        valid_uv = uv[h][np.isfinite(uv[h]).all(axis=1)]
        x0, y0 = valid_uv.min(axis=0).astype(int) if len(valid_uv) else (10, 30)
        cv2.putText(image, f"{side}  wrist Z={xyz[h, 5, 2]:.3f} m", (max(5, int(x0)), max(20, int(y0) - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, colour, 2, cv2.LINE_AA)
    cv2.putText(image, f"WiLoR-mini | ZED left | frame {idx:06d}", (10, 27), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 230, 255), 2, cv2.LINE_AA)
    return image


def _load_camera(ep: Path) -> tuple[dict[str, Any], np.ndarray, int, int]:
    metadata = json.loads((ep / "metadata.json").read_text())
    zed = metadata["cameras"]["zed"]
    k = np.asarray(zed["left"]["K"], dtype=np.float64)
    width, height = map(int, zed["left"]["image_size"])
    return metadata, k, width, height


def process_episode(ep: Path, fps: float) -> dict[str, Any]:
    metadata, k, width, height = _load_camera(ep)
    frame_paths = sorted((ep / "frames").glob("*.npz"))
    n = len(frame_paths)
    raw = np.full((n, 2, 21, 3), np.nan, dtype=np.float32)
    present = np.zeros((n, 2), dtype=bool)
    bbox = np.full((n, 2, 4), np.nan, dtype=np.float32)
    wrist_pose = np.full((n, 2, 4, 4), np.nan, dtype=np.float32)
    palm_pose = np.full_like(wrist_pose, np.nan)
    midpoint_pose = np.full_like(wrist_pose, np.nan)
    wrist_depth_sensor = np.full((n, 2), np.nan, dtype=np.float32)
    durations = np.zeros(n, dtype=np.float32)

    focal = float(k[0, 0] * 256.0 / max(width, height))
    pipe = WiLorHandPose3dEstimationPipeline(
        device=torch.device("cuda" if torch.cuda.is_available() else "cpu"),
        dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
        verbose=False,
        focal_length=focal,
        wilor_pretrained_dir=str(MODEL_DIR),
    )
    writer = None
    try:
        for i, frame_path in enumerate(frame_paths):
            data = np.load(frame_path)
            rgb = np.asarray(data["zed_left_rgb"])
            if writer is None:
                writer = cv2.VideoWriter(str(ep / "hand_pose_wilor_zed_left.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), fps, (rgb.shape[1], rgb.shape[0]))
                if not writer.isOpened():
                    raise RuntimeError(f"Unable to create overlay video in {ep}")
            image_bgr = rgb[:, :, ::-1].copy()
            start = time.monotonic()
            with torch.inference_mode():
                detections = pipe.predict(image_bgr)
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            durations[i] = time.monotonic() - start
            for det in detections:
                pred = det.get("wilor_preds")
                if pred is None:
                    continue
                h = int(float(det.get("is_right", 0.0)) >= 0.5)
                if present[i, h]:
                    continue
                t = np.asarray(pred["pred_cam_t_full"][0], dtype=np.float32).copy()
                # The WiLoR API assumes the image centre as principal point.
                t[0] += (width / 2.0 - k[0, 2]) * t[2] / k[0, 0]
                t[1] += (height / 2.0 - k[1, 2]) * t[2] / k[1, 1]
                points = canonical(np.asarray(pred["pred_keypoints_3d"][0], dtype=np.float32) + t)
                raw[i, h] = points
                present[i, h] = True
                bbox[i, h] = np.asarray(det.get("hand_bbox", [np.nan] * 4), dtype=np.float32)[:4]
                wrist_pose[i, h], palm_pose[i, h] = _pose_from_mps(points)
                midpoint_pose[i, h] = _midpoint_pose_from_mps(points)
                uv = _project(points[None], k)[0]
                wrist_depth_sensor[i, h] = _sample_depth(np.asarray(data["zed_depth_m"], dtype=np.float32), *uv[5])
            writer.write(_overlay(rgb, raw[i], present[i], k, i))
            if i % 25 == 0:
                print(f"{ep.name}: {i}/{n} outputs={present[:i + 1].sum(axis=0).tolist()}", flush=True)
    finally:
        if writer is not None:
            writer.release()

    timestamps = []
    jsonl = ep / "frames.jsonl"
    if jsonl.exists():
        timestamps = [int(json.loads(line).get("zed", {}).get("host_unix_ns", 0)) for line in jsonl.read_text().splitlines() if line.strip()]
    if len(timestamps) != n:
        timestamps = [0] * n
    out_path = ep / "hand_pose_wilor.npz"
    np.savez_compressed(
        out_path,
        frame_index=np.arange(n, dtype=np.int32),
        timestamp_unix_ns=np.asarray(timestamps, dtype=np.int64),
        keypoints_camera_m=raw,
        wrist_pose_camera=wrist_pose,
        palm_pose_camera=palm_pose,
        midpoint_pose_camera=midpoint_pose,
        output_present=present,
        hand_bbox=bbox,
        wrist_depth_sensor_m=wrist_depth_sensor,
        inference_s=durations,
        camera_name=np.asarray("zed_left"),
        coordinate_system=np.asarray("ZED optical frame: X right, Y down, Z forward; metres"),
        joint_order=np.asarray("HumanEgo MPS 21: thumb/index/middle/ring/pinky tips, wrist, finger joints, palm center"),
    )
    summary = {
        "method": "WiLoR-mini local pretrained model",
        "episode": ep.name,
        "camera": "ZED left",
        "frames": n,
        "fps": fps,
        "output": out_path.name,
        "overlay_video": "hand_pose_wilor_zed_left.mp4",
        "joint_order": "HumanEgo MPS 21; palm center derived from wrist/index MCP/middle MCP",
        "coordinates": "ZED optical frame, X right, Y down, Z forward, metres",
        "midpoint_pose": "HumanEgo virtual-gripper frame: origin is thumb/index tip midpoint; X thumb MCP to index MCP; Y wrist to MCP midpoint after orthogonalization; Z=X cross Y",
        "left_hand_frames": int(present[:, 0].sum()),
        "right_hand_frames": int(present[:, 1].sum()),
        "mean_inference_s": float(np.mean(durations)) if n else None,
        "median_inference_s": float(np.median(durations[1:])) if n > 1 else None,
        "wrist_depth_crosscheck_valid": int(np.isfinite(wrist_depth_sensor).sum()),
        "focal_length_input": focal,
        "weights_dir": str(MODEL_DIR),
    }
    (ep / "hand_pose_wilor_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=ROOT / "new_data")
    parser.add_argument("--episode", type=str, default=None)
    parser.add_argument("--fps", type=float, default=15.0)
    args = parser.parse_args()
    episodes = sorted(args.data_root.glob("episode_*"))
    if args.episode:
        episodes = [args.data_root / args.episode]
    if not episodes:
        raise SystemExit(f"No episode_* directories under {args.data_root}")
    summaries = []
    for ep in episodes:
        print(f"Processing {ep.name} with WiLoR-mini on ZED left ...", flush=True)
        summaries.append(process_episode(ep, args.fps))
    (args.data_root / "hand_pose_wilor_run_summary.json").write_text(json.dumps(summaries, ensure_ascii=False, indent=2) + "\n")
    print(f"Wrote {len(summaries)} episode summaries under {args.data_root}")


if __name__ == "__main__":
    main()
