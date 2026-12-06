#!/usr/bin/env python3
"""Run the repository's EgoForce hand-pose model on ZED left-camera frames.

Each input frame is an RGB image stored in ``episode_*/frames/*.npz``.  EgoForce
returns metric 3D joints for the left/right hand slots; this script saves both
the raw and Kalman-filtered outputs, derives a wrist/palm rigid pose, records the
ZED depth at the predicted wrist as a sensor cross-check, and writes a skeleton
overlay video for visual inspection.

Run with ``preours/.egoforce_env/bin/python`` because the model and CUDA runtime
are installed in that environment.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("EGOFORCE_EAGER", "1")

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
PREOURS = ROOT / "preours"
VENDOR = PREOURS / "vendor" / "EgoForce"
sys.path[:0] = [str(VENDOR), str(VENDOR / "demo"), str(VENDOR / "thirdparty" / "mmdetection"), str(VENDOR / "thirdparty" / "datapipes")]
sys.path.insert(0, str(PREOURS / "hand_benchmark"))

import torch  # noqa: E402

from egoforce_runtime_patches import apply_runtime_patches  # noqa: E402

apply_runtime_patches()
from camera_models import PinholeCameraModel  # noqa: E402
from inference import Inference  # noqa: E402


# EgoForce emits the MediaPipe/MANO 21-point order. HumanEgo uses this MPS order.
MP_TO_MPS = [4, 8, 12, 16, 20, 0, 2, 3, 5, 6, 7, 9, 10, 11, 13, 14, 15, 17, 18, 19]
POSE_EDGES = [(5, 6), (6, 7), (7, 0), (5, 8), (8, 9), (9, 10), (10, 1),
              (8, 11), (11, 12), (12, 13), (13, 2), (11, 14), (14, 15), (15, 16),
              (16, 3), (14, 17), (5, 17), (17, 18), (18, 19), (19, 4)]
SIDES = ("left", "right")


def canonical(points: np.ndarray) -> np.ndarray:
    """Convert EgoForce's 21 points to HumanEgo's MPS order."""
    points = np.asarray(points)
    out = np.full_like(points, np.nan)
    out[..., :20, :] = points[..., MP_TO_MPS, :]
    out[..., 20, :] = points[..., [0, 5, 9], :].mean(axis=-2)
    return out


def _pose_from_mps(xyz: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return wrist and palm 4x4 frames from MPS 3D points."""
    nan_pose = np.full((4, 4), np.nan, dtype=np.float32)
    if not np.isfinite(xyz[[5, 8, 11, 17]]).all():
        return nan_pose, nan_pose.copy()
    wrist, index_mcp, middle_mcp, pinky_mcp = (xyz[i].astype(np.float64) for i in (5, 8, 11, 17))
    x = index_mcp - pinky_mcp
    y = middle_mcp - wrist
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
    wrist_pose[:3, :3] = rot
    wrist_pose[:3, 3] = wrist.astype(np.float32)
    palm_pose = wrist_pose.copy()
    palm_pose[:3, 3] = ((wrist + index_mcp + middle_mcp + pinky_mcp) / 4.0).astype(np.float32)
    return wrist_pose, palm_pose


def _sample_depth(depth: np.ndarray, u: float, v: float) -> float:
    x, y = int(round(float(u))), int(round(float(v)))
    if x < 0 or y < 0 or y >= depth.shape[0] or x >= depth.shape[1]:
        return float("nan")
    p = depth[max(0, y - 2):min(depth.shape[0], y + 3), max(0, x - 2):min(depth.shape[1], x + 3)]
    p = p[np.isfinite(p) & (p > 0.05) & (p < 10.0)]
    return float(np.median(p)) if p.size else float("nan")


def _project(xyz: np.ndarray, k: np.ndarray) -> np.ndarray:
    with np.errstate(divide="ignore", invalid="ignore"):
        uv = xyz[..., :2] / xyz[..., 2:3]
    uv = uv * np.asarray([k[0, 0], k[1, 1]]) + np.asarray([k[0, 2], k[1, 2]])
    uv[~np.isfinite(uv)] = np.nan
    return uv


def _overlay(rgb: np.ndarray, xyz: np.ndarray, present: np.ndarray, k: np.ndarray, idx: int, fps: float) -> np.ndarray:
    image = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    uv = _project(xyz, k)
    for h, side in enumerate(SIDES):
        if not present[h]:
            continue
        colour = (40, 220, 40) if side == "left" else (40, 120, 255)
        for a, b in POSE_EDGES:
            if np.isfinite(uv[h, [a, b]]).all():
                p, q = tuple(np.round(uv[h, a]).astype(int)), tuple(np.round(uv[h, b]).astype(int))
                cv2.line(image, p, q, colour, 2, cv2.LINE_AA)
        for u, v in uv[h]:
            if np.isfinite([u, v]).all():
                cv2.circle(image, (int(round(u)), int(round(v))), 3, (255, 255, 255), -1, cv2.LINE_AA)
        wrist_z = xyz[h, 5, 2]
        label = f"{side}  wrist Z={wrist_z:.3f} m" if np.isfinite(wrist_z) else side
        valid_uv = uv[h][np.isfinite(uv[h]).all(axis=1)]
        x0, y0 = valid_uv.min(axis=0).astype(int) if len(valid_uv) else (10, 30)
        cv2.putText(image, label, (max(5, int(x0)), max(20, int(y0) - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, colour, 2, cv2.LINE_AA)
    cv2.putText(image, f"ZED left | frame {idx:06d} | {fps:g} FPS", (10, 27), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 230, 255), 2, cv2.LINE_AA)
    return image


def _camera_from_metadata(metadata: dict[str, Any]) -> tuple[np.ndarray, float]:
    zed = metadata["cameras"]["zed"]
    k = np.asarray(zed["left"]["K"], dtype=np.float64)
    return k, float(zed["left"]["image_size"][0]), float(zed["left"]["image_size"][1])


def process_episode(ep: Path, fps: float) -> dict[str, Any]:
    metadata = json.loads((ep / "metadata.json").read_text())
    k, width, height = _camera_from_metadata(metadata)
    frame_paths = sorted((ep / "frames").glob("*.npz"))
    n = len(frame_paths)
    raw = np.full((n, 2, 21, 3), np.nan, dtype=np.float32)
    smooth = np.full_like(raw, np.nan)
    present = np.zeros((n, 2), dtype=bool)
    visible_arm = np.zeros((n, 2), dtype=bool)
    wrist_pose_raw = np.full((n, 2, 4, 4), np.nan, dtype=np.float32)
    palm_pose_raw = np.full_like(wrist_pose_raw, np.nan)
    wrist_pose_smooth = np.full_like(wrist_pose_raw, np.nan)
    palm_pose_smooth = np.full_like(wrist_pose_raw, np.nan)
    wrist_depth_sensor = np.full((n, 2), np.nan, dtype=np.float32)
    durations = np.zeros(n, dtype=np.float32)
    log_path = ep / "egoforce_inference.log"
    writer = None
    engine = Inference()
    engine.set_camera_model(PinholeCameraModel((k[0, 0], k[1, 1]), (k[0, 2], k[1, 2]), int(width), int(height)))
    engine.set_kalman_filter_frequency(float(fps))
    engine.reset_runtime_state()
    try:
        with log_path.open("w") as log:
            for i, frame_path in enumerate(frame_paths):
                data = np.load(frame_path)
                rgb = np.asarray(data["zed_left_rgb"])
                if writer is None:
                    writer = cv2.VideoWriter(str(ep / "hand_pose_egoforce_zed_left.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), fps, (rgb.shape[1], rgb.shape[0]))
                    if not writer.isOpened():
                        raise RuntimeError(f"Unable to create overlay video in {ep}")
                start = time.monotonic()
                with contextlib.redirect_stdout(log), torch.inference_mode():
                    result = engine.run_outputs(rgb, engine.device)
                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                durations[i] = time.monotonic() - start
                present[i] = np.asarray(result["visible_hand"], dtype=bool)
                visible_arm[i] = np.asarray(result.get("visible_arm", [False, False]), dtype=bool)
                raw_pred = canonical(np.asarray(result["raw_j3d"], dtype=np.float32))
                smooth_pred = canonical(np.asarray(result["pred_j3d"], dtype=np.float32))
                raw_pred[~present[i]] = np.nan
                smooth_pred[~present[i]] = np.nan
                raw[i], smooth[i] = raw_pred, smooth_pred
                for h in range(2):
                    if not present[i, h]:
                        continue
                    wrist_pose_raw[i, h], palm_pose_raw[i, h] = _pose_from_mps(raw[i, h])
                    wrist_pose_smooth[i, h], palm_pose_smooth[i, h] = _pose_from_mps(smooth[i, h])
                    uv = _project(smooth[i, h:h + 1], k)[0]
                    wrist_depth_sensor[i, h] = _sample_depth(np.asarray(data["zed_depth_m"], dtype=np.float32), *uv[5])
                writer.write(_overlay(rgb, smooth[i], present[i], k, i, fps))
                if i % 25 == 0:
                    print(f"{ep.name}: {i}/{n} hand slots={present[:i + 1].sum(axis=0).tolist()}", flush=True)
    finally:
        if writer is not None:
            writer.release()
        del engine
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    timestamps = []
    jsonl = ep / "frames.jsonl"
    if jsonl.exists():
        timestamps = [int(json.loads(line).get("zed", {}).get("host_unix_ns", 0)) for line in jsonl.read_text().splitlines() if line.strip()]
    if len(timestamps) != n:
        timestamps = [0] * n
    out_path = ep / "hand_pose_egoforce.npz"
    np.savez_compressed(
        out_path,
        frame_index=np.arange(n, dtype=np.int32),
        timestamp_unix_ns=np.asarray(timestamps, dtype=np.int64),
        keypoints_camera_raw_m=raw,
        keypoints_camera_smoothed_m=smooth,
        wrist_pose_camera_raw=wrist_pose_raw,
        palm_pose_camera_raw=palm_pose_raw,
        wrist_pose_camera_smoothed=wrist_pose_smooth,
        palm_pose_camera_smoothed=palm_pose_smooth,
        output_present=present,
        visible_arm=visible_arm,
        wrist_depth_sensor_m=wrist_depth_sensor,
        inference_s=durations,
        camera_name=np.asarray("zed_left"),
        coordinate_system=np.asarray("ZED optical frame: X right, Y down, Z forward; metres"),
        joint_order=np.asarray("HumanEgo MPS 21: thumb/index/middle/ring/pinky tips, wrist, finger joints, palm center"),
    )
    summary = {
        "method": "EgoForce released HALO + official detector",
        "episode": ep.name,
        "camera": "ZED left",
        "frames": n,
        "fps": fps,
        "output": out_path.name,
        "overlay_video": "hand_pose_egoforce_zed_left.mp4",
        "joint_order": "HumanEgo MPS 21; palm center is derived from wrist/index MCP/middle MCP",
        "coordinates": "ZED optical frame, X right, Y down, Z forward, metres",
        "raw_and_smoothed": "keypoints_camera_raw_m and keypoints_camera_smoothed_m; smoothed is EgoForce's built-in Kalman output",
        "left_hand_frames": int(present[:, 0].sum()),
        "right_hand_frames": int(present[:, 1].sum()),
        "mean_inference_s": float(np.mean(durations)) if n else None,
        "median_inference_s": float(np.median(durations[1:])) if n > 1 else None,
        "wrist_depth_crosscheck_valid": int(np.isfinite(wrist_depth_sensor).sum()),
        "inference_log": log_path.name,
    }
    (ep / "hand_pose_egoforce_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n")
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
        print(f"Processing {ep.name} with EgoForce on ZED left ...", flush=True)
        summaries.append(process_episode(ep, args.fps))
    (args.data_root / "hand_pose_egoforce_run_summary.json").write_text(json.dumps(summaries, ensure_ascii=False, indent=2) + "\n")
    print(f"Wrote {len(summaries)} episode summaries under {args.data_root}")


if __name__ == "__main__":
    main()
