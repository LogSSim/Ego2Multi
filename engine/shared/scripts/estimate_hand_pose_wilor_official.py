#!/usr/bin/env python3
"""Run the complete upstream WiLoR model on newly captured ZED-left episodes.

Uses all 32 transformer blocks in FP32, without compilation or layer skipping.
The checkpoint is shared with WiLoR-mini; this is the upstream implementation,
not a separately trained larger checkpoint. No temporal smoothing is applied.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
UPSTREAM = ROOT / "preours/vendor/WiLoR"
BENCHMARK = ROOT / "preours/hand_benchmark"
os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")
os.environ.setdefault("YOLO_CONFIG_DIR", str(BENCHMARK / "yolo_config"))
os.environ.setdefault("PYOPENGL_PLATFORM", "egl")

import cv2
import numpy as np
import torch

# Reuse the existing anatomical ordering and pose definitions, not its model.
from estimate_hand_pose_wilor import (
    canonical, _load_camera, _midpoint_pose_from_mps, _pose_from_mps,
    _project, _sample_depth, POSE_EDGES,
)


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def load_model():
    sys.path.insert(0, str(UPSTREAM))
    from ultralytics import YOLO
    from wilor.models import load_wilor
    from wilor.datasets.vitdet_dataset import ViTDetDataset
    from wilor.utils import recursive_to
    from wilor.utils.renderer import cam_crop_to_full

    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = UPSTREAM / "pretrained_models/wilor_final.ckpt"
    config = UPSTREAM / "pretrained_models/model_config.yaml"
    original_cwd = Path.cwd()
    try:
        # Upstream rewrites MANO paths relative to its repository.
        os.chdir(UPSTREAM)
        model, cfg = load_wilor(str(checkpoint), str(config))
    finally:
        os.chdir(original_cwd)
    model = model.float().to(device).eval()
    model.backbone.skip_blocks = False
    assert len(model.backbone.blocks) == 32
    assert all(p.dtype == torch.float32 for p in model.parameters())
    detector_path = UPSTREAM / "pretrained_models/detector.pt"
    detector = YOLO(str(detector_path)).to(device)
    metadata = {
        "method": "WiLoR official upstream, full 32 blocks, FP32",
        "upstream_repo": "https://github.com/rolpotamias/WiLoR",
        "upstream_commit": subprocess.check_output(
            ["git", "-C", str(UPSTREAM), "rev-parse", "HEAD"], text=True).strip(),
        "model_checkpoint": str(checkpoint.resolve()),
        "model_checkpoint_sha256": digest(checkpoint),
        "detector_checkpoint_sha256": digest(detector_path),
        "config_sha256": digest(config),
        "checkpoint_note": "Same checkpoint as local WiLoR-mini, not a larger separately trained model",
        "backbone": {"name": "ViT-H/16", "embed_dim": 1280, "depth": 32, "num_heads": 16},
        "total_parameter_count": sum(p.numel() for p in model.parameters()),
        "backbone_parameter_count": sum(p.numel() for p in model.backbone.parameters()),
        "regression_parameter_count": sum(p.numel() for module in (model.backbone, model.refine_net)
                                          for p in module.parameters()),
        "precision": "float32", "allow_tf32": False, "skip_blocks": False,
        "torch_compile": False, "temporal_smoothing": False,
        "network_focal_length": float(cfg.EXTRA.FOCAL_LENGTH),
        "crop_rescale_factor": 2.0, "device": str(device),
        "torch_version": torch.__version__,
        "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        "mano_parameters": "Canonical right-hand MANO rotation matrices; left 3D points/vertices are x-mirrored",
        "coordinates": "ZED left optical frame: X right, Y down, Z forward; metres",
        "depth_note": "Monocular model scale; ZED depth is a diagnostic only, not used to fit the prediction",
        "joint_order": "HumanEgo MPS 21; palm center derived from wrist/index MCP/middle MCP",
    }
    print(json.dumps(metadata, indent=2), flush=True)
    return model, cfg, detector, device, ViTDetDataset, recursive_to, cam_crop_to_full, metadata


class VideoWriter:
    def __init__(self, path: Path, fps: float, width: int, height: int):
        binary = shutil.which("ffmpeg") or str(ROOT / "preours/.env/bin/ffmpeg")
        if not Path(binary).is_file():
            raise RuntimeError("ffmpeg is required for browser-compatible H.264 output")
        self.proc = subprocess.Popen([
            binary, "-hide_banner", "-loglevel", "error", "-y", "-f", "rawvideo",
            "-pixel_format", "bgr24", "-video_size", f"{width}x{height}",
            "-framerate", str(fps), "-i", "pipe:0", "-an", "-c:v", "libx264",
            "-threads", "4", "-preset", "fast", "-crf", "19", "-pix_fmt", "yuv420p",
            "-movflags", "+faststart", str(path),
        ], stdin=subprocess.PIPE)

    def write(self, image):
        self.proc.stdin.write(np.ascontiguousarray(image).tobytes())

    def close(self):
        self.proc.stdin.close()
        if self.proc.wait() != 0:
            raise RuntimeError("ffmpeg failed to encode the overlay")


class ActiveHandTracker:
    """Associate actual detector boxes, without trusting their handedness class.

    The seed/association region is an explicit scene prior.  No box is propagated
    into a frame with no accepted detection, and no image/3D point is synthesized.
    """

    def __init__(self, width, height, region=(0., 0., .8, .6)):
        self.scale = np.array([width, height, width, height], np.float32)
        self.region = np.asarray(region, np.float32) * self.scale
        self.previous = None
        self.missing = 0

    def select(self, detections):
        candidates = []
        for detection in detections:
            box = detection["bbox"]
            center = .5 * (box[:2] + box[2:])
            if (box[2:] <= box[:2]).any() or not np.isfinite(box).all():
                continue
            if not ((center >= self.region[:2]).all() and (center <= self.region[2:]).all()):
                continue
            candidates.append(detection)
        provenance = {"candidate_count": len(detections), "region_candidate_count": len(candidates),
                      "missing_frames_before": self.missing, "selection": "missing"}
        accepted = []
        for detection in candidates:
            box = detection["bbox"]
            center = .5 * (box[:2] + box[2:])
            if self.previous is None or self.missing > 7:
                # The active hand enters at the top of this scene; score is only
                # a tie-breaker and never interpreted as a handedness confidence.
                score = float(center[1] / self.scale[1]) - .15 * detection["score"]
                accepted.append((score, detection, "seed" if self.previous is None else "reacquired", 0.))
                continue
            previous_center = .5 * (self.previous[:2] + self.previous[2:])
            previous_wh = self.previous[2:] - self.previous[:2]
            diagonal = float(np.linalg.norm(previous_wh))
            distance = float(np.linalg.norm(center - previous_center))
            limit = max(diagonal * .8, float(np.linalg.norm(self.scale[:2])) * .08)
            limit *= 1. + min(self.missing, 7) * .15
            area_ratio = float(np.prod(box[2:] - box[:2]) / np.prod(previous_wh))
            if distance > limit or not .16 <= area_ratio <= 6.25:
                continue
            intersection = np.maximum(0., np.minimum(box[2:], self.previous[2:]) - np.maximum(box[:2], self.previous[:2]))
            intersection_area = float(np.prod(intersection))
            union = float(np.prod(box[2:] - box[:2]) + np.prod(previous_wh) - intersection_area)
            iou = intersection_area / union
            score = distance / limit + .35 * (1. - iou) - .15 * detection["score"]
            accepted.append((score, detection, "associated", distance))
        provenance["gated_candidate_count"] = len(accepted)
        if not accepted:
            self.missing += 1
            return None, provenance
        _, selected, reason, distance = min(accepted, key=lambda item: item[0])
        self.previous = selected["bbox"].copy()
        self.missing = 0
        provenance.update(selection=reason, original_detected_class=selected["side"],
                          detector_score=selected["score"], bbox=selected["bbox"].tolist(),
                          association_distance_px=distance)
        return selected, provenance


def overlay(bgr, xyz, present, K, index):
    image = bgr.copy()
    uv = _project(xyz, K)
    for side in np.flatnonzero(present):
        if not np.isfinite(uv[side]).all() or not (xyz[side, :, 2] > 0).all():
            continue
        pts = np.round(uv[side]).astype(int)
        colour = (70, 220, 100) if side == 0 else (80, 180, 255)
        for a, b in POSE_EDGES:
            cv2.line(image, tuple(pts[a]), tuple(pts[b]), colour, 2, cv2.LINE_AA)
        for p in pts[:20]:
            cv2.circle(image, tuple(p), 3, (245, 245, 245), -1, cv2.LINE_AA)
        name = "right" if side else "left"
        cv2.putText(image, f"{name} wrist Z {xyz[side, 5, 2]:.3f} m",
                    (max(5, pts[:, 0].min()), max(70, pts[:, 1].min() - 10)),
                    cv2.FONT_HERSHEY_SIMPLEX, .6, colour, 2, cv2.LINE_AA)
    cv2.rectangle(image, (0, 0), (image.shape[1], 42), (20, 24, 30), -1)
    cv2.putText(image, f"WiLoR official | full 32 blocks | FP32 | ZED left | frame {index:06d}",
                (12, 28), cv2.FONT_HERSHEY_SIMPLEX, .7, (230, 230, 230), 2, cv2.LINE_AA)
    return image


def process_episode(ep, runtime, conf, limit, hand="both", active_region=(0., 0., .8, .6), write_overlay=True):
    model, cfg, detector, device, Dataset, recursive_to, cam_crop_to_full, model_meta = runtime
    meta, K, width, height = _load_camera(ep)
    if not np.isclose(K[0, 0], K[1, 1]):
        raise ValueError("This upstream camera conversion requires square-pixel ZED intrinsics")
    records = [json.loads(line) for line in (ep / "frames.jsonl").read_text().splitlines() if line.strip()]
    frame_paths = sorted((ep / "frames").glob("*.npz"))
    if len(records) != len(frame_paths):
        raise ValueError(f"Frame manifest length mismatch in {ep}")
    for record, path in zip(records, frame_paths):
        if (ep / record["file"]).resolve() != path.resolve():
            raise ValueError(f"Frame manifest ordering mismatch: {path}")
    if limit is not None:
        frame_paths, records = frame_paths[:limit], records[:limit]
    n = len(frame_paths)
    if not n:
        raise ValueError(f"No frames in {ep}")
    fps = float(meta["settings"]["fps"])
    # A partial smoke run is stored separately from the complete result.
    stem = "hand_pose_wilor_official" + ("_preview" if limit is not None else "")
    xyz = np.full((n, 2, 21, 3), np.nan, np.float32)
    vertices = np.full((n, 2, 778, 3), np.nan, np.float32)
    present = np.zeros((n, 2), bool)
    boxes = np.full((n, 2, 4), np.nan, np.float32)
    confidence = np.full((n, 2), np.nan, np.float32)
    translations = np.full((n, 2, 3), np.nan, np.float32)
    weak_cams = np.full_like(translations, np.nan)
    wrist = np.full((n, 2, 4, 4), np.nan, np.float32)
    palm, midpoint = np.full_like(wrist, np.nan), np.full_like(wrist, np.nan)
    global_orient = np.full((n, 2, 1, 3, 3), np.nan, np.float32)
    hand_pose = np.full((n, 2, 15, 3, 3), np.nan, np.float32)
    betas = np.full((n, 2, 10), np.nan, np.float32)
    depth_sensor = np.full((n, 2), np.nan, np.float32)
    durations = np.full(n, np.nan, np.float32)
    original_detected_class = np.full((n, 2), -1, np.int8)
    selection_provenance = []
    all_detections = []
    tracker = ActiveHandTracker(width, height, active_region) if hand != "both" else None
    block_calls = []
    hooks = [block.register_forward_hook(lambda _m, _args, _out, i=i: block_calls.append(i))
             for i, block in enumerate(model.backbone.blocks)]
    blocks_verified = False
    writer = VideoWriter(ep / f"{stem}_zed_left.mp4", fps, width, height) if write_overlay else None
    start_episode = time.monotonic()
    try:
        with torch.inference_mode():
            for i, frame_path in enumerate(frame_paths):
                with np.load(frame_path) as data:
                    rgb = data["zed_left_rgb"]
                    bgr = rgb[:, :, ::-1].copy()
                    depth = data["zed_depth_m"]
                assert rgb.shape == (height, width, 3)
                tic = time.monotonic()
                result = detector(bgr, conf=conf, verbose=False, half=False)[0]
                candidates = {}
                detections = []
                for det in result.boxes:
                    side = int(det.cls.item())
                    score = float(det.conf.item())
                    if side not in (0, 1):
                        continue
                    box = det.xyxy.cpu().numpy().reshape(-1)[:4]
                    detections.append(dict(side=side, score=score, bbox=box))
                    if side not in candidates or candidates[side][0] < score:
                        candidates[side] = (score, box)
                all_detections.append([{**d, "bbox": d["bbox"].tolist()} for d in detections])
                if tracker is not None:
                    selected, provenance = tracker.select(detections)
                    forced_side = 0 if hand == "left" else 1
                    candidates = {} if selected is None else {forced_side: (selected["score"], selected["bbox"])}
                    if selected is not None:
                        original_detected_class[i, forced_side] = selected["side"]
                    selection_provenance.append(provenance)
                else:
                    for side in candidates:
                        original_detected_class[i, side] = side
                    selection_provenance.append(dict(selection="highest_confidence_per_detected_class"))
                if candidates:
                    sides = sorted(candidates)
                    bbox = np.stack([candidates[s][1] for s in sides]).astype(np.float32)
                    dataset = Dataset(cfg, bgr, bbox, np.asarray(sides, np.float32),
                                      rescale_factor=2.0, fp16=False)
                    batch = torch.utils.data.default_collate([dataset[j] for j in range(len(dataset))])
                    batch = recursive_to(batch, device)
                    out = model(batch)
                    if not blocks_verified:
                        assert block_calls == list(range(32)), f"Unexpected blocks: {block_calls}"
                        blocks_verified = True
                        for hook in hooks:
                            hook.remove()
                    multiplier = 2 * batch["right"] - 1
                    cam = out["pred_cam"].clone()
                    cam[:, 1] *= multiplier
                    full_cam = cam_crop_to_full(cam, batch["box_center"].float(),
                                                batch["box_size"].float(), batch["img_size"].float(),
                                                torch.tensor(float(K[0, 0]), device=device))
                    # Upstream uses image centre; convert to calibrated principal point.
                    full_cam[:, 0] += (width / 2 - K[0, 2]) * full_cam[:, 2] / K[0, 0]
                    full_cam[:, 1] += (height / 2 - K[1, 2]) * full_cam[:, 2] / K[1, 1]
                    for j, side in enumerate(sides):
                        local_points = out["pred_keypoints_3d"][j].cpu().numpy().copy()
                        local_vertices = out["pred_vertices"][j].cpu().numpy().copy()
                        local_points[:, 0] *= float(multiplier[j])
                        local_vertices[:, 0] *= float(multiplier[j])
                        t = full_cam[j].cpu().numpy()
                        xyz[i, side] = canonical(local_points + t)
                        vertices[i, side] = local_vertices + t
                        translations[i, side] = t
                        weak_cams[i, side] = out["pred_cam"][j].cpu().numpy()
                        boxes[i, side], confidence[i, side] = candidates[side][1], candidates[side][0]
                        for key, dest in (("global_orient", global_orient), ("hand_pose", hand_pose), ("betas", betas)):
                            dest[i, side] = out["pred_mano_params"][key][j].cpu().numpy()
                        points = xyz[i, side]
                        wrist[i, side], palm[i, side] = _pose_from_mps(points)
                        midpoint[i, side] = _midpoint_pose_from_mps(points)
                        if np.isfinite(midpoint[i, side, :3]).all():
                            midpoint[i, side, 3] = [0, 0, 0, 1]
                        depth_sensor[i, side] = _sample_depth(depth, *_project(points, K)[5])
                        present[i, side] = True
                if device.type == "cuda":
                    torch.cuda.synchronize()
                durations[i] = time.monotonic() - tic
                if writer is not None:
                    writer.write(overlay(bgr, xyz[i], present[i], K, records[i]["index"]))
                if i == 0 or (i + 1) % 25 == 0 or i + 1 == n:
                    print(f"{ep.name}: {i + 1}/{n}, left/right {present.sum(0).tolist()}, "
                          f"{time.monotonic() - start_episode:.1f}s elapsed", flush=True)
    finally:
        for hook in hooks:
            hook.remove()
        if writer is not None:
            writer.close()
    np.savez_compressed(
        ep / f"{stem}.npz", frame_index=np.asarray([r["index"] for r in records], np.int32),
        timestamp_unix_ns=np.asarray([r["zed"]["host_unix_ns"] for r in records], np.int64),
        zed_image_timestamp_ns=np.asarray([r["zed"]["image_timestamp_ns"] for r in records], np.int64),
        keypoints_camera_m=xyz, keypoints_projection_px=_project(xyz, K).astype(np.float32),
        vertices_camera_m=vertices, mano_faces=np.asarray(model.mano.faces, np.int32),
        output_present=present, hand_bbox=boxes, detection_confidence=confidence,
        pred_cam_t_full=translations, pred_cam_weak=weak_cams,
        wrist_pose_camera=wrist, palm_pose_camera=palm, midpoint_pose_camera=midpoint,
        mano_global_orient=global_orient, mano_hand_pose=hand_pose, mano_betas=betas,
        wrist_depth_sensor_m=depth_sensor, inference_s=durations, camera_matrix=K,
        camera_name=np.asarray("zed_left"), coordinate_system=np.asarray(model_meta["coordinates"]),
        joint_order=np.asarray(model_meta["joint_order"]),
        inference_hand=np.asarray(hand), operation_hand=np.asarray(hand if hand != "both" else "right"),
        original_detected_class=original_detected_class,
        selection_provenance_json=np.asarray([json.dumps(p) for p in selection_provenance]),
        all_detector_outputs_json=np.asarray([json.dumps(d) for d in all_detections]),
    )
    summary = dict(model_meta, episode=ep.name, frames=n, full_episode=limit is None,
                   output=f"{stem}.npz", overlay_video=f"{stem}_zed_left.mp4" if write_overlay else None,
                   output_frames_left_right=present.sum(0).tolist(), confidence_threshold=conf,
                   backbone_executed_blocks_verified=block_calls if blocks_verified else [],
                   playback_fps=fps, timestamp_source="ZED host reception; exposure timestamp stored separately",
                   median_inference_s=float(np.median(durations)), total_processing_s=time.monotonic() - start_episode,
                   metric_camera_focal_length=float(K[0, 0]), camera_matrix=K.tolist(),
                   midpoint_pose="Thumb/index tip midpoint; X thumb MCP to index MCP; orthogonalized wrist-to-MCP-midpoint Y; Z=X cross Y")
    summary.update(inference_hand=hand, operation_hand=hand if hand != "both" else "right",
                   hand_selection=("Highest confidence per detector class" if hand == "both" else
                                   "Single temporal bbox track, detector handedness ignored; forced anatomical crop side"),
                   active_region_normalized=(None if hand == "both" else list(active_region)),
                   selection_provenance_counts={key: sum(p["selection"] == key for p in selection_provenance)
                                                for key in sorted({p["selection"] for p in selection_provenance})},
                   original_detected_class_counts={str(side): int((original_detected_class == side).sum()) for side in (0, 1)})
    (ep / f"{stem}_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=ROOT / "new_data")
    parser.add_argument("--episode", help="Process just this episode directory name")
    parser.add_argument("--conf", type=float, default=.3)
    parser.add_argument("--limit", type=int, help="Smoke-run frame count; uses separate _preview filenames")
    parser.add_argument("--hand", choices=("both", "left", "right"), default="both",
                        help="Force one anatomical hand using temporal detection association; default preserves per-class detection")
    parser.add_argument("--active-region", default="0,0,0.8,0.6",
                        help="Normalized x0,y0,x1,y1 gate for forced-hand detections; default excludes this scene's bottom-right resting hand")
    args = parser.parse_args()
    region = tuple(float(x) for x in args.active_region.split(","))
    if len(region) != 4 or not (0 <= region[0] < region[2] <= 1 and 0 <= region[1] < region[3] <= 1):
        parser.error("--active-region must be normalized x0,y0,x1,y1")
    if args.limit is not None and args.limit <= 0:
        parser.error("--limit must be positive")
    episodes = [args.data_root / args.episode] if args.episode else sorted(args.data_root.glob("episode_*"))
    if not episodes:
        parser.error("No episode directories found")
    runtime = load_model()
    summaries = [process_episode(ep, runtime, args.conf, args.limit, args.hand, region) for ep in episodes]
    name = "hand_pose_wilor_official_run_summary" + ("_preview" if args.limit is not None else "")
    (args.data_root / f"{name}.json").write_text(json.dumps(summaries, indent=2) + "\n")
    print(f"Completed {sum(s['frames'] for s in summaries)} frames in {len(summaries)} episodes.", flush=True)


if __name__ == "__main__":
    main()
