#!/usr/bin/env python3
"""Evaluate public ViTPose++-H WholeBody 2D predictions on ZED left RGB.

This is a WholeBody checkpoint, not an unavailable hand-finetuned checkpoint.
Hand detections are reused solely for cropping and validity gating. Existing
WiLoR joint positions never enter this model or alter its predictions.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import runpy
import subprocess
import sys
import time

os.environ.setdefault("OMP_NUM_THREADS", "4")
ROOT = Path(__file__).resolve().parents[1]
VENDOR = ROOT / "preours/vendor/easy_ViTPose"
MODEL_DIR = ROOT / "preours/hand_benchmark/models/vitpose_2d"
sys.path.insert(0, str(VENDOR / "easy_ViTPose"))
import cv2
import numpy as np
import torch
from vit_models.model import ViTPose
from configs.ViTPose_wholebody import model_huge
from vit_utils.post_processing import get_affine_transform
from vit_utils.top_down_eval import keypoints_from_heatmaps

CHECKPOINT_URL = "https://huggingface.co/JunkyByte/easy_ViTPose/resolve/main/torch/wholebody/vitpose-h-wholebody.pth"
CHECKPOINT_SHA = "dbed01fd5bb221610bf26434ec63426025f76eaca46f6177db71c9771a43316c"
JOINT_NAMES = ["wrist"] + [f"{finger}_{joint}" for finger in ("thumb", "index", "middle", "ring", "pinky") for joint in ("mcp", "pip", "dip", "tip")]
JOINT_NAMES[1:5] = ["thumb_cmc", "thumb_mcp", "thumb_ip", "thumb_tip"]
EDGES = [(0, 1), (0, 5), (0, 9), (0, 13), (0, 17)] + [(i, i + 1) for start in (1, 5, 9, 13, 17) for i in range(start, start + 3)]


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def load_model(checkpoint, device):
    actual_sha = sha256(checkpoint)
    if actual_sha != CHECKPOINT_SHA:
        raise ValueError(f"Checkpoint integrity mismatch: {actual_sha}")
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    model = ViTPose(model_huge)
    checkpoint_data = torch.load(checkpoint, map_location="cpu", weights_only=True)
    state = checkpoint_data.get("state_dict", checkpoint_data)
    model.load_state_dict(state, strict=True)
    del checkpoint_data, state
    model = model.float().eval().to(device)
    info = runpy.run_path(str(MODEL_DIR / "coco_wholebody.py"))["dataset_info"]
    by_name = {v["name"]: k for k, v in info["keypoint_info"].items()}
    flips = [by_name[v["swap"]] if v["swap"] else k for k, v in info["keypoint_info"].items()]
    assert len(flips) == 133 and flips[112] == 91
    metadata = dict(
        method="ViTPose++-H WholeBody, FP32, 133-keypoint public checkpoint",
        limitation="WholeBody training, not the unreleased hand-finetuned InterHand2.6M checkpoint; ego hand-only views are out of the usual input distribution",
        checkpoint_url=CHECKPOINT_URL,
        checkpoint_sha256=actual_sha,
        checkpoint_provenance="easy_ViTPose publisher's split of official multi-task ViTPose++ WholeBody weights",
        implementation_repo="https://github.com/JunkyByte/easy_ViTPose",
        implementation_commit=subprocess.check_output(["git", "-C", str(VENDOR), "rev-parse", "HEAD"], text=True).strip(),
        upstream_inference_config="https://github.com/ViTAE-Transformer/ViTPose/blob/main/configs/wholebody/2d_kpt_sview_rgb_img/topdown_heatmap/coco-wholebody/ViTPose_huge_wholebody_256x192.py",
        upstream_config_sha256=sha256(MODEL_DIR / "ViTPose_huge_wholebody_256x192.py"),
        model_configuration=dict(model_huge, test_cfg=dict(flip_test=True, shift_heatmap=True, post_process="default", use_udp=False)),
        actual_test_configuration=dict(flip_test=True, shift_heatmap=True, post_process="default", use_udp=False),
        preprocessing="RGB; affine warp 192x256 preserving aspect ratio, 1.25 bbox padding, zero border; ImageNet mean/std; upstream WholeBody default quarter-pixel decode",
        source_2d="Independently predicted by ViTPose. WiLoR is used only for hand bounding boxes, camera calibration and frame identity",
        output_hand_branch="COCO-WholeBody anatomical right hand indices 112:133; no branch switching",
        score_semantics="Heatmap maximum; not a calibrated visibility probability",
        precision="float32", allow_tf32=False, temporal_smoothing=False,
        parameter_count=sum(p.numel() for p in model.parameters()),
        device=str(device), torch_version=torch.__version__,
        joint_names=JOINT_NAMES,
    )
    return model, np.array(flips), metadata


def make_crop(rgb, box):
    x1, y1, x2, y2 = np.asarray(box, np.float32)
    # Match the upstream mmpose API's inclusive xyxy -> xywh convention.
    width, height = x2-x1+1, y2-y1+1
    center = np.array([x1+width/2, y1+height/2], np.float32)
    if width > height * .75:
        height = width / .75
    else:
        width = height * .75
    size = np.array([width, height], np.float32) * 1.25
    affine = get_affine_transform(center, size / 200., 0, [192, 256])
    crop = cv2.warpAffine(rgb, affine, (192, 256), flags=cv2.INTER_LINEAR)
    normalized = (crop.astype(np.float32) / 255 - np.array([.485,.456,.406], np.float32)) / np.array([.229,.224,.225], np.float32)
    return normalized.transpose(2, 0, 1), center, size, affine


@torch.inference_mode()
def infer(model, flip_indices, rgb, box, device):
    inp, center, size, affine = make_crop(rgb, box)
    tensor = torch.from_numpy(inp.copy())[None].to(device)
    batch = torch.cat([tensor, tensor.flip(-1)])
    heatmaps = model(batch).cpu().numpy()
    flipped = heatmaps[1:2, flip_indices, :, ::-1].copy()
    # The HaMeR / upstream WholeBody configuration enables heatmap shift.
    flipped[:, :, :, 1:] = flipped[:, :, :, :-1].copy()
    hm = (heatmaps[0:1] + flipped) * .5
    points, scores = keypoints_from_heatmaps(hm, center[None], size[None], post_process="default", use_udp=False)
    return points[0], scores[0, :, 0], np.r_[center - size / 2, center + size / 2], affine


def visual(rgb, uv, scores, valid, hand_box, label):
    bgr = rgb[:, :, ::-1].copy()
    box = np.rint(hand_box).astype(int)
    cv2.rectangle(bgr, tuple(box[:2]), tuple(box[2:]), (170,170,170), 2)
    for a,b in EDGES:
        if np.isfinite(uv[[a,b]]).all():
            color = (75,220,120) if valid[[a,b]].all() else (70,70,230)
            cv2.line(bgr, tuple(np.rint(uv[a]).astype(int)), tuple(np.rint(uv[b]).astype(int)), color, 2, cv2.LINE_AA)
    for j,p in enumerate(uv):
        if np.isfinite(p).all():
            cv2.circle(bgr, tuple(np.rint(p).astype(int)), 4, (230,230,230) if valid[j] else (70,70,230), -1)
    cv2.rectangle(bgr,(0,0),(bgr.shape[1],58),(20,24,30),-1)
    cv2.putText(bgr, label, (12,23), cv2.FONT_HERSHEY_SIMPLEX,.65,(240,240,240),1,cv2.LINE_AA)
    cv2.putText(bgr, f"thumb score {scores[4]:.2f}, index {scores[8]:.2f}, valid {valid.sum()}/21; red = rejected", (12,46),cv2.FONT_HERSHEY_SIMPLEX,.6,(210,210,210),1,cv2.LINE_AA)
    return bgr


def process(ep, runtime, args):
    model, flips, model_meta = runtime
    with np.load(ep / "hand_pose_wilor_official.npz", allow_pickle=False) as src:
        source = {k:src[k] for k in ("frame_index", "timestamp_unix_ns", "zed_image_timestamp_ns", "hand_bbox", "camera_matrix")}
    records=[json.loads(s) for s in (ep/"frames.jsonl").read_text().splitlines() if s.strip()]
    indices = [int(i) for i in args.frames.split(",")] if args.frames else list(range(len(records)))
    n=len(indices)
    uv=np.full((n,21,2),np.nan,np.float32); scores=np.full((n,21),np.nan,np.float32)
    valid=np.zeros((n,21),bool); association_valid=np.zeros((n,21),bool)
    whole_uv=np.full((n,133,2),np.nan,np.float32); whole_scores=np.full((n,133),np.nan,np.float32)
    bboxes=np.full((n,4),np.nan,np.float32); crops=np.full((n,4),np.nan,np.float32); duration=np.zeros(n,np.float32)
    association=np.full((n,4),np.nan,np.float32)
    all_affine=np.full((n,2,3),np.nan,np.float32)
    thumb_dir = ROOT / "new_data/hand_2d_model_comparison/vitpose_samples"
    if args.frames:
        thumb_dir.mkdir(parents=True,exist_ok=True)
    for i,row in enumerate(indices):
        with np.load(ep / records[row]["file"]) as frame:
            rgb=frame["zed_left_rgb"]
        height,width=rgb.shape[:2]
        handbox=source["hand_bbox"][row,1]
        if args.roi == "full":
            box=np.array([0,0,width-1,height-1],np.float32)
        elif args.roi == "context":
            center=(handbox[:2]+handbox[2:])/2
            half=(handbox[2:]-handbox[:2])*1.5
            box=np.r_[np.maximum(center-half,0),np.minimum(center+half,[width-1,height-1])]
        else:
            box=handbox
        if not np.isfinite(box).all() or np.min(box[2:]-box[:2]) <= 1:
            continue
        tic=time.monotonic()
        pp,ss,actual_box,affine=infer(model,flips,rgb,box,args.device)
        duration[i]=time.monotonic()-tic
        whole_uv[i],whole_scores[i]=pp,ss
        uv[i],scores[i]=pp[112:133],ss[112:133]
        bboxes[i],crops[i],all_affine[i]=box,actual_box,affine
        # Public validity is shared across models. ROI association remains a diagnostic.
        margin=.25*(handbox[2:]-handbox[:2])
        low=np.maximum(handbox[:2]-margin,0); high=np.minimum(handbox[2:]+margin,[width-1,height-1])
        association[i]=np.r_[low,high]
        valid[i]=(scores[i]>=args.threshold) & np.isfinite(scores[i]) & np.isfinite(uv[i]).all(-1) & (uv[i]>=0).all(-1) & (uv[i]<=[width-1,height-1]).all(-1)
        association_valid[i]=valid[i] & (uv[i]>=low).all(-1) & (uv[i]<=high).all(-1)
        if args.frames:
            image=visual(rgb,uv[i],scores[i],valid[i],handbox,f"ViTPose++-H WholeBody | {args.roi} ROI | {ep.name[-6:]} frame {row}")
            cv2.imwrite(str(thumb_dir/f"{ep.name}_{args.roi}_{row:04d}.jpg"),image)
        if i%25==0 or i+1==n:
            print(f"{ep.name} {args.roi}: {i+1}/{n}, hand valid {valid[i].sum()}/21, thumb={scores[i,4]:.3f}, index={scores[i,8]:.3f}",flush=True)
    metadata=dict(model_meta, roi_strategy=args.roi, validity_threshold=args.threshold,
                  validity_rule="score >= threshold, finite, within image; same rule used for candidate model comparison",
                  association_valid_rule="diagnostic only: keypoint_valid AND within right-hand detector bbox expanded by 25% on each side (total width/height x1.5), clipped to image",
                  roi_note="full=entire image; hand=detected right-hand bbox; context=bbox expanded 3x and clipped; each is further padded 1.25 with aspect-ratio correction",
                  source_wilor_sha256=sha256(ep/"hand_pose_wilor_official.npz"),
                  episode=ep.name, frames=n)
    stem="hand_pose_vitpose2d" if not args.frames else f"hand_pose_vitpose2d_samples_{args.roi}"
    np.savez_compressed(ep/f"{stem}.npz", keypoints_2d_px=uv,keypoint_scores=scores,keypoint_valid=valid,association_valid=association_valid,
        wholebody_keypoints_2d_px=whole_uv,wholebody_keypoint_scores=whole_scores,
        frame_index=source["frame_index"][indices].astype(np.int64),timestamp_unix_ns=source["timestamp_unix_ns"][indices],
        zed_image_timestamp_ns=source["zed_image_timestamp_ns"][indices], camera_matrix=source["camera_matrix"],
        hand="right",camera_name="zed_left", bbox_used_px=bboxes,affine_roi_bounds_px=crops,affine_matrix=all_affine,
        hand_bbox_px=source["hand_bbox"][indices,1],association_bbox_px=association,inference_s=duration,metadata_json=json.dumps(metadata,ensure_ascii=False))
    summary=dict(metadata, valid_keypoint_count=int(valid.sum()),
        valid_thumb_index_frames=int(valid[:,[4,8]].all(-1).sum()),
        mean_right_hand_score=float(scores.mean()), mean_thumb_score=float(scores[:,4].mean()),mean_index_score=float(scores[:,8].mean()),
        mean_inference_seconds=float(duration.mean()))
    (ep/f"{stem}_summary.json").write_text(json.dumps(summary,indent=2,ensure_ascii=False)+"\n")
    return summary


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,default=ROOT/"new_data")
    p.add_argument("--checkpoint",type=Path,default=MODEL_DIR/"vitpose-h-wholebody.pth")
    p.add_argument("--episode",default=None)
    p.add_argument("--roi",choices=["full","hand","context"],default="context")
    p.add_argument("--frames",help="comma-separated row indices for smoke run saved separately")
    p.add_argument("--threshold",type=float,default=.3)
    p.add_argument("--device",default="cuda")
    args=p.parse_args()
    runtime=load_model(args.checkpoint,args.device)
    print(json.dumps(runtime[2],indent=2),flush=True)
    eps=[args.root/args.episode] if args.episode else sorted(args.root.glob("episode_*"))
    results=[process(ep,runtime,args) for ep in eps if (ep/"hand_pose_wilor_official.npz").is_file()]
    if not args.frames:
        (args.root/"hand_pose_vitpose2d_summary.json").write_text(json.dumps(results,indent=2)+"\n")


if __name__=="__main__":
    main()
