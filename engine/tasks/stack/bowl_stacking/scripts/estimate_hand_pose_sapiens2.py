#!/usr/bin/env python3
"""Estimate independent 2D hand points using official Sapiens2-1B.

Runs the upstream 308-keypoint estimator and extracts anatomical hand channels.
Only cached WiLoR detector boxes are reused; WiLoR keypoints are never inputs.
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

ROOT = Path(__file__).resolve().parents[1]
UPSTREAM = ROOT / 'preours/vendor/sapiens2'
CHECKPOINT = ROOT / 'preours/hand_benchmark/models/sapiens2/sapiens2_1b_pose.safetensors'
CONFIG = UPSTREAM / 'sapiens/pose/configs/keypoints308/shutterstock_goliath_3po/sapiens2_1b_keypoints308_shutterstock_goliath_3po-1024x768.py'
POSE_META = UPSTREAM / 'sapiens/pose/configs/_base_/keypoints308.py'
CHECKPOINT_SHA = '2dab7014a17e99e460c18817325a71dd7a81ce48d87027f01c2ee7d7b3af969f'
os.environ.setdefault('OMP_NUM_THREADS', '4')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '4')
os.environ.setdefault('SAPIENS_CHECKPOINT_ROOT', str(CHECKPOINT.parent))
sys.path.insert(0, str(UPSTREAM))
import cv2
import numpy as np
import torch

# Sociopticon hand channels run fingertip -> finger base, then wrist.
# Keep the documented names in metadata rather than assuming COCO channel IDs.
RIGHT_NAMES = ['right_wrist'] + [
    f'right_{finger}{suffix}'
    for finger in ('thumb', 'forefinger', 'middle_finger', 'ring_finger', 'pinky_finger')
    for suffix in ('_third_joint', '2', '3', '4')
]
STANDARD_NAMES = ['wrist'] + [
    f'{finger}_{joint}' for finger in ('thumb', 'index', 'middle', 'ring', 'pinky')
    for joint in (('cmc', 'mcp', 'ip', 'tip') if finger == 'thumb' else ('mcp', 'pip', 'dip', 'tip'))
]
EDGES = [(0, 1), (0, 5), (0, 9), (0, 13), (0, 17)] + [
    (s+j, s+j+1) for s in (1, 5, 9, 13, 17) for j in range(3)
]


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(8*1024*1024), b''):
            h.update(chunk)
    return h.hexdigest()


def load_runtime(hand='right'):
    from sapiens.pose.models import init_model
    from sapiens.pose.datasets import parse_pose_metainfo, UDPHeatmap
    from safetensors.torch import load_file
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA required for Sapiens2-1B')
    actual_sha = digest(CHECKPOINT)
    if actual_sha != CHECKPOINT_SHA:
        raise ValueError(f'Unexpected checkpoint SHA256: {actual_sha}')
    model = init_model(str(CONFIG), checkpoint=None, device='cpu')
    state = load_file(str(CHECKPOINT), device='cpu')
    model.load_state_dict(state, strict=True)
    del state
    # Detach the preprocessor before casting so ImageNet constants never round to BF16.
    preprocessor = model.data_preprocessor
    del model.data_preprocessor
    model.to(device='cuda', dtype=torch.bfloat16).eval()
    model.data_preprocessor = preprocessor.to(device='cuda', dtype=torch.float32)
    assert len(model.backbone.blocks) == 40
    assert all(p.dtype == torch.bfloat16 for p in model.parameters())
    info = parse_pose_metainfo(dict(from_file=str(POSE_META)))
    codec_cfg = dict(model.cfg.codec)
    assert codec_cfg.pop('type') == 'UDPHeatmap'
    codec = UDPHeatmap(**codec_cfg)
    source_info = runpy.run_path(str(POSE_META))['dataset_info']['keypoint_info']
    names_to_idx = {v['name']: int(k) for k, v in source_info.items()}
    hand_names = [name.replace('right_', f'{hand}_', 1) for name in RIGHT_NAMES]
    right_ids = np.array([names_to_idx[name] for name in hand_names], np.int32)
    assert len(info['flip_indices']) == 308
    assert len(set(right_ids)) == 21
    meta = dict(
        method=f'Sapiens2-1B official 308-keypoint model; {hand}-hand subset',
        upstream_repo='https://github.com/facebookresearch/sapiens2',
        upstream_commit=subprocess.check_output(['git','-C',str(UPSTREAM),'rev-parse','HEAD'], text=True).strip(),
        checkpoint_url='https://huggingface.co/facebook/sapiens2-pose-1b',
        checkpoint_revision='f5fed8b97b99698d5eea1d14ff0855d0b4c3f000',
        checkpoint_sha256=actual_sha, config_sha256=digest(CONFIG),
        config_path=str(CONFIG), parameter_count=sum(p.numel() for p in model.parameters()),
        precision='bfloat16 network weights/inference; float32 image normalization and decoding',
        input_hw=[1024,768], heatmap_hw=[256,192], backbone=dict(embed_dim=1536,depth=40,num_heads=24,patch_size=16),
        network_input='RGB with ImageNet mean/std; upstream pipeline receives BGR and converts to RGB',
        preprocessing='Official PoseGetBBoxCenterScale(padding=1.25), PoseTopdownAffine(use_udp=True), ImagePreprocessor',
        decoding='Official UDPHeatmap including DARK UDP refinement and inverse crop transform',
        flip_test=True, torch_compile=False, temporal_smoothing=False,
        source_joint_indices=right_ids.tolist(), source_joint_names=hand_names,
        joint_names=STANDARD_NAMES, side=hand, camera_name='zed_left',
        score_note='Raw heatmap peak score; not calibrated probability or visibility',
        pose_scope_note='Whole-body top-down model evaluated on egocentric hand-only images; out-of-domain test',
        torch_version=torch.__version__, python_version=sys.version, gpu=torch.cuda.get_device_name(0),
    )
    print(json.dumps(meta, indent=2), flush=True)
    return model, codec, info, right_ids, meta


def bbox_for(roi, detector_box, image_shape, expansion):
    h,w = image_shape[:2]
    if roi == 'full':
        return np.array([0, 0, w-1, h-1], np.float32)
    box = np.asarray(detector_box, np.float32)
    if not np.isfinite(box).all() or (box[2:] <= box[:2]).any():
        raise ValueError('Missing or invalid cached right-hand detection box')
    center = (box[:2] + box[2:])/2
    half = (box[2:] - box[:2])/2*(3.0 if roi == 'context' else expansion)
    return np.r_[np.maximum(center-half, [0,0]), np.minimum(center+half, [w-1,h-1])].astype(np.float32)


def predict(runtime, bgr, bbox):
    model, codec, info, right_ids, _ = runtime
    data = model.pipeline(dict(img=bgr, bbox=bbox[None], bbox_score=np.ones(1, np.float32)))
    data = model.data_preprocessor(data)
    x = data['inputs'].to(torch.bfloat16)
    with torch.inference_mode():
        out = model(x)
        flipped = model(x.flip(-1)).flip(-1)[:, info['flip_indices']]
        heatmaps = ((out.float() + flipped.float())/2).cpu().numpy()[0]
    if not np.isfinite(heatmaps).all():
        raise ValueError('Non-finite heatmaps')
    # Keep all native channels for auditing left/right assignment and index mapping.
    points, scores = codec.decode(heatmaps)
    meta = data['data_samples']['meta']
    points = points / meta['input_size'] * meta['bbox_scale'] + meta['bbox_center'] - .5*meta['bbox_scale']
    actual_box = np.r_[meta['bbox_center'][0]-.5*meta['bbox_scale'][0], meta['bbox_center'][0]+.5*meta['bbox_scale'][0]]
    all_points=points[0].astype(np.float32); all_scores=scores[0].astype(np.float32)
    return all_points[right_ids], all_scores[right_ids], actual_box.astype(np.float32), all_points, all_scores


def overlay(bgr, uv, score, threshold, title):
    canvas = bgr.copy()
    for a,b in EDGES:
        if not np.isfinite(uv[[a,b]]).all(): continue
        reliable = bool(min(score[a],score[b]) >= threshold)
        color = (120,220,80) if reliable else (90,90,180)
        cv2.line(canvas, tuple(np.rint(uv[a]).astype(int)), tuple(np.rint(uv[b]).astype(int)), color, 2, cv2.LINE_AA)
    for i,p in enumerate(uv):
        if not np.isfinite(p).all(): continue
        color = (0,200,255) if i==4 else (255,190,30) if i==8 else (245,245,245)
        cv2.circle(canvas,tuple(np.rint(p).astype(int)),4,color,-1,cv2.LINE_AA)
    cv2.rectangle(canvas,(0,0),(canvas.shape[1],64),(20,25,30),-1)
    cv2.putText(canvas,title,(12,26),cv2.FONT_HERSHEY_SIMPLEX,.65,(245,245,245),2,cv2.LINE_AA)
    cv2.putText(canvas,f'thumb {score[4]:.3f} | index {score[8]:.3f} | valid {int((score>=threshold).sum())}/21',(12,52),cv2.FONT_HERSHEY_SIMPLEX,.60,(240,230,170),1,cv2.LINE_AA)
    return canvas


def process_episode(ep, runtime, args):
    with np.load(ep/'hand_pose_wilor_official.npz', allow_pickle=False) as z:
        source={k:z[k].copy() for k in ('frame_index','timestamp_unix_ns','zed_image_timestamp_ns','camera_matrix','hand_bbox')}
    records=[json.loads(line) for line in (ep/'frames.jsonl').read_text().splitlines() if line.strip()]
    if len(source['frame_index']) != len(records): raise ValueError('Frame count mismatch')
    ids=list(range(len(records))) if not args.sample_indices else [int(x) for x in args.sample_indices.split(',')]
    rois=['full','hand'] if args.roi=='both' else [args.roi]
    hand = runtime[-1]['side']
    side = 0 if hand == 'left' else 1
    summaries=[]
    for roi in rois:
        uv=[]; scores=[]; input_boxes=[]; actual_boxes=[]; durations=[]; native_uv=[]; native_scores=[]
        for count,i in enumerate(ids):
            record=records[i]
            if int(record['index']) != int(source['frame_index'][i]): raise ValueError('Frame index mismatch')
            if int(record['zed']['image_timestamp_ns']) != int(source['zed_image_timestamp_ns'][i]): raise ValueError('Manifest timestamp mismatch')
            frame_path=ep/record['file']
            with np.load(frame_path,allow_pickle=False) as f:
                rgb=f['zed_left_rgb']
                if 'zed_image_timestamp_ns' in f and int(f['zed_image_timestamp_ns'])!=int(source['zed_image_timestamp_ns'][i]): raise ValueError('Frame timestamp mismatch')
            bgr=np.ascontiguousarray(rgb[:,:,::-1])
            box=bbox_for(roi, source['hand_bbox'][i,side], bgr.shape, args.expansion)
            t=time.monotonic()
            p,s,a,all_p,all_s=predict(runtime,bgr,box)
            elapsed=time.monotonic()-t
            uv.append(p);scores.append(s);input_boxes.append(box);actual_boxes.append(a);durations.append(elapsed);native_uv.append(all_p);native_scores.append(all_s)
            if args.sample_indices:
                smoke_dir=ROOT/'new_data/hand_2d_benchmark/sapiens2_roi_smoke';smoke_dir.mkdir(parents=True,exist_ok=True)
                cv2.imwrite(str(smoke_dir/f'{ep.name}_{i:04d}_{roi}.jpg'),overlay(bgr,p,s,args.threshold,f'Sapiens2-1B | {roi} ROI | frame {i}'))
            if count%20==0 or count==len(ids)-1: print(ep.name,roi,count+1,'/',len(ids),'sec',round(elapsed,3),'tip scores',s[[4,8]].tolist(),flush=True)
        uv=np.asarray(uv);scores=np.asarray(scores)
        h,w=rgb.shape[:2]
        valid=(scores>=args.threshold)&np.isfinite(scores)&np.isfinite(uv).all(axis=-1)&(uv[...,0]>=0)&(uv[...,0]<=w-1)&(uv[...,1]>=0)&(uv[...,1]<=h-1)
        correspondence = np.ones(len(ids), bool)
        correspondence_inliers = np.zeros(len(ids), np.int32)
        bbox_point_valid = np.ones(valid.shape, bool)
        if args.validate_hand_bbox:
            # Use independent native left channels; a geometric gate only rejects
            # a channel set on a different visible hand.  WiLoR keypoints are not inputs.
            for row, i in enumerate(ids):
                detection_box = source['hand_bbox'][i, side]
                if not np.isfinite(detection_box).all() or (detection_box[2:] <= detection_box[:2]).any():
                    correspondence[row] = False
                    bbox_point_valid[row] = False
                    continue
                center = .5 * (detection_box[:2] + detection_box[2:])
                half = (detection_box[2:] - detection_box[:2]) * args.correspondence_expansion / 2
                inside = ((uv[row] >= center-half) & (uv[row] <= center+half)).all(axis=1)
                bbox_point_valid[row] = inside
                correspondence_inliers[row] = int((inside & valid[row]).sum())
                # At least four independently confident landmarks must agree with
                # the selected hand box, with at least half of confident landmarks.
                confident_count = int(valid[row].sum())
                correspondence[row] = correspondence_inliers[row] >= max(4, int(np.ceil(confident_count*.5)))
            valid &= bbox_point_valid & correspondence[:, None]
        meta=dict(runtime[-1],roi_strategy=roi,hand_box_expansion=(None if roi == 'full' else 3.0 if roi == 'context' else args.expansion),upstream_extra_padding=1.25,score_threshold=args.threshold,
                  reused_input=('Frame identity/intrinsics from cached WiLoR output; full-image ROI; no WiLoR keypoints used' if roi == 'full' else f'Cached WiLoR detector {hand}-hand bbox only; no WiLoR keypoints used'),episode=ep.name,image_hw=[h,w],
                  hand_bbox_validation=bool(args.validate_hand_bbox), correspondence_expansion=args.correspondence_expansion,
                  hand_bbox_validation_note='Only rejects mismatched native channels; no coordinate replacement or handedness channel swapping',
                  smoke_run=bool(args.sample_indices))
        suffix=f'_smoke_{roi}' if args.sample_indices else ''
        stem='hand_pose_sapiens2'+suffix
        payload={k:source[k][ids] for k in ('frame_index','timestamp_unix_ns','zed_image_timestamp_ns')}
        payload.update(keypoints_2d_px=uv,keypoint_scores=scores,keypoint_valid=valid,camera_matrix=source['camera_matrix'],hand=np.array(hand),camera_name=np.array('zed_left'),metadata_json=np.array(json.dumps(meta)),bbox_used_px=np.asarray(input_boxes),affine_crop_bbox_px=np.asarray(actual_boxes),inference_s=np.asarray(durations,np.float32),source_joint_indices=np.asarray(runtime[3]),fullbody_keypoints_2d_px=np.asarray(native_uv),fullbody_keypoint_scores=np.asarray(native_scores),hand_bbox_correspondence_valid=correspondence,hand_bbox_correspondence_inlier_count=correspondence_inliers,hand_bbox_point_valid=bbox_point_valid)
        np.savez_compressed(ep/f'{stem}.npz',**payload)
        summary=dict(metadata=meta,frames=len(ids),output=str(ep/f'{stem}.npz'),tip_valid_frames=int(valid[:,[4,8]].all(axis=1).sum()),
                     thumb_score_median=float(np.median(scores[:,4])),index_score_median=float(np.median(scores[:,8])),mean_inference_s=float(np.mean(durations)))
        (ep/f'{stem}_summary.json').write_text(json.dumps(summary,indent=2)+'\n')
        print(json.dumps(summary),flush=True);summaries.append(summary)
    return summaries


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data-root',type=Path,default=ROOT/'new_data')
    p.add_argument('--episode',help='Episode directory name; default all')
    p.add_argument('--roi',choices=('full','hand','context','both'),default='full')
    p.add_argument('--expansion',type=float,default=1.5)
    p.add_argument('--threshold',type=float,default=.3)
    p.add_argument('--sample-indices',help='Comma separated indices, e.g. 0,31,70; writes separate smoke files')
    p.add_argument('--hand', choices=('left','right'), default='right', help='Anatomical native-channel subset; old default right')
    p.add_argument('--validate-hand-bbox', action=argparse.BooleanOptionalAction, default=None,
                   help='Reject native points inconsistent with selected detector bbox; enabled by default for left hand')
    p.add_argument('--correspondence-expansion',type=float,default=2.,help='Detector-box expansion for independent native-channel validation')
    args=p.parse_args()
    if args.validate_hand_bbox is None: args.validate_hand_bbox = args.hand == 'left'
    if args.correspondence_expansion <= 0: p.error('--correspondence-expansion must be positive')
    if args.roi=='both' and not args.sample_indices:p.error('--roi both is reserved for smoke runs')
    episodes=[args.data_root/args.episode] if args.episode else sorted(args.data_root.glob('episode_*'))
    episodes=[ep for ep in episodes if (ep/'hand_pose_wilor_official.npz').is_file()]
    if not episodes:raise ValueError('No episodes found')
    runtime=load_runtime(args.hand);summaries=[]
    for ep in episodes:summaries.extend(process_episode(ep,runtime,args))
    path=args.data_root/('hand_pose_sapiens2_smoke_summary.json' if args.sample_indices else 'hand_pose_sapiens2_summary.json')
    path.write_text(json.dumps(summaries,indent=2)+'\n')

if __name__=='__main__':main()
