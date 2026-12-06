#!/usr/bin/env python3
"""Independent right-image Sapiens2 landmarks and conservative stereo observations.

Preserves cached left-image Sapiens2 points. Rectified left/right images use the
same full-image upstream crop so the right result is not conditioned on model
depth. The cached detection and the physically possible disparity interval are
used only to reject correspondences to another hand. Failed observations stay
NaN: this program performs no bone/temporal completion.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import time

import cv2
import numpy as np

from estimate_hand_pose_sapiens2 import ROOT, digest, load_runtime, predict, overlay


def json_write(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + '\n')


def image_in_bounds(uv, width, height):
    return np.isfinite(uv).all(-1) & (uv[..., 0] >= 0) & (uv[..., 0] <= width-1) & (uv[..., 1] >= 0) & (uv[..., 1] <= height-1)


def matching_quality(left_rgb, right_rgb, left_uv, right_uv, radius=7, shift=2):
    """ZNCC of small image patches; check, never move network landmarks.

    Small subpixel/model errors are tolerated by a local shift search. Neither
    a high heatmap score nor a high ZNCC proves anatomical-joint visibility.
    """
    left = cv2.cvtColor(left_rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
    right = cv2.cvtColor(right_rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
    n = len(left_uv)
    ncc = np.full(n, np.nan, np.float32)
    texture = np.full(n, np.nan, np.float32)
    best_offset = np.full((n, 2), np.nan, np.float32)
    size = 2*radius+1
    for j, (a,b) in enumerate(zip(left_uv, right_uv)):
        if not np.isfinite([a,b]).all():
            continue
        h,w=left.shape
        if min(a[0],a[1],b[0],b[1]) < radius+shift or a[0] >= w-radius-shift or b[0] >= w-radius-shift or a[1] >= h-radius-shift or b[1] >= h-radius-shift:
            continue
        pa = cv2.getRectSubPix(left, (size,size), tuple(map(float,a)))
        ta=float(pa.std());pa=pa-pa.mean()
        best=-2.;bt=0.;bo=(0,0)
        for dy in range(-shift,shift+1):
            for dx in range(-shift,shift+1):
                pb=cv2.getRectSubPix(right,(size,size),(float(b[0]+dx),float(b[1]+dy)))
                tb=float(pb.std());pb=pb-pb.mean()
                value=float(np.sum(pa*pb)/(np.sqrt(np.sum(pa*pa)*np.sum(pb*pb))+1.e-8))
                if value>best:
                    best=value;bt=tb;bo=(dx,dy)
        ncc[j]=best;texture[j]=min(ta,bt);best_offset[j]=bo
    return ncc,texture,best_offset


def triangulate(left_uv, right_uv, kl, kr, baseline):
    pl=kl@np.c_[np.eye(3),np.zeros(3)]
    pr=kr@np.c_[np.eye(3),np.array([-baseline,0.,0.])]
    h=cv2.triangulatePoints(pl,pr,left_uv.T.astype(np.float64),right_uv.T.astype(np.float64)).T
    with np.errstate(divide='ignore',invalid='ignore'):
        xyz=h[:,:3]/h[:,3,None]
        a=(xyz@kl.T);a=a[:,:2]/a[:,2,None]
        b=((xyz-np.array([baseline,0.,0.]))@kr.T);b=b[:,:2]/b[:,2,None]
        reprojection=np.stack([np.linalg.norm(a-left_uv,axis=-1),np.linalg.norm(b-right_uv,axis=-1)],axis=-1)
    return xyz.astype(np.float32),reprojection.astype(np.float32)


def stats(payload, frame_ids):
    valid=payload['stereo_valid'];reasons=payload['rejection_bits']
    by_joint={}
    from estimate_hand_pose_sapiens2 import STANDARD_NAMES
    for j,name in enumerate(STANDARD_NAMES):
        by_joint[name]={'valid':int(valid[:,j].sum()),'total':len(valid),'fraction':float(valid[:,j].mean())}
    def percentile(x,q):
        good=np.asarray(x)[np.isfinite(x)]
        return float(np.percentile(good,q)) if len(good) else None
    return dict(frames=len(valid),frame_indices=list(map(int,frame_ids)),valid=int(valid.sum()),total=int(valid.size),fraction=float(valid.mean()),both_tips_frames=int(valid[:,[4,8]].all(1).sum()),by_joint=by_joint,
                median_epipolar_error_px=percentile(payload['epipolar_error_px'],50),median_accepted_depth_sigma_m=percentile(payload['depth_sigma_m'][valid],50),
                rejection_counts_nonexclusive={name:int(((reasons&bit)!=0).sum()) for bit,name in REJECTION_BITS.items()},
                observation_note='Triangulated independent 2D model landmarks passing image-consistency gates, not ground-truth joint centers; hidden landmarks cannot be certified visible by heatmap score or patch similarity.')


REJECTION_BITS={1:'left_keypoint_invalid',2:'right_keypoint_invalid',4:'right_hand_roi_mismatch',8:'epipolar_error',16:'depth_or_disparity_invalid',32:'depth_uncertainty',64:'image_patch_mismatch_or_low_texture',128:'reprojection_error'}


def process_episode(ep, runtime, args):
    cache=args.cache_root/ep.name
    left_file=cache/'hand_pose_sapiens2.npz'
    with np.load(left_file,allow_pickle=False) as z:
        source={k:z[k].copy() for k in z.files}
    hand=args.hand or str(source['hand'])
    if hand != runtime[-1]['side']:
        raise ValueError('Mixed hand sides require separate invocations')
    left_meta=json.loads(str(source['metadata_json']))
    if left_meta['roi_strategy']!='full':
        raise ValueError('Cached left model must use full ROI for identical two-view preprocessing')
    metadata=json.loads((ep/'metadata.json').read_text());cam=metadata['cameras']['zed']
    if not (cam['left']['rectified'] and cam['right']['rectified']):
        raise ValueError('Only calibrated rectified image pairs supported; undistort raw pairs first')
    kl=np.asarray(cam['left']['K'],np.float64);kr=np.asarray(cam['right']['K'],np.float64)
    baseline=float(cam['stereo_baseline_m'])
    if baseline<=0:
        raise ValueError('Stereo baseline must be positive in meters')
    if not np.allclose(kl,source['camera_matrix'],atol=1.e-4):
        raise ValueError('Cached left intrinsic mismatch')
    records=[json.loads(s) for s in (ep/'frames.jsonl').read_text().splitlines() if s.strip()]
    if len(records)!=len(source['frame_index']):
        raise ValueError('Cached frame count mismatch')
    ids=list(range(len(records))) if not args.sample_indices else [int(s) for s in args.sample_indices.split(',')]
    side=0 if hand=='left' else 1
    with np.load(cache/'hand_pose_wilor_official.npz',allow_pickle=False) as z:
        boxes=z['hand_bbox'][:,side].copy()
    out=args.output_root/'episodes'/ep.name;out.mkdir(parents=True,exist_ok=True)
    rows=[];hashes=[]
    previous=None
    output_file=out/('stereo_observations_smoke.npz' if args.sample_indices else 'stereo_observations.npz')
    if args.reuse_right and (out/'stereo_observations.npz').exists():
        with np.load(out/'stereo_observations.npz',allow_pickle=False) as z:
            previous={k:z[k].copy() for k in ('frame_index','keypoints_right_2d_px','scores_right','right_inference_s')}
            previous_meta=json.loads(str(z['metadata_json']))
        if not np.array_equal(previous['frame_index'],source['frame_index']):raise ValueError('Reuse frame identity mismatch')
        for key in ['checkpoint_sha256','config_sha256','side']:
            if previous_meta['upstream'][key] != runtime[-1][key]:
                raise ValueError('Cached right predictions use another model/hand; rerun without --reuse-right')
        previous_hashes={int(r['frame_index']):r['sha256'] for r in previous_meta['source_frame_hashes']}
    for count,i in enumerate(ids):
        rec=records[i]
        if rec['index']!=int(source['frame_index'][i]) or int(rec['zed']['image_timestamp_ns'])!=int(source['zed_image_timestamp_ns'][i]):
            raise ValueError('Frame identity mismatch')
        frame_file=ep/rec['file']
        with np.load(frame_file,allow_pickle=False) as z:
            lrgb=z['zed_left_rgb'];rrgb=z['zed_right_rgb']
        if lrgb.shape!=rrgb.shape:raise ValueError('Stereo image size mismatch')
        h,w=lrgb.shape[:2]
        hashes.append(dict(frame_index=int(source['frame_index'][i]),file=str(frame_file),sha256=digest(frame_file)))
        if previous is not None and hashes[-1]['sha256'] != previous_hashes.get(int(source['frame_index'][i])):
            raise ValueError('Raw stereo frames changed; rerun without --reuse-right')
        if previous is None:
            start=time.monotonic()
            ruv,rs,_,_,_=predict(runtime,np.ascontiguousarray(rrgb[:,:,::-1]),np.array([0,0,w-1,h-1],np.float32))
            duration=time.monotonic()-start
        else:
            ruv=previous['keypoints_right_2d_px'][i];rs=previous['scores_right'][i];duration=float(previous['right_inference_s'][i])
        luv=source['keypoints_2d_px'][i];ls=source['keypoint_scores'][i]
        lv=source['keypoint_valid'][i]&image_in_bounds(luv,w,h)&(ls>=args.score_threshold)
        rv=image_in_bounds(ruv,w,h)&np.isfinite(rs)&(rs>=args.score_threshold)
        # A broad match region is derived from the selected left-hand detection
        # and calibrated physically allowed depths; never from scene coordinates.
        box=boxes[i]
        if np.isfinite(box).all() and np.all(box[2:]>box[:2]):
            center=(box[:2]+box[2:])/2;half=(box[2:]-box[:2])*args.roi_expansion/2
            left_corner=center-half;right_corner=center+half
            rect0=np.array([kr[0,0]*((left_corner[0]-kl[0,2])/kl[0,0]-baseline/args.min_depth_m)+kr[0,2],kr[1,1]*(left_corner[1]-kl[1,2])/kl[1,1]+kr[1,2]])
            rect1=np.array([kr[0,0]*((right_corner[0]-kl[0,2])/kl[0,0]-baseline/args.max_depth_m)+kr[0,2],kr[1,1]*(right_corner[1]-kl[1,2])/kl[1,1]+kr[1,2]])
            inside=((ruv>=rect0)&(ruv<=rect1)).all(-1)
        else:
            rect0=np.array([0,0]);rect1=np.array([w-1,h-1]);inside=np.zeros(21,bool)
        ly=(luv[:,1]-kl[1,2])/kl[1,1];ry=(ruv[:,1]-kr[1,2])/kr[1,1]
        epi=np.abs(ly-ry)*.5*(kl[1,1]+kr[1,1])
        disp=((luv[:,0]-kl[0,2])/kl[0,0]-(ruv[:,0]-kr[0,2])/kr[0,0])*kl[0,0]
        xyz,reproj=triangulate(luv,ruv,kl,kr,baseline)
        sigma=(xyz[:,2]**2/(kl[0,0]*baseline))*(2.**.5*args.keypoint_sigma_px)
        ncc,texture,patch_offset=matching_quality(lrgb,rrgb,luv,ruv,args.patch_radius,args.patch_search)
        reasons=np.zeros(21,np.uint16)
        gates=[(~lv,1),(~rv,2),(~inside,4),(~np.isfinite(epi)|(epi>args.max_epipolar_px),8),
               (~np.isfinite(xyz).all(-1)|(xyz[:,2]<args.min_depth_m)|(xyz[:,2]>args.max_depth_m)|(disp<=0),16),
               (~np.isfinite(sigma)|(sigma>args.max_depth_sigma_m),32),
               (~np.isfinite(ncc)|(ncc<args.min_patch_ncc)|~np.isfinite(texture)|(texture<args.min_patch_std),64),
               (~np.isfinite(reproj).all(-1)|(np.max(reproj,axis=-1)>args.max_reprojection_px),128)]
        for failed,bit in gates:reasons[failed]|=bit
        valid=reasons==0
        raw=xyz.copy();xyz[~valid]=np.nan
        rows.append(dict(keypoints_left_2d_px=luv,keypoints_right_2d_px=ruv,scores_left=ls,scores_right=rs,
                         keypoint_valid_left=lv,keypoint_valid_right=rv&inside,triangulated_camera_m=xyz,triangulated_unfiltered_camera_m=raw,
                         stereo_valid=valid,epipolar_error_px=epi.astype(np.float32),disparity_px=disp.astype(np.float32),depth_sigma_m=sigma.astype(np.float32),
                         reprojection_error_px=reproj,patch_zncc=ncc,patch_texture_std=texture,patch_best_offset_px=patch_offset,rejection_bits=reasons,
                         right_hand_match_roi_px=np.r_[rect0,rect1].astype(np.float32),right_inference_s=np.float32(duration)))
        if args.sample_indices:
            a=overlay(np.ascontiguousarray(lrgb[:,:,::-1]),luv,ls,args.score_threshold,f'LEFT cached Sapiens2 | frame {i}')
            b=overlay(np.ascontiguousarray(rrgb[:,:,::-1]),ruv,rs,args.score_threshold,f'RIGHT independent Sapiens2 | stereo {int(valid.sum())}/21')
            cv2.imwrite(str(out/f'stereo_smoke_{i:04d}.jpg'),np.concatenate([a,b],axis=1))
        if count%10==0 or count==len(ids)-1:
            print(ep.name,count+1,'/',len(ids),'seconds',round(duration,3),'valid',int(valid.sum()),'epi med',round(float(np.nanmedian(epi)),2),'tips',valid[[4,8]].tolist(),flush=True)
    payload={k:np.stack([r[k] for r in rows]) for k in rows[0]}
    payload.update({k:source[k][ids] for k in ('frame_index','timestamp_unix_ns','zed_image_timestamp_ns')})
    payload.update(camera_matrix_left=kl,camera_matrix_right=kr,stereo_baseline_m=np.array(baseline),hand=np.array(hand))
    parameters={k:v for k,v in vars(args).items() if not isinstance(v,Path)}
    meta=dict(version='nn_v5_stereo_observations_v1',hand=hand,upstream=runtime[-1],left_source=str(left_file),left_source_sha256=digest(left_file),
              capture_metadata_sha256=digest(ep/'metadata.json'),capture_manifest_sha256=digest(ep/'frames.jsonl'),source_frame_hashes=hashes,parameters=parameters,
              preprocessing='Both views identical full-image official upstream crop; cached left points unchanged; independent right inference; physical disparity ROI rejects wrong hand only',
              coordinate_system='Rectified left optical meters: X right, Y down, Z forward. Right camera center [baseline,0,0] in left coordinates.',
              uncertainty_note='First-order Z uncertainty from independent per-view keypoint sigma, not calibrated confidence interval; does not include occlusion or model bias.',
              validity_note='Conservative geometric/photometric gates; heatmap peak is not visibility. Patch ZNCC cannot certify hidden anatomical joints. No temporal/bone completion in this file.',
              inferred_fields=['keypoints_left_2d_px','keypoints_right_2d_px'],geometrically_derived_fields=['triangulated_camera_m'],
              rejection_bits={str(k):v for k,v in REJECTION_BITS.items()},joint_names=runtime[-1]['joint_names'])
    payload['metadata_json']=np.array(json.dumps(meta))
    np.savez_compressed(output_file,**payload)
    report=stats(payload,source['frame_index'][ids]);report.update(output=str(output_file),metadata=meta)
    json_write(output_file.with_suffix('.json'),report)
    return report


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data-root',type=Path,default=ROOT/'our_data/20261023/raw/policy_data')
    p.add_argument('--cache-root',type=Path,default=ROOT/'our_data/20261023/work_v6/episodes')
    p.add_argument('--output-root',type=Path,default=ROOT/'our_data/20261023/nn_v5')
    p.add_argument('--episode',action='append',help='Directory basename; repeat for multiple episodes')
    p.add_argument('--hand',choices=['left','right'],default=None)
    p.add_argument('--sample-indices',default='')
    p.add_argument('--score-threshold',type=float,default=.3)
    p.add_argument('--min-depth-m',type=float,default=.2)
    p.add_argument('--max-depth-m',type=float,default=2.)
    p.add_argument('--max-epipolar-px',type=float,default=3.)
    p.add_argument('--max-reprojection-px',type=float,default=2.)
    p.add_argument('--keypoint-sigma-px',type=float,default=1.5)
    p.add_argument('--max-depth-sigma-m',type=float,default=.1)
    p.add_argument('--roi-expansion',type=float,default=1.5)
    p.add_argument('--patch-radius',type=int,default=7)
    p.add_argument('--patch-search',type=int,default=2)
    p.add_argument('--min-patch-ncc',type=float,default=.35)
    p.add_argument('--min-patch-std',type=float,default=3.)
    p.add_argument('--reuse-right',action='store_true',help='Revalidate saved independent right predictions without rerunning network')
    args=p.parse_args()
    episodes=[p for p in sorted(args.data_root.iterdir()) if p.is_dir() and (p/'metadata.json').exists() and (not args.episode or p.name in args.episode)]
    if not episodes:raise ValueError('No input episodes selected')
    with np.load(args.cache_root/episodes[0].name/'hand_pose_sapiens2.npz',allow_pickle=False) as z:
        hand=args.hand or str(z['hand'])
    runtime=load_runtime(hand)
    reports=[process_episode(ep,runtime,args) for ep in episodes]
    args.output_root.mkdir(parents=True,exist_ok=True)
    json_write(args.output_root/('stereo_smoke_report.json' if args.sample_indices else 'stereo_report.json'),reports)


if __name__=='__main__':
    main()
