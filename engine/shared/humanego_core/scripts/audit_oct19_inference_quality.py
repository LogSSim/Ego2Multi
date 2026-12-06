#!/usr/bin/env python3
"""Independent read-only audit of Oct19 left-hand inference and depth fusion.

Never imports the producing inference/fusion implementation or runs a GPU model.
Writes only its requested audit directory; original arrays and raw data stay intact.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import runpy
import time

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
POSE_META = ROOT / 'preours/vendor/sapiens2/sapiens/pose/configs/_base_/keypoints308.py'
STANDARD_TO_MPS = np.array([4,8,12,16,20,0,2,3,5,6,7,9,10,11,13,14,15,17,18,19])
ANCHORS = [5,6,8,11]
S_EDGES = [(0,j) for j in [1,5,9,13,17]] + [(j+k,j+k+1) for j in [1,5,9,13,17] for k in range(3)]
# Explicit HumanEgo MPS skeleton, avoiding any dependency on production modules.
M_EDGES = [(5,6),(6,7),(7,0),(5,8),(8,9),(9,10),(10,1),
           (5,11),(11,12),(12,13),(13,2),(5,14),(14,15),(15,16),(16,3),
           (5,17),(17,18),(18,19),(19,4)]


def load(path):
    with np.load(path, allow_pickle=False) as archive:
        return {k: archive[k] for k in archive.files}


def clean(value):
    if isinstance(value, dict): return {str(k): clean(v) for k,v in value.items()}
    if isinstance(value, (list,tuple)): return [clean(v) for v in value]
    if isinstance(value, np.ndarray): return clean(value.tolist())
    if isinstance(value, np.generic): return clean(value.item())
    if isinstance(value, float) and not np.isfinite(value): return None
    return value


def stats(values):
    x=np.asarray(values, float); x=x[np.isfinite(x)]
    if not len(x): return dict(count=0, median=None,p95=None,p99=None,max=None)
    return dict(count=len(x),median=float(np.median(x)),p95=float(np.percentile(x,95)),
                p99=float(np.percentile(x,99)),max=float(x.max()))


def require(condition, message):
    if not bool(condition): raise AssertionError(message)


def native_ids():
    info=runpy.run_path(str(POSE_META))['dataset_info']['keypoint_info']
    names={entry['name']:int(k) for k,entry in info.items()}
    wanted=['left_wrist']+[f'left_{finger}{suffix}' for finger in
              ['thumb','forefinger','middle_finger','ring_finger','pinky_finger']
              for suffix in ['_third_joint','2','3','4']]
    return np.array([names[name] for name in wanted]), wanted


def expected_validity(s, boxes):
    uv=s['keypoints_2d_px']; scores=s['keypoint_scores'];meta=json.loads(str(s['metadata_json']))
    height,width=meta['image_hw']; threshold=float(meta['score_threshold'])
    base=(scores>=threshold)&np.isfinite(scores)&np.isfinite(uv).all(-1)
    base&=(uv[...,0]>=0)&(uv[...,0]<=width-1)&(uv[...,1]>=0)&(uv[...,1]<=height-1)
    if not meta['hand_bbox_validation']: return base,np.ones(len(uv),bool),np.ones_like(base),np.zeros(len(uv),int)
    correspondence=np.zeros(len(uv),bool); inside=np.zeros_like(base);counts=np.zeros(len(uv),int)
    for i,box in enumerate(boxes):
        if not np.isfinite(box).all() or np.any(box[2:]<=box[:2]): continue
        center=(box[:2]+box[2:])/2
        half=(box[2:]-box[:2])*float(meta['correspondence_expansion'])/2
        inside[i]=np.all((uv[i]>=center-half)&(uv[i]<=center+half),axis=1)
        counts[i]=int(np.sum(inside[i]&base[i]))
        correspondence[i]=counts[i]>=max(4,int(np.ceil(np.sum(base[i])/2)))
    return base&inside&correspondence[:,None],correspondence,inside,counts


def independently_cluster(depth_points, depth_valid, model_points):
    """Reproduce the documented numerical acceptance spec without producer imports."""
    available=[a for a in ANCHORS if depth_valid[a] and np.isfinite(model_points[a]).all()]
    mask=np.zeros(21,bool)
    if 5 in available and 6 in available:
        pair=depth_points[[5,6]]-model_points[[5,6]]
        seed=np.mean(pair,axis=0)
        if np.linalg.norm(pair[0]-pair[1])<=.04 and np.linalg.norm(seed)<=.25:
            values=depth_points[available]-model_points[available]
            keep=np.linalg.norm(values-seed,axis=1)<=.04
            center=np.median(values[keep],axis=0)
            if np.linalg.norm(center)<=.25:
                mask[np.array(available)[keep]]=True
                return center,mask
    if len(available)<3: return None,mask
    values=depth_points[available]-model_points[available]
    options=[]
    for value in values:
        distances=np.linalg.norm(values-value,axis=1);keep=distances<=.04
        options.append((int(np.sum(keep)),float(np.sum(distances[keep])),keep))
    _,_,keep=max(options,key=lambda item:(item[0],-item[1]))
    center=np.median(values[keep],axis=0)
    if np.sum(keep)<3 or np.linalg.norm(center)>.25: return None,mask
    mask[np.array(available)[keep]]=True
    return center,mask


def audit_episode(ep, ids):
    w=load(ep/'hand_pose_wilor_official.npz');s=load(ep/'hand_pose_sapiens2.npz')
    f=load(ep/'sapiens2_depth_fused_actions.npz')
    n=len(w['frame_index']); present=w['output_present'][:,0]
    meta=json.loads((ep/'metadata.json').read_text())
    width,height=meta['cameras']['zed']['left']['image_size']
    require(str(w['operation_hand'])=='left' and str(w['inference_hand'])=='left','WiLoR not forced left')
    require(not w['output_present'][:,1].any(),'unexpected right slot')
    require(np.isnan(w['keypoints_camera_m'][~w['output_present']]).all(),'missing model xyz is not NaN')
    require(np.array_equal(present,w['original_detected_class'][:,0]>=0),'selected identity/receipt mismatch')
    selected_classes=Counter();selections=Counter();actual_bbox_checks=0;max_center=[0.,0.]
    for row in range(n):
        p=json.loads(str(w['selection_provenance_json'][row]));dets=json.loads(str(w['all_detector_outputs_json'][row]))
        selections[p['selection']]+=1
        if not present[row]:
            require(p['selection']=='missing','unselected row incorrectly labelled')
            continue
        box=w['hand_bbox'][row,0];source=int(w['original_detected_class'][row,0]);selected_classes[str(source)]+=1
        require(any(int(d['side'])==source and np.array_equal(np.array(d['bbox'],np.float32),box) for d in dets),
                f'row{row}: selected bbox not an actual candidate')
        require(np.array_equal(np.array(p['bbox'],np.float32),box),f'row{row}: provenance bbox mismatch')
        require(int(p['original_detected_class'])==source,f'row{row}: provenance source class mismatch')
        center=(box[:2]+box[2:])/2/np.array([width,height])
        require(0<=center[0]<=.8 and 0<=center[1]<=.6,f'row{row}: center outside configured active region')
        require(not(center[0]>.8 and center[1]>.6),f'row{row}: bottom-right hand selected')
        max_center=np.maximum(max_center,center).tolist();actual_bbox_checks+=1
    require(str(s['hand'])=='left','Sapiens channels not left')
    require(np.array_equal(s['source_joint_indices'],ids),'incorrect native left channel IDs')
    np.testing.assert_array_equal(s['keypoints_2d_px'],s['fullbody_keypoints_2d_px'][:,ids])
    np.testing.assert_array_equal(s['keypoint_scores'],s['fullbody_keypoint_scores'][:,ids])
    require(s['fullbody_keypoints_2d_px'].shape==(n,308,2),'full native channel shape')
    expected,correspondence,inside,inlier_count=expected_validity(s,w['hand_bbox'][:,0])
    for key,value in [('keypoint_valid',expected),('hand_bbox_correspondence_valid',correspondence),
                      ('hand_bbox_point_valid',inside),('hand_bbox_correspondence_inlier_count',inlier_count)]:
        np.testing.assert_array_equal(s[key],value,err_msg=key)
    for data in [s,f]:
        np.testing.assert_array_equal(data['frame_index'],w['frame_index'])
        np.testing.assert_array_equal(data['camera_matrix'],w['camera_matrix'])
        np.testing.assert_array_equal(data['zed_image_timestamp_ns'],w['zed_image_timestamp_ns'])
    require(str(f['hand'])=='left','fused hand mismatch')
    np.testing.assert_array_equal(f['keypoints_input_mps_px'][:,:20],s['keypoints_2d_px'][:,STANDARD_TO_MPS])
    np.testing.assert_array_equal(f['keypoint_input_valid'][:,:20],s['keypoint_valid'][:,STANDARD_TO_MPS])
    np.testing.assert_array_equal(f['valid'],present)
    require(not np.any(f['depth_sample_valid']&~f['keypoint_input_valid']),'depth sampled an invalid 2D landmark')
    depths=f['depth_sample_m'];uv=f['keypoints_input_mps_px'];K=w['camera_matrix']
    reconstructed=np.stack([(uv[:,:,0]-K[0,2])*depths/K[0,0],(uv[:,:,1]-K[1,2])*depths/K[1,1],depths],axis=-1)
    np.testing.assert_allclose(f['keypoints_depth_camera_m'],reconstructed,atol=1e-12,equal_nan=True)
    require(not f['depth_sample_valid'][~present].any(),'missing model rows sampled depth')
    source=f['position_source']; valid=f['valid'];fused=f['fused_valid']
    np.testing.assert_array_equal(fused,valid&(source!='wilor_fallback'))
    residuals=[];final_residuals=[];spreads=[];outliers=0;accepted_anchors=0;available_anchors=0
    residual_by_row=np.full(n,np.nan);spread_by_row=np.full(n,np.nan)
    for row in range(n):
        if not valid[row]:
            require(source[row]=='wilor_fallback','invalid row branch not fallback-labelled')
            continue
        center,mask=independently_cluster(f['keypoints_depth_camera_m'][row],f['depth_sample_valid'][row],w['keypoints_camera_m'][row,0].astype(float))
        np.testing.assert_array_equal(mask,f['anchor_inlier'][row])
        available=np.array([a for a in ANCHORS if f['depth_sample_valid'][row,a]],int)
        available_anchors+=len(available);outliers+=len(available)-int(mask.sum());accepted_anchors+=int(mask.sum())
        if center is None:
            require(source[row]=='wilor_fallback',f'row{row}: accepted depth without anchor cluster')
            continue
        depth_points=f['keypoints_depth_camera_m'][row]
        model_points=w['keypoints_camera_m'][row,0].astype(float)
        tip_ok=all(f['depth_sample_valid'][row,j] and np.linalg.norm(depth_points[j]-model_points[j]-center)<=.03 for j in [0,1])
        require(source[row]==('tip_depth' if tip_ok else 'palm_depth'),f'row{row}: branch condition mismatch')
        original=f['T_camera_gripper_wilor'][row,:3,3]
        position=(depth_points[:2].mean(0) if tip_ok else original+center)
        np.testing.assert_allclose(f['T_camera_gripper'][row,:3,3],position,atol=1e-12)
        offsets=depth_points[mask]-model_points[mask]
        errors=np.linalg.norm(offsets-center,axis=1)*1000
        residuals.extend(errors.tolist());residual_by_row[row]=float(errors.max())
        final_residuals.extend((np.linalg.norm(offsets-f['translation_offset_m'][row],axis=1)*1000).tolist())
        pair=np.linalg.norm(offsets[:,None]-offsets[None,:],axis=-1)*1000
        spreads.append(float(pair.max()));spread_by_row[row]=float(pair.max())
    dt=np.diff(f['time_s']);adjacent=valid[1:]&valid[:-1]&(dt>0)&(dt<=.2)
    jump=np.linalg.norm(np.diff(f['T_camera_gripper'][:,:3,3],axis=0),axis=1)*1000
    offset_jump=np.linalg.norm(np.diff(f['translation_offset_m'],axis=0),axis=1)*1000
    model_jump=np.linalg.norm(np.diff(f['T_camera_gripper_wilor'][:,:3,3],axis=0),axis=1)*1000
    switch=(source[1:]!=source[:-1])&adjacent
    jumps=[]
    for edge in np.flatnonzero(adjacent):
        jumps.append(dict(row=int(edge+1),from_branch=str(source[edge]),to_branch=str(source[edge+1]),
                          branch_switch=bool(switch[edge]),position_jump_mm=float(jump[edge]),
                          model_position_jump_mm=float(model_jump[edge]),offset_jump_mm=float(offset_jump[edge])))
    candidate_rows=[]
    for row in np.flatnonzero(~valid)[:1]: candidate_rows.append((int(row),'missing or partially offscreen detection',0.))
    for row in np.argsort(np.nan_to_num(spread_by_row,nan=-1))[-2:]:
        if np.isfinite(spread_by_row[row]):candidate_rows.append((int(row),'anchor spread',float(spread_by_row[row])))
    for edge in sorted(jumps,key=lambda x:x['position_jump_mm'],reverse=True)[:2]:
        candidate_rows.append((edge['row'],'depth branch switch' if edge['branch_switch'] else 'large raw pose step',edge['position_jump_mm']))
    fallback_rows=np.flatnonzero(valid&~fused)
    if len(fallback_rows):candidate_rows.append((int(fallback_rows[len(fallback_rows)//2]),'monocular fallback',0.))
    result=dict(episode=ep.name,frames=n,model_valid=int(valid.sum()),model_invalid=int((~valid).sum()),
        selected_class_counts=dict(selected_classes),selection_counts=dict(selections),actual_bbox_provenance_checks=actual_bbox_checks,
        max_selected_bbox_center_normalized=max_center,missing_rows=np.flatnonzero(~present).tolist(),
        sapiens_left_native_channel_checks=n*21,sapiens_hand_correspondence_valid=int(correspondence.sum()),
        sapiens_tip_pair_valid=int(expected[:,[4,8]].all(1).sum()),sapiens_anchor_valid_counts=expected[:,[0,2,5,9]].sum(0).tolist(),
        position_source_including_invalid=dict(Counter(source.tolist())),
        position_source_valid_only=dict(Counter(source[valid].tolist())),depth_fused=int(fused.sum()),
        anchor_available_samples=available_anchors,anchor_inlier_samples=accepted_anchors,anchor_rejected_samples=outliers,
        anchor_cluster_residual_mm=stats(residuals),anchor_pairwise_spread_mm=stats(spreads),
        anchor_to_final_fused_translation_residual_mm=stats(final_residuals),
        adjacent_valid_edges=int(adjacent.sum()),branch_switch_edges=int(switch.sum()),
        raw_position_jump_mm=stats(jump[adjacent]),branch_switch_position_jump_mm=stats(jump[switch]),
        same_branch_position_jump_mm=stats(jump[adjacent&~switch]),branch_switch_offset_jump_mm=stats(offset_jump[switch]),
        jumps_over_50mm=[j for j in jumps if j['position_jump_mm']>50],
        largest_raw_steps=sorted(jumps,key=lambda x:x['position_jump_mm'],reverse=True)[:5])
    cache=dict(w=w,s=s,f=f,jumps=jumps,residuals=residuals,spreads=spreads,
               residual_by_row=residual_by_row,spread_by_row=spread_by_row,candidate_rows=candidate_rows)
    return result,cache


def overlay(ep,cache,row,title,size=(640,360)):
    with np.load(ep/'frames'/f'{int(cache["w"]["frame_index"][row]):06d}.npz',allow_pickle=False) as frame:
        image=frame['zed_left_rgb'][:,:,::-1].copy()
    w,s,f=cache['w'],cache['s'],cache['f']
    if w['output_present'][row,0]:
        box=w['hand_bbox'][row,0].astype(int);cv2.rectangle(image,tuple(box[:2]),tuple(box[2:]),(0,190,255),3)
        uv=w['keypoints_projection_px'][row,0]
        for a,b in M_EDGES:
            cv2.line(image,tuple(np.rint(uv[a]).astype(int)),tuple(np.rint(uv[b]).astype(int)),(225,180,70),1,cv2.LINE_AA)
    uv=s['keypoints_2d_px'][row]; valid=s['keypoint_valid'][row]
    for a,b in S_EDGES:
        if valid[[a,b]].all():cv2.line(image,tuple(np.rint(uv[a]).astype(int)),tuple(np.rint(uv[b]).astype(int)),(50,240,90),2,cv2.LINE_AA)
    for a in [0,2,4,5,8,9]:
        xy=tuple(np.rint(uv[a]).astype(int));color=(20,220,255) if valid[a] else (50,50,210)
        cv2.circle(image,xy,4,color,-1,cv2.LINE_AA)
    for a in ANCHORS:
        if f['depth_sample_valid'][row,a]:
            xy=tuple(np.rint(f['keypoints_input_mps_px'][row,a]).astype(int))
            cv2.circle(image,xy,8,(255,255,255) if f['anchor_inlier'][row,a] else (40,40,255),2,cv2.LINE_AA)
    image=cv2.resize(image,size)
    header=np.full((58,size[0],3),(20,24,28),np.uint8)
    text1=f'{ep.name.split("_")[2]} row {row}: {title}'
    text2=f'{str(f["position_source"][row])} | left model {int(w["output_present"][row,0])} | 2D {int(valid.sum())}/21'
    cv2.putText(header,text1[:85],(8,21),cv2.FONT_HERSHEY_SIMPLEX,.46,(235,235,235),1,cv2.LINE_AA)
    cv2.putText(header,text2,(8,43),cv2.FONT_HERSHEY_SIMPLEX,.46,(80,220,250),1,cv2.LINE_AA)
    return np.vstack([header,image])


def visualizations(out,episodes,caches,reports):
    panels=[]
    for ep,cache in zip(episodes,caches):
        ids=np.flatnonzero(cache['f']['valid']);row=int(ids[len(ids)//2]) if len(ids) else 0
        panels.append(overlay(ep,cache,row,'left identity overview',size=(480,270)))
    while len(panels)%4:panels.append(np.zeros_like(panels[0]))
    cv2.imwrite(str(out/'all_episode_hand_identity.jpg'),np.vstack([np.hstack(panels[i:i+4]) for i in range(0,len(panels),4)]))
    candidates=[]
    for index,cache in enumerate(caches):
        for row,reason,score in cache['candidate_rows']:candidates.append((score,index,row,reason))
    candidates.sort(reverse=True); chosen=[];seen=set()
    # Include several large discontinuities, explicit missing/boundary cases,
    # and fallback examples instead of rendering only easy middle frames.
    for keyword,limit in [('switch',4),('spread',2),('fallback',2),('missing',2),('step',2)]:
        count=0
        for _,index,row,reason in candidates:
            if keyword not in reason or (index,row) in seen:continue
            seen.add((index,row));chosen.append((index,row,reason));count+=1
            if count>=limit:break
    images=[overlay(episodes[index],caches[index],row,reason) for index,row,reason in chosen]
    if images:
        while len(images)%2:images.append(np.zeros_like(images[0]))
        cv2.imwrite(str(out/'boundary_and_poor_pose_review.jpg'),np.vstack([np.hstack(images[i:i+2]) for i in range(0,len(images),2)]))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(2,2,figsize=(14,8),layout='constrained')
    all_res=[x for c in caches for x in c['residuals']];all_spread=[x for c in caches for x in c['spreads']]
    axes[0,0].hist(all_res,bins=50,color='#2d7791');axes[0,0].set(xlabel='Anchor residual to robust cluster center (mm)',ylabel='Samples')
    axes[0,1].hist(all_spread,bins=50,color='#b56b41');axes[0,1].set(xlabel='Maximum pairwise anchor-offset spread (mm)',ylabel='Frames')
    worst=sorted(range(len(reports)),key=lambda i:reports[i]['raw_position_jump_mm']['max'] or -1,reverse=True)[:2]
    for ax,index in zip(axes[1],worst):
        edges=caches[index]['jumps'];x=[e['row'] for e in edges]
        ax.plot(x,[e['position_jump_mm'] for e in edges],label='Fused position step',lw=1.)
        ax.plot(x,[e['model_position_jump_mm'] for e in edges],label='WiLoR position step',lw=1.,alpha=.7)
        switches=[e for e in edges if e['branch_switch']]
        ax.scatter([e['row'] for e in switches],[e['position_jump_mm'] for e in switches],s=22,c='red',label='Depth branch change',zorder=3)
        ax.axhline(50,color='gray',linestyle='--');ax.set(xlabel='Frame row',ylabel='Consecutive valid position step (mm)',title=episodes[index].name)
        ax.legend(fontsize=8)
    fig.savefig(out/'depth_quality_and_branch_steps.png',dpi=160);plt.close(fig)
    return [dict(episode=episodes[i].name,row=row,reason=reason) for i,row,reason in chosen]


def run(args):
    names=sorted(p.name for p in args.raw_root.glob('episode_*'))
    required=['hand_pose_wilor_official.npz','hand_pose_sapiens2.npz','sapiens2_depth_fused_actions.npz']
    deadline=time.monotonic()+args.wait_seconds
    while True:
        completed=[args.stage_root/name for name in names if all((args.stage_root/name/file).is_file() for file in required)]
        if len(completed)==len(names):break
        if time.monotonic()>=deadline:
            if not args.allow_partial:raise RuntimeError(f'Inputs incomplete: {len(completed)}/{len(names)} episodes')
            break
        print(f'Waiting for complete model/fusion inputs: {len(completed)}/{len(names)}',flush=True)
        time.sleep(min(30,max(1,deadline-time.monotonic())))
    if not completed:raise RuntimeError('No complete model/fusion inputs')
    args.output_root.mkdir(parents=True,exist_ok=True)
    ids,joint_names=native_ids();reports=[];caches=[];failures=[]
    for ep in completed:
        try:
            report,cache=audit_episode(ep,ids);reports.append(report);caches.append(cache)
            print(f'{ep.name}: passed {report["frames"]} rows, modelvalid {report["model_valid"]}, depth {report["depth_fused"]}',flush=True)
        except Exception as error:
            failures.append(dict(episode=ep.name,error=repr(error)))
    if failures:
        (args.output_root/'audit_failures.json').write_text(json.dumps(failures,indent=2)+'\n')
        raise AssertionError(f'Audit failed: {failures}')
    selected=visualizations(args.output_root,completed,caches,reports)
    all_edges=[dict(episode=report['episode'],**edge) for report,cache in zip(reports,caches) for edge in cache['jumps']]
    switches=[e for e in all_edges if e['branch_switch']]
    counts=Counter();valid_counts=Counter();classes=Counter()
    for r in reports:
        counts.update(r['position_source_including_invalid']);valid_counts.update(r['position_source_valid_only']);classes.update(r['selected_class_counts'])
    summary=dict(status='passed' if len(completed)==len(names) else 'partial',episodes=len(completed),expected_episodes=len(names),
        frames=sum(r['frames'] for r in reports),model_valid=sum(r['model_valid'] for r in reports),model_invalid=sum(r['model_invalid'] for r in reports),
        selected_detector_class_counts=dict(classes),sapiens_left_native_indices=ids.tolist(),sapiens_left_native_names=joint_names,
        sapiens_tip_pair_valid=sum(r['sapiens_tip_pair_valid'] for r in reports),depth_fused=sum(r['depth_fused'] for r in reports),
        position_source_including_invalid=dict(counts),position_source_valid_only=dict(valid_counts),
        anchor_available_samples=sum(r['anchor_available_samples'] for r in reports),anchor_inlier_samples=sum(r['anchor_inlier_samples'] for r in reports),
        anchor_rejected_samples=sum(r['anchor_rejected_samples'] for r in reports),anchor_cluster_residual_mm=stats([v for c in caches for v in c['residuals']]),
        anchor_pairwise_spread_mm=stats([v for c in caches for v in c['spreads']]),adjacent_valid_edges=len(all_edges),branch_switch_edges=len(switches),
        raw_position_jump_mm=stats([e['position_jump_mm'] for e in all_edges]),branch_switch_position_jump_mm=stats([e['position_jump_mm'] for e in switches]),
        same_branch_position_jump_mm=stats([e['position_jump_mm'] for e in all_edges if not e['branch_switch']]),
        branch_switch_offset_jump_mm=stats([e['offset_jump_mm'] for e in switches]),
        jumps_over_50mm=[e for e in all_edges if e['position_jump_mm']>50],largest_raw_steps=sorted(all_edges,key=lambda e:e['position_jump_mm'],reverse=True)[:20],
        selected_review_frames=selected,episodes_detail=reports,
        independent_checks='Actual detector receipt, forced left slot, native308->left21 identity, independent confidence/bbox validity, 2D backprojection, documented robust anchor cluster and branch acceptance. No producer code imported.',
        scope_limit='Input consistency and missing/depth support audit, not metric ground-truth pose accuracy. Position steps here precede V6 smoothing and switch-frame hold. No camera->robot transform or robot execution tested here.',
        raw_root=str(args.raw_root.resolve()),stage_root=str(args.stage_root.resolve()),
        script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    (args.output_root/'inference_quality.json').write_text(json.dumps(clean(summary),indent=2,allow_nan=False)+'\n')
    lines=['# Oct19 inference and depth quality audit','',
        f'Status: {summary["status"]}. Independently audited {len(completed)}/{len(names)} episodes and {summary["frames"]} frames.',
        '',f'WiLoR forced-left model output: {summary["model_valid"]} valid, {summary["model_invalid"]} missing. Selected original detector labels: {dict(classes)}. Every selected bbox is an actual detector candidate and lies within the configured upper operating-hand region; no bottom-right resting hand was selected.',
        '',f'Sapiens native anatomical-left channels match the saved full308 outputs exactly. Confidence and bbox validation independently reproduce all validity bits. Both fingertips valid: {summary["sapiens_tip_pair_valid"]}.',
        '',f'Depth branches among valid WiLoR poses: {dict(valid_counts)}. Labels including invalid rows: {dict(counts)}. Invalid rows carry fallback labels for serialization but are not valid monocular trajectories.',
        '',f'Anchor depth samples available/inlier/rejected: {summary["anchor_available_samples"]}/{summary["anchor_inlier_samples"]}/{summary["anchor_rejected_samples"]}. Anchor-cluster residual (mm): {summary["anchor_cluster_residual_mm"]}. Pairwise anchor-offset spread (mm): {summary["anchor_pairwise_spread_mm"]}.',
        '',f'Consecutive valid raw edges: {len(all_edges)}; depth branch changes: {len(switches)}. Branch-change position steps (mm): {summary["branch_switch_position_jump_mm"]}; same-branch steps: {summary["same_branch_position_jump_mm"]}. Raw steps >50 mm: {len(summary["jumps_over_50mm"])} across {len(set(e["episode"] for e in summary["jumps_over_50mm"]))} episodes.',
        '', 'All numerical input/branch acceptance checks passed. Position steps in this report are from depth-fused input before V6 smoothing and switch-frame hold; consult final V6 QA for exported trajectory jumps. Consistency is not ground-truth metric accuracy.',
        '', 'Images: `all_episode_hand_identity.jpg`, `boundary_and_poor_pose_review.jpg`, `depth_quality_and_branch_steps.png`. Colors: green independent valid Sapiens skeleton, blue model skeleton, yellow selected detector bbox; white anchor circle=inlier, red anchor circle=rejected depth.',
        '', '| Episode | Frames | Model valid | 2D tips valid | Depth fused | Valid fallback | Branch changes | Max raw step mm |',
        '|---|---:|---:|---:|---:|---:|---:|---:|']
    for r in reports:
        lines.append(f'| {r["episode"]} | {r["frames"]} | {r["model_valid"]} | {r["sapiens_tip_pair_valid"]} | {r["depth_fused"]} | {r["position_source_valid_only"].get("wilor_fallback",0)} | {r["branch_switch_edges"]} | {r["raw_position_jump_mm"]["max"]} |')
    (args.output_root/'report.md').write_text('\n'.join(lines)+'\n')
    print(json.dumps(clean({k:summary[k] for k in ['status','episodes','frames','model_valid','model_invalid','depth_fused','position_source_valid_only','branch_switch_position_jump_mm']}),indent=2),flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--raw-root',type=Path,default=ROOT/'our_data/20261019/policy_data')
    p.add_argument('--stage-root',type=Path,default=ROOT/'our_data/20261019/work_v6/episodes')
    p.add_argument('--output-root',type=Path,default=ROOT/'our_data/20261019/processed_v6/inference_quality')
    p.add_argument('--wait-seconds',type=int,default=0)
    p.add_argument('--allow-partial',action='store_true')
    run(p.parse_args())


if __name__=='__main__':main()
