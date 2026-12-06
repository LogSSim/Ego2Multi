"""Bounded offline XYZ smoothing, independent of target-distance repair."""
from __future__ import annotations
import numpy as np
from skill_marker_gripper_review import replace_xyz


def valid_blocks(data, max_gap_s=.12):
    xyz=np.asarray(data['position_marker_m'],float)
    t=np.asarray(data['time_s'],float);ids=data['frame_index'];state=data['grasp_state']
    if not np.isfinite(t).all() or (np.diff(t)<=0).any():
        raise ValueError('Strictly increasing finite timestamps required')
    valid=data['action_valid']&data['pose_valid']&data['grasp_valid']&np.isfinite(xyz).all(1)
    blocks=[];current=[]
    for i in range(len(t)):
        continuous=bool(current and valid[i] and t[i]-t[i-1]<=max_gap_s
                        and ids[i]==ids[i-1]+1 and state[i]==state[i-1])
        if current and not continuous:blocks.append(np.asarray(current));current=[]
        if valid[i]:current.append(i)
    if current:blocks.append(np.asarray(current))
    return blocks


def motion_summary(xyz,times,blocks):
    accelerations=[];speeds=[]
    for block in blocks:
        if len(block)<2:continue
        dt=np.diff(times[block]);velocity=np.diff(xyz[block],axis=0)/dt[:,None]
        speeds.extend(np.linalg.norm(velocity,axis=1))
        if len(block)>2:
            acceleration=np.diff(velocity,axis=0)/((dt[:-1]+dt[1:])/2)[:,None]
            accelerations.extend(np.linalg.norm(acceleration,axis=1))
    stats=lambda x:dict(count=len(x),median=float(np.median(x)),p95=float(np.percentile(x,95))) if len(x) else dict(count=0,median=None,p95=None)
    return dict(speed_m_s=stats(speeds),acceleration_m_s2=stats(accelerations))


def smooth_xyz(source, max_change_m, sigma_s=.10, support_s=.30, max_gap_s=.12):
    """Gaussian timestamp weights, tapered at immutable event/gap endpoints.

    Both candidate variants use the same filter; only the allowed point
    displacement differs. No target, pose rotation, or binary state is used
    to pull XYZ toward a preferred grasp location.
    """
    if not 0<max_change_m<=.05 or not 0<sigma_s<=support_s:
        raise ValueError('Invalid smoothing bounds')
    xyz=np.asarray(source['position_marker_m'],float);times=source['time_s']
    result=xyz.copy();delta=np.zeros_like(xyz);capped=np.zeros(len(xyz),bool)
    block_id=np.full(len(xyz),-1,np.int32);blocks=valid_blocks(source,max_gap_s)
    for bid,block in enumerate(blocks):
        block_id[block]=bid
        if len(block)<3:continue
        t=times[block];p=xyz[block]
        for local,row in enumerate(block[1:-1],start=1):
            dt=t-t[local];keep=np.abs(dt)<=support_s
            weights=np.exp(-.5*(dt[keep]/sigma_s)**2)
            candidate=np.sum(p[keep]*weights[:,None],axis=0)/weights.sum()
            u=np.clip(min(t[local]-t[0],t[-1]-t[local])/sigma_s,0,1)
            change=(candidate-p[local])*(u*u*(3-2*u))
            length=np.linalg.norm(change)
            if length>max_change_m:
                change*=max_change_m/length;capped[row]=True
            result[row]=xyz[row]+change;delta[row]=change
    lengths=np.linalg.norm(delta,axis=1);changed=lengths>1e-10
    out=replace_xyz(source,result,dict(stage='bounded_gaussian_xyz',sigma_s=sigma_s,
        support_each_side_s=support_s,max_point_change_m=max_change_m,max_frame_gap_s=max_gap_s,
        endpoint_taper_s=sigma_s,targets_used=False,grasp_event_endpoints_locked=True,
        split_at_grasp_changes_invalid_frames_and_timestamp_gaps=True))
    out.update(xyz_smoothing_mask=changed,xyz_smoothing_delta_m=delta,
               xyz_smoothing_capped=capped,xyz_smoothing_block_id=block_id,
               closure_hold_mask=np.zeros(len(xyz),bool),closure_blend_mask=np.zeros(len(xyz),bool))
    report=dict(status='passed',sigma_s=sigma_s,support_each_side_s=support_s,
        max_point_change_mm=max_change_m*1000,changed_frames=int(changed.sum()),
        capped_frames=int(capped.sum()),max_actual_change_mm=float(lengths.max(initial=0)*1000),
        blocks=[b.tolist() for b in blocks],
        motion_before=motion_summary(xyz,times,blocks),motion_after=motion_summary(result,times,blocks),
        endpoint_anchor_rows=sorted(set(int(i) for b in blocks for i in (b[0],b[-1]))),
        ground_truth_accuracy_evaluated=False)
    return out,report
