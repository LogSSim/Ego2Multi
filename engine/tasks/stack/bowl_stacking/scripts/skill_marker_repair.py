"""Repair complete XYZ spans, with fixed targets and phase-limited provenance."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np


def repair_span_xyz(xyz, times, target, valid, max_gap_s=.12, max_span_s=1., max_change_m=.08, tolerance=1e-5):
    source=np.asarray(xyz,float);result=source.copy();valid=np.asarray(valid,bool)
    changed=np.zeros(len(source),bool);unresolved=np.zeros(len(source),bool);bridges=[]
    i=1
    while i<len(source):
        if not(valid[i-1] and valid[i]) or times[i]-times[i-1]>max_gap_s:
            i+=1;continue
        distances=np.linalg.norm(result-target,axis=1)
        if distances[i]<=distances[i-1]+tolerance:
            i+=1;continue
        accepted=False
        # Include the preceding sharp minimum in the replacement span.
        left=max(0,i-2)
        if not valid[left] or (np.diff(times[left:i+1])>max_gap_s).any():left=i-1
        for right in range(i+1,len(source)):
            if times[right]-times[left]>max_span_s:break
            if not valid[left:right+1].all() or (np.diff(times[left:right+1])>max_gap_s).any():break
            if np.linalg.norm(source[right]-target)>np.linalg.norm(result[left]-target)+tolerance:continue
            weights=(times[left:right+1]-times[left])/(times[right]-times[left])
            candidate=result[left]+weights[:,None]*(source[right]-result[left])
            radii=np.linalg.norm(candidate-target,axis=1)
            displacement=np.linalg.norm(candidate-source[left:right+1],axis=1)
            if (np.diff(radii)>tolerance).any() or displacement.max()>max_change_m:continue
            result[left+1:right]=candidate[1:-1]
            changed[left+1:right]=np.any(result[left+1:right]!=source[left+1:right],axis=1)
            bridges.append({'left':left,'right':right,'max_change_m':float(displacement.max())})
            i=right;accepted=True;break
        if not accepted:
            unresolved[max(0,i-1):i+1]=True
            i+=1
    return result,changed,unresolved,bridges


def optimize(data, targets):
    output={k:v.copy() for k,v in data.items()};poses=data['T_marker_grasp'].copy()
    n=len(poses);state=data['grasp_state'];known=data['grasp_valid'].astype(bool)
    changes=np.flatnonzero((state[1:]!=state[:-1]) & known[1:] & known[:-1])+1
    close=next((int(i) for i in changes if state[i-1]==0 and state[i]==1),None)
    reopen=next((int(i) for i in changes if close is not None and i>close and state[i-1]==1 and state[i]==0),None)
    changed=np.zeros(n,bool);unresolved=np.zeros(n,bool);reports=[]
    if close is None or reopen is None:raise ValueError('No complete first open-close-open cycle')
    for name,start,end in [('pick',0,close+1),('place',close,reopen)]:
        target=np.asarray(targets[name]['position_marker_m'],float)
        if not np.isfinite(target).all() or targets[name]['scatter_max_m']>.03:
            raise ValueError('Target reference is not stable: '+name)
        sl=slice(start,end)
        position,mask,bad,bridges=repair_span_xyz(poses[sl,:3,3],data['time_s'][sl],target,data['pose_valid'][sl])
        poses[sl,:3,3]=position;changed[sl]|=mask;unresolved[sl]|=bad
        d0=np.linalg.norm(data['T_marker_grasp'][sl,:3,3]-target,axis=1)
        d1=np.linalg.norm(position-target,axis=1)
        pairs=(data['pose_valid'][sl][1:] & data['pose_valid'][sl][:-1]
               & (np.diff(data['time_s'][sl])<=.12))
        reports.append({'phase':name,'start':start,'end_exclusive':end,'target_marker_m':target.tolist(),
                        'backtracks_before':int(((np.diff(d0)>1e-5)&pairs).sum()),
                        'backtracks_after':int(((np.diff(d1)>1e-5)&pairs).sum()),'bridges':bridges})
    output['T_marker_grasp']=poses;output['position_marker_m']=poses[:,:3,3]
    output['action']=np.c_[poses[:,:3,3],poses[:,:3,:2].reshape(n,6),state]
    output['xyz_repair_mask']=changed;output['xyz_unresolved_mask']=unresolved
    output['pose_valid']=data['pose_valid'] & ~unresolved
    output['action_valid']=data['action_valid'] & ~unresolved
    metadata=json.loads(str(data['metadata_json']))
    metadata.update(stage='ours_xyz_span_interpolation',target_guided=True,original_metadata_sha256=None,
                    unresolved_frames_excluded_from_action_valid=True)
    output['metadata_json']=np.asarray(json.dumps(metadata))
    np.testing.assert_array_equal(poses[reopen:],data['T_marker_grasp'][reopen:])
    np.testing.assert_array_equal(poses[:,:3,:3],data['T_marker_grasp'][:,:3,:3])
    report={'status':'passed' if not unresolved.any() else 'needs_review','changed_frames':int(changed.sum()),
            'unresolved_frames':np.flatnonzero(unresolved).tolist(),'close_row':close,'reopen_row':reopen,
            'max_xyz_change_m':float(np.nanmax(np.linalg.norm(poses[:,:3,3]-data['T_marker_grasp'][:,:3,3],axis=1))),
            'phases':reports,'no_unbracketed_endpoint_extrapolation':True}
    return output,report


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--source',type=Path,required=True)
    p.add_argument('--targets',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--geometry',type=Path,required=True)
    args=p.parse_args()
    if args.output.exists():raise FileExistsError(args.output)
    with np.load(args.source,allow_pickle=False) as f:data={k:f[k].copy() for k in f.files}
    targets=json.loads(args.targets.read_text())
    with np.load(args.geometry,allow_pickle=False) as g:
        np.testing.assert_array_equal(g['frame_index'],data['frame_index'])
        np.testing.assert_allclose(g['T_fix_marker'],targets['T_fix_marker'],atol=1e-10,rtol=0)
        if int(g['reference_marker_id'])!=targets['reference_marker_id']:raise ValueError('Targets use another marker origin')
    out,report=optimize(data,targets)
    args.output.mkdir(parents=True);np.savez_compressed(args.output/'actions_marker_ours.npz',**out)
    with (args.output/'actions_marker_ours.csv').open('w',newline='') as f:
        w=csv.writer(f);w.writerow(['frame_index','time_s','action_valid','x_m','y_m','z_m','r00','r01','r10','r11','r20','r21','grasp_state'])
        for i in range(len(out['action'])):w.writerow([int(out['frame_index'][i]),out['time_s'][i],int(out['action_valid'][i]),*out['action'][i]])
    (args.output/'report.json').write_text(json.dumps(report,indent=2))
    print(json.dumps(report))
