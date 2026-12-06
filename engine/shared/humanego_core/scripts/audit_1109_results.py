#!/usr/bin/env python3
"""Read-only physical-step and output coverage review for the 1109 capture."""
from pathlib import Path
import json
import numpy as np
from scipy.spatial.transform import Rotation
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'our_data/1109_10_demos_processed'
def read(p):return json.loads(p.read_text())
def steps(p):
 with np.load(p,allow_pickle=False) as d:
  t=d['T_marker_grasp'];valid=d['action_valid'];index=d['frame_index'];time=d['time_s']
  good=valid[1:]&valid[:-1]&(np.diff(index)==1)&(np.diff(time)<=.12)
  inds=np.flatnonzero(good)
  xyz=np.linalg.norm(t[inds+1,:3,3]-t[inds,:3,3],axis=1)*1000
  angles=np.rad2deg(Rotation.from_matrix(np.einsum('nji,njk->nik',t[inds,:3,:3],t[inds+1,:3,:3])).magnitude()) if len(inds) else np.array([])
  big=(xyz>50)|(angles>30)
  return dict(frames=len(t),valid_actions=int(valid.sum()),consecutive_valid_pairs=len(inds),max_step_mm=float(xyz.max()) if len(xyz) else None,max_step_deg=float(angles.max()) if len(angles) else None,over_50mm_or_30deg=int(big.sum()),large_step_to_frames=index[inds[big]+1].tolist())
def removal(p,n):
 if not (p/'metadata.json').is_file():return dict(status='pending')
 m=read(p/'metadata.json');rows=m.get('frames',[])
 a=np.asarray([r['mask_fraction'] for r in rows]);b=np.asarray([r['dilated_mask_fraction'] for r in rows])
 return dict(status=m.get('status'),source_frames=m.get('frames_source'),processed=m.get('frames_processed'),expected_frames=n,zero_masks=int((a==0).sum()),masks_over_70percent=int((a>.7).sum()),dilated_over_70percent=int((b>.7).sum()),mask_fraction_median=float(np.median(a)) if len(a) else None,mask_fraction_p95=float(np.percentile(a,95)) if len(a) else None,oversized_frame_ids=[r['frame_index'] for r in rows if r['mask_fraction']>.7],no_detection_frame_ids=[r['frame_index'] for r in rows if r['mask_fraction']==0],preprocessing=m.get('preprocessing'),video=m.get('video'))
def main():
 rows=[]
 for e in read(OUT/'intake/inventory.json')['episodes']:
  name=e['episode'];n=e['committed_frames'];p=OUT/'processing/episodes'/name
  row=dict(episode=name,frames=n,source_verified=(ROOT/'our_data/policy_data/1109_10_demos'/name/'.transfer_verified.json').is_file(),actions={},humanego={})
  if (p/'geometry/report.json').is_file():
   g=read(p/'geometry/report.json');row['marker']=dict(id=g['marker_id'],size_m=g['marker_size_m'],cameras={k:{f:x[f] for f in ['valid_frames','median_rms_px','max_rms_px']} for k,x in g['cameras'].items()})
  for label,path in [('raw',p/'baseline/actions_marker_raw.npz'),('smoothed',p/'baseline/actions_marker_smoothed.npz'),('optimized',p/'target_variants/early_reference/optimized/actions_marker_optimized.npz')]:
   if path.is_file():row['actions'][label]=steps(path)
  if (p/'baseline/report.json').is_file():
   b=read(p/'baseline/report.json');row['baseline']={k:b[k] for k in ['verification','review_frames','unresolved_pose_frames','max_total_position_change_mm','max_total_rotation_change_deg']}
  f=p/'hand/nn_v5/episodes'/name/'fit_report.json'
  if f.is_file():
   b=read(f);row['stereo']=dict(valid_observations=b['valid_stereo_observations'],joint_frames=b['total_joint_frames'],support_fraction=b['valid_stereo_observations']/b['total_joint_frames'],tip_observations={str(j):b['per_joint_stereo_valid'][j] for j in [4,8]},hand=b['hand'])
  f=p/'target_variants/early_reference/optimized/optimization_report.json'
  if f.is_file():
   b=read(f);row['optimization']={k:b[k] for k in ['status','changed_frames','rejected_blocks','max_position_change_mm']}
  v=ROOT/'visualize/1109_10_demos/baseline'/name/'episode.json'
  if v.is_file():
   data=read(v);samples=[data['frames_data'][i] for i in sorted({0,n//2,n-1})];checks=[]
   for frame in samples:
    payload=(v.parent/frame['cloud']).read_bytes();count=frame['point_count'];assert len(payload)==count*15
    xyz=np.frombuffer(payload,'<f4',count=count*3).reshape(-1,3);k=np.asarray(data['K_fix']);uv=xyz[:,:2]/xyz[:,2:3]*[k[0,0],k[1,1]]+k[:2,2]
    residual=float(np.abs(uv-np.rint(uv)).max()) if count else 0
    assert np.isfinite(xyz).all() and (xyz[:,2]>0).all() and residual<.002
    checks.append(dict(frame=frame['index'],points=count,integer_pixel_residual_max=residual))
   row['cloud_samples']=checks
  for role in ['head','fix']:
   a=removal(OUT/'original_humanego'/name/role,n)
   if a['status']!='complete':a=removal(OUT/'original_humanego_local'/name/role,n)
   row['humanego'][role]=a
  rows.append(row)
 summary=dict(status='complete' if all(len(r['actions'])==3 and all(r['humanego'][role]['status']=='complete' for role in ['head','fix']) for r in rows) else 'partial',episodes=len(rows),total_frames=sum(r['frames'] for r in rows),source_verified=sum(r['source_verified'] for r in rows),baseline_ready=sum('smoothed' in r['actions'] for r in rows),optimized_ready=sum('optimized' in r['actions'] for r in rows),humanego_complete_streams=sum(r['humanego'][role]['status']=='complete' for r in rows for role in ['head','fix']),limitations=['Pose validity and mask area are quality flags, not metric accuracy.','Point clouds are measured original fix RGB-D; no inpainted depth is used.','Marker scale follows the recorded 100mm print-size assumption; bone lengths reuse the previous operator prior.'],results=rows)
 tmp=OUT/'qa_summary.json.tmp';tmp.write_text(json.dumps(summary,indent=2,allow_nan=False));tmp.replace(OUT/'qa_summary.json');print(json.dumps({k:v for k,v in summary.items() if k not in ['results','limitations']}))
if __name__=='__main__':main()
