#!/usr/bin/env python3
"""Summarize existing left/right Sapiens2 stereo observations.

No model is run and existing files are read-only. Produces JSON and CSV for
comparing independent Sapiens2 landmark confidence, stereo validity, and
reprojection/epipolar residuals.
"""
from pathlib import Path
import csv,json
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
DEFAULT=ROOT/'our_data/policy_data/nn_v5/episodes'
JOINTS=['wrist','thumb_cmc','thumb_mcp','thumb_ip','thumb_tip','index_mcp','index_pip','index_dip','index_tip','middle_mcp','middle_pip','middle_dip','middle_tip','ring_mcp','ring_pip','ring_dip','ring_tip','pinky_mcp','pinky_pip','pinky_dip','pinky_tip']

def pct(a):
 a=np.asarray(a); a=a[np.isfinite(a)]
 return float(np.mean(a)) if len(a) else None

def med(a):
 a=np.asarray(a); a=a[np.isfinite(a)]
 return float(np.median(a)) if len(a) else None

def percentile(a,q):
 a=np.asarray(a);a=a[np.isfinite(a)]
 return float(np.percentile(a,q)) if len(a) else None

def main():
 import argparse
 ap=argparse.ArgumentParser(); ap.add_argument('--root',type=Path,default=DEFAULT); ap.add_argument('--output',type=Path,default=None); args=ap.parse_args()
 files=sorted(args.root.glob('*/stereo_observations.npz'))
 if not files: raise SystemExit(f'No stereo files under {args.root}')
 rows=[]; agg={s:dict(frames=0, left_valid=0,right_valid=0,total=0,left_score=[],right_score=[]) for s in JOINTS}; tip_i=[4,8]
 all_epi=[];all_reproj=[];all_disp=[];all_stereo=[]
 for p in files:
  z=np.load(p,allow_pickle=False); n=len(z['frame_index']); j=z['scores_left'].shape[1]
  lv=np.asarray(z['keypoint_valid_left'],bool);rv=np.asarray(z['keypoint_valid_right'],bool);sv=np.asarray(z['stereo_valid'],bool)
  ls=np.asarray(z['scores_left'],float);rs=np.asarray(z['scores_right'],float)
  for k,name in enumerate(JOINTS[:j]):
   a=agg[name];a['frames']+=n;a['left_valid']+=int(lv[:,k].sum());a['right_valid']+=int(rv[:,k].sum());a['total']+=n;a['left_score'].append(ls[:,k]);a['right_score'].append(rs[:,k])
  tips=sv[:,tip_i].all(1)
  row=dict(episode=p.parent.name,frames=n,left_valid_fraction=float(lv.mean()),right_valid_fraction=float(rv.mean()),stereo_valid_fraction=float(sv.mean()),both_tips_stereo_fraction=float(tips.mean()),left_tip_valid_fraction=float(lv[:,tip_i].all(1).mean()),right_tip_valid_fraction=float(rv[:,tip_i].all(1).mean()),left_score_median=med(ls),right_score_median=med(rs),median_epipolar_error_px=med(z['epipolar_error_px']),p95_epipolar_error_px=percentile(z['epipolar_error_px'],95),median_reprojection_error_px=med(z['reprojection_error_px']),p95_reprojection_error_px=percentile(z['reprojection_error_px'],95),median_disparity_px=med(z['disparity_px']))
  rows.append(row);all_epi.append(z['epipolar_error_px']);all_reproj.append(z['reprojection_error_px']);all_disp.append(z['disparity_px']);all_stereo.append(sv)
 out=args.output or (args.root.parent/'right_left_comparison.json')
 out.parent.mkdir(parents=True,exist_ok=True)
 # flatten aggregate scores
 joints={}
 for name,a in agg.items():
  ls=np.concatenate(a['left_score']);rs=np.concatenate(a['right_score']);joints[name]=dict(total_frames=a['total'],left_valid_fraction=a['left_valid']/a['total'],right_valid_fraction=a['right_valid']/a['total'],left_score_median=med(ls),right_score_median=med(rs),left_score_p10=percentile(ls,10),right_score_p10=percentile(rs,10))
 st=np.concatenate(all_stereo); epi=np.concatenate(all_epi); rep=np.concatenate(all_reproj); disp=np.concatenate(all_disp)
 summary=dict(version='left_right_sapiens2_stereo_comparison_v1',input_root=str(args.root),episode_count=len(files),frames=int(sum(r['frames'] for r in rows)),left_model='cached Sapiens2-1B on zed_left_rgb',right_model='independent Sapiens2-1B on zed_right_rgb',joint_names=JOINTS,aggregate=dict(left_valid_fraction=float(np.mean([r['left_valid_fraction'] for r in rows])),right_valid_fraction=float(np.mean([r['right_valid_fraction'] for r in rows])),stereo_valid_fraction=float(st.mean()),both_tips_stereo_fraction=float(np.mean([r['both_tips_stereo_fraction'] for r in rows])),median_epipolar_error_px=med(epi),p95_epipolar_error_px=percentile(epi,95),median_reprojection_error_px=med(rep),p95_reprojection_error_px=percentile(rep,95),median_disparity_px=med(disp)),joints=joints,episodes=rows,interpretation='Right/left 2D model confidence and valid masks are diagnostic only. Stereo validity is the usable two-view 3D support; it does not prove anatomical correctness. Existing files use calibrated rectified pair baseline and capture intrinsics; robot base extrinsic is separate.')
 out.write_text(json.dumps(summary,indent=2,allow_nan=False)+'\n')
 csvp=out.with_suffix('.csv')
 with csvp.open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
 print(json.dumps(summary['aggregate'],indent=2)); print('wrote',out,csvp)
if __name__=='__main__': main()
