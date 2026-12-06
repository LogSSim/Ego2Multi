#!/usr/bin/env python3
"""Render side-by-side left/right RGB samples with existing Sapiens2 points.

Reads existing stereo_observations.npz and raw frames. It does not rerun or
modify inference outputs. Right and left points use the same anatomical index
layout. A colored line from wrist to two fingertip midpoint is included to
make camera-to-camera trajectory geometry easy to inspect.
"""
from pathlib import Path
import argparse,json
import cv2,numpy as np
JOINT_NAMES=['wrist','thumb_cmc','thumb_mcp','thumb_ip','thumb_tip','index_mcp','index_pip','index_dip','index_tip','middle_mcp','middle_pip','middle_dip','middle_tip','ring_mcp','ring_pip','ring_dip','ring_tip','pinky_mcp','pinky_pip','pinky_dip','pinky_tip']
CHAINS=[(0,1,2,3,4),(0,5,6,7,8),(0,9,10,11,12),(0,13,14,15,16),(0,17,18,19,20)]
COLORS=[(0,255,255),(255,128,0),(0,200,0),(220,0,220),(255,0,0)]

def draw(img,uv,scores,valid,title,color):
 c=img.copy(); h,w=c.shape[:2];
 for ch,col in zip(CHAINS,COLORS):
  for a,b in zip(ch[:-1],ch[1:]):
   if valid[a] and valid[b] and np.isfinite(uv[[a,b]]).all():
    p=np.rint(uv[a]).astype(int);q=np.rint(uv[b]).astype(int);cv2.line(c,tuple(p),tuple(q),col,2,cv2.LINE_AA)
 for i,p in enumerate(uv):
  if not valid[i] or not np.isfinite(p).all():continue
  q=tuple(np.rint(p).astype(int));cv2.circle(c,q,5,(255,255,255),-1,cv2.LINE_AA);cv2.circle(c,q,3,(0,0,255) if i in (4,8) else (0,180,255),-1,cv2.LINE_AA)
 if valid[4] and valid[8]:
  q=np.rint((uv[4]+uv[8])/2).astype(int);cv2.circle(c,tuple(q),9,color,-1,cv2.LINE_AA);cv2.circle(c,tuple(q),9,(255,255,255),2,cv2.LINE_AA);cv2.line(c,np.rint(uv[0]).astype(int),tuple(q),color,3,cv2.LINE_AA) if valid[0] else None
 cv2.rectangle(c,(0,0),(w,34),(25,25,25),-1); cv2.putText(c,title,(10,24),cv2.FONT_HERSHEY_SIMPLEX,.68,(255,255,255),2,cv2.LINE_AA)
 return c

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--data-root',type=Path,default=Path('our_data/policy_data/grasp'));ap.add_argument('--stereo-root',type=Path,default=Path('our_data/policy_data/nn_v5/episodes'));ap.add_argument('--out',type=Path,default=Path('our_data/policy_data/right_camera_comparison_20261028/overlays'));ap.add_argument('--episode',action='append');args=ap.parse_args();args.out.mkdir(parents=True,exist_ok=True)
 eps=[p for p in sorted(args.data_root.iterdir()) if p.is_dir() and (not args.episode or p.name in args.episode)]
 records=[]
 for ep in eps:
  obs=args.stereo_root/ep.name/'stereo_observations.npz'
  if not obs.exists():continue
  z=np.load(obs,allow_pickle=False); n=len(z['frame_index']); ids=sorted(set([0,n//2,n-1])); od=args.out/ep.name;od.mkdir(parents=True,exist_ok=True)
  lines=[]
  recs=[json.loads(s) for s in (ep/'frames.jsonl').read_text().splitlines() if s.strip()]
  for i in ids:
   with np.load(ep/recs[i]['file'],allow_pickle=False) as f:
    l=f['zed_left_rgb'];r=f['zed_right_rgb']
   lv=z['keypoint_valid_left'][i];rv=z['keypoint_valid_right'][i]; lu=z['keypoints_left_2d_px'][i];ru=z['keypoints_right_2d_px'][i]
   a=draw(l[:,:,::-1],lu,z['scores_left'][i],lv,f'LEFT  frame {i}  valid {int(lv.sum())}/21',(0,220,0));b=draw(r[:,:,::-1],ru,z['scores_right'][i],rv,f'RIGHT frame {i}  valid {int(rv.sum())}/21',(255,120,0));
   canvas=np.concatenate([a,b],axis=1);fn=od/f'frame_{i:06d}.jpg';cv2.imwrite(str(fn),canvas,[cv2.IMWRITE_JPEG_QUALITY,90]); lines.append(str(fn))
  records.append(dict(episode=ep.name,frames=n,samples=ids,files=lines))
 report=args.out.parent/'overlay_samples.json'; report.write_text(json.dumps(dict(version='left_right_stereo_overlay_samples_v1',records=records),indent=2)+'\n'); print('episodes',len(records),'samples',sum(len(x['samples']) for x in records),'report',report)
if __name__=='__main__':main()
