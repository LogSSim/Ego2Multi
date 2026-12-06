#!/usr/bin/env python3
"""Plot saved V2/V3 attitude differences and frame-to-frame rotation amounts."""
from __future__ import annotations
import argparse
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
from visualize_wilor_four_anchor_v3 import angle_deg,steps_deg

ROOT=Path(__file__).resolve().parents[1]
V2,V3='#ce770b','#087f8c'


def plot(input_root,output):
    paths=sorted(input_root.glob('episode_*/orientation_comparison.npz'))
    if not paths:raise ValueError('No V3 orientation comparison files')
    data=[]
    for path in paths:
        with np.load(path,allow_pickle=False) as z:data.append({k:z[k].copy() for k in z.files})
    diff=[{s:angle_deg(d[f'v2_{s}_rotation_matrix'],d[f'v3_{s}_rotation_matrix']) for s in ('raw','smoothed')} for d in data]
    step=[{f'{m}_{s}':steps_deg(d[f'{m}_{s}_rotation_matrix']) for m in ('v2','v3') for s in ('raw','smoothed')} for d in data]
    pair=[angle_deg(d['thumb_ip_common_gripper_rotation_camera'],d['index_dip_common_gripper_rotation_camera']) for d in data]
    def upper(values):
        a=np.concatenate([v.ravel() for v in values]);a=a[np.isfinite(a)]
        return max(1.,float(a.max())*1.09)
    maxdiff=upper([v for ds in diff for v in ds.values()]);maxstep=upper([v for ds in step for v in ds.values()]);maxpair=upper(pair)
    fig,axes=plt.subplots(3,len(data),figsize=(16.5,11.8),squeeze=False)
    fig.subplots_adjust(left=.06,right=.935,bottom=.135,top=.84,hspace=.49,wspace=.31)
    for col,(path,d,diffs,steps,pairs) in enumerate(zip(paths,data,diff,step,pair)):
        a,b,c=axes[:,col];t=d['time_s']
        a.plot(t,diffs['raw'],color='#5b3e8e',lw=1.4)
        a.plot(t,diffs['smoothed'],color='#5b3e8e',ls='--',lw=1.5)
        a.set_ylim(0,maxdiff);a.set_ylabel('V3 vs V2 angle (deg)')
        a.set_title(f'Clip {col+1} / {path.parent.name.split("_")[2]}\nRaw median {np.nanmedian(diffs["raw"]):.2f} deg; max {np.nanmax(diffs["raw"]):.2f} deg',fontsize=12)
        for method,color in (('v2',V2),('v3',V3)):
            for stage,ls in (('raw','-'),('smoothed','--')):
                b.plot(t,steps[f'{method}_{stage}'],color=color,ls=ls,lw=1.2,alpha=.9)
        b.set_ylim(0,maxstep);b.set_ylabel('Rotation step (deg/frame)')
        b.set_title('Saved attitude change between adjacent frames',fontsize=11)
        c.plot(t,pairs,color='#ad495c',lw=1.5);c.set_ylim(0,maxpair)
        c.set_ylabel('Two-joint separation (deg)',color='#ad495c');c.tick_params(axis='y',colors='#ad495c')
        c.set_title('Thumb IP vs index DIP / common rest basis',fontsize=11)
        opening=c.twinx();opening.plot(t,d['gripper_open_raw'],color='#999999',lw=1.1)
        opening.set_ylim(-.04,1.04);opening.set_yticks([0,.5,1]);opening.set_ylabel('Raw open fraction',color='#777777');opening.tick_params(axis='y',colors='#777777',labelsize=9)
        for axis in (a,b,c):
            axis.set_xlim(float(t[0]),float(t[-1]));axis.set_xlabel('Time (s)');axis.grid(alpha=.22);axis.tick_params(labelsize=9)
    handles=[Line2D([],[],color=V2,label='V2 palm-derived'),Line2D([],[],color=V3,label='V3 two-joint mean'),Line2D([],[],color='#5b3e8e',label='V2/V3 angle'),Line2D([],[],color='#ad495c',label='Joint separation')]
    handles += [Line2D([],[],color='#444444',ls=ls,label=label) for ls,label in (('-','Raw'),('--','Smoothed'))]
    fig.legend(handles=handles,loc='upper center',bbox_to_anchor=(.5,.91),ncol=6,frameon=False,fontsize=10)
    fig.suptitle('WiLoR V2 / V3: same position and opening, different gripper attitude\nV3 = shortest-geodesic midpoint of thumb-IP and index-DIP global joint attitudes in one common rest gripper basis.',fontsize=14,y=.98)
    fig.text(.5,.077,'All episodes share vertical ranges. Rotation angle is the SO(3) geodesic distance; curves use saved timestamps.',ha='center',fontsize=10)
    fig.text(.5,.053,'Joint attitude is inferred from MANO, not measured by depth. Differences are not accuracy errors; no robot TCP calibration or attitude ground truth.',ha='center',fontsize=10)
    output.parent.mkdir(parents=True,exist_ok=True)
    for suffix in ('.png','.pdf'):fig.savefig(output.with_suffix(suffix),dpi=180,bbox_inches='tight',facecolor='white')
    plt.close(fig);print(output.with_suffix('.png'));print(output.with_suffix('.pdf'))


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--input-root',type=Path,default=ROOT/'new_data/wilor_four_anchor_v3');p.add_argument('--output',type=Path)
    a=p.parse_args();plot(a.input_root,a.output or a.input_root/'wilor_four_anchor_v3_attitude')


if __name__=='__main__':main()
