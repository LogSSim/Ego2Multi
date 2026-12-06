#!/usr/bin/env python3
"""Scientific comparison of saved palm-anchor fusion XYZ and support counts."""
from __future__ import annotations
import argparse
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
METHODS = ('baseline','multi','smooth')
LABELS = {'baseline':'Existing fusion (raw)', 'multi':'6 palm anchors (raw)', 'smooth':'6 palm anchors (XYZ smoothed)'}
COLORS = {'baseline':'#2371b5','multi':'#b78611','smooth':'#ac2b73'}


def masked_xyz(data, method):
    if method == 'smooth':
        xyz, valid = data['multi_xyz_smoothed_m'].copy(), data['multi_valid']
    else:
        xyz, valid = data[f'{method}_xyz_m'].copy(), data[f'{method}_valid']
    xyz[~valid] = np.nan
    return xyz


def plot(input_root, output):
    paths = sorted(input_root.glob('episode_*/palm_anchor_fusion.npz'))
    if not paths:
        raise ValueError('No palm-anchor fusion files')
    data = []
    for path in paths:
        with np.load(path,allow_pickle=False) as z:
            data.append({k:z[k].copy() for k in z.files})
    allpoints = np.concatenate([masked_xyz(d,method) for d in data for method in METHODS])
    finite = allpoints[np.isfinite(allpoints).all(axis=1)]
    minimum,maximum = finite.min(axis=0),finite.max(axis=0)
    span = np.maximum(maximum-minimum,.04)
    lo,hi = (minimum+maximum)/2 - span*.57,(minimum+maximum)/2 + span*.57
    fig = plt.figure(figsize=(16.6,12.5))
    fig.subplots_adjust(left=.055,right=.945,bottom=.125,top=.86,hspace=.45,wspace=.30)
    ncols = len(paths)
    for col,(path,d) in enumerate(zip(paths,data),1):
        ax = fig.add_subplot(3,ncols,col,projection='3d')
        az = fig.add_subplot(3,ncols,ncols+col)
        aq = fig.add_subplot(3,ncols,2*ncols+col)
        counts = []
        for method in METHODS:
            xyz = masked_xyz(d,method)
            good = np.isfinite(xyz).all(axis=1)
            counts.append(int(good.sum()))
            style = '--' if method == 'smooth' else '-'
            ax.plot(xyz[:,0],xyz[:,2],-xyz[:,1],color=COLORS[method],lw=1.3,alpha=.86,ls=style)
            ax.scatter(xyz[good,0],xyz[good,2],-xyz[good,1],color=COLORS[method],s=5,alpha=.75,depthshade=False)
            az.plot(d['time_s'],xyz[:,2],color=COLORS[method],lw=1.45,ls=style,alpha=.9)
            az.scatter(d['time_s'][good],xyz[good,2],color=COLORS[method],s=7,alpha=.75)
        ax.set_xlim(lo[0],hi[0]);ax.set_ylim(lo[2],hi[2]);ax.set_zlim(-hi[1],-lo[1])
        ax.set_box_aspect(span[[0,2,1]])
        ax.view_init(elev=24,azim=-58)
        for axis in (ax.xaxis,ax.yaxis,ax.zaxis):
            axis.set_major_locator(MaxNLocator(nbins=4))
        ax.set_xlabel('Camera X (m)',labelpad=8)
        ax.set_ylabel('Camera Z (m)',labelpad=8)
        ax.set_zlabel('-Camera Y (m)',labelpad=8)
        ax.tick_params(labelsize=9)
        name = path.parent.name.split('_')[2]
        ax.set_title(f'Clip {col} / {name}: 3D paths',fontsize=12,pad=12)
        az.set_title(f'Valid existing / multi / smooth: {counts[0]} / {counts[1]} / {counts[2]} of {len(d["time_s"])}',fontsize=10.5)
        az.set_ylabel('Optical Z (m)');az.set_ylim(lo[2],hi[2]);az.yaxis.set_major_locator(MaxNLocator(nbins=5))
        nlocal = d['anchor_depth_valid'].sum(axis=1)
        ninlier = d['anchor_inlier'].sum(axis=1)
        aq.step(d['time_s'],nlocal,where='mid',color='#777777',lw=1.2,label='Local-depth pass')
        aq.step(d['time_s'],ninlier,where='mid',color='#368841',lw=1.45,label='Offset inliers')
        invalid = ~d['multi_valid']
        aq.fill_between(d['time_s'],0,6.2,where=invalid,step='mid',color='#f4c7c7',alpha=.7,label='XYZ invalid')
        aq.set_ylim(-.25,6.25);aq.set_yticks([0,2,4,6]);aq.set_ylabel('Anchor count (of 6)')
        ar = aq.twinx()
        ar.plot(d['time_s'],d['quality_confidence'],color='#8064b0',lw=1.,alpha=.8,label='Fit score')
        ar.set_ylim(-.04,1.04);ar.set_yticks([0,.5,1]);ar.set_ylabel('Fit score',color='#8064b0')
        ar.tick_params(axis='y',colors='#8064b0',labelsize=9)
        aq.set_title('Depth support / consistency (not accuracy)',fontsize=10.5)
        for axis in (az,aq):
            axis.set_xlim(float(d['time_s'][0]),float(d['time_s'][-1]))
            axis.set_xlabel('Time (s)');axis.grid(alpha=.22);axis.tick_params(labelsize=9)
    handles = [Line2D([],[],color=COLORS[m],lw=1.7,ls='--' if m=='smooth' else '-',label=LABELS[m]) for m in METHODS]
    fig.legend(handles=handles,loc='upper center',bbox_to_anchor=(.5,.928),ncol=3,frameon=False,fontsize=12)
    support_handles = [Line2D([],[],color=c,lw=1.5,label=t) for c,t in (('#777777','Local-depth pass'),('#368841','Offset inliers'),('#8064b0','Fit score (not probability)'),('#f4c7c7','Invalid XYZ background'))]
    fig.legend(handles=support_handles,loc='lower center',bbox_to_anchor=(.5,.019),ncol=4,frameon=False,fontsize=10)
    fig.suptitle('Palm-anchor depth + WiLoR relative fingertip geometry\nCommon raw WiLoR rotation and opening; only XYZ changes. No 3D ground truth.',fontsize=15,y=.984)
    fig.text(.5,.060,'All 3D panels share ranges and view; Z panels share range. Missing samples remain disconnected. Consistent depth may still belong to another surface.',ha='center',fontsize=10)
    output.parent.mkdir(parents=True,exist_ok=True)
    for suffix in ('.png','.pdf'):
        fig.savefig(output.with_suffix(suffix),dpi=180,bbox_inches='tight',facecolor='white')
    plt.close(fig)
    print(output.with_suffix('.png'));print(output.with_suffix('.pdf'))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input-root',type=Path,default=ROOT/'new_data/palm_anchor_fusion')
    p.add_argument('--output',type=Path)
    a=p.parse_args()
    plot(a.input_root,a.output or a.input_root/'palm_anchor_paths')


if __name__=='__main__':
    main()
