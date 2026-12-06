#!/usr/bin/env python3
"""Scientific plots of saved V1 fingertip / V2 distal-segment centers."""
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
METHODS = ('v1_raw','v2_raw','v1_smoothed','v2_smoothed')
LABELS = ('V1 fingertip / raw','V2 distal segment / raw','V1 fingertip / smoothed','V2 distal segment / smoothed')
COLORS = ('#ce770b','#087f8c','#ce770b','#087f8c')
AXIS_COLORS = ('#cc3344','#27884f','#306fb8')


def plot(input_root, output):
    paths = sorted(input_root.glob('episode_*/center_comparison.npz'))
    if not paths:
        raise ValueError('No V2 center comparison files')
    data = []
    for path in paths:
        with np.load(path,allow_pickle=False) as z:
            data.append({k:z[k].copy() for k in z.files})
    allpoints = np.concatenate([d[f'{m}_xyz_m'] for d in data for m in METHODS])
    finite = allpoints[np.isfinite(allpoints).all(axis=1)]
    minimum,maximum = finite.min(axis=0),finite.max(axis=0)
    span = np.maximum(maximum-minimum,.04)
    lo,hi = (minimum+maximum)/2-span*.57,(minimum+maximum)/2+span*.57
    offsets = [d[f'v2_{s}_xyz_m']-d[f'v1_{s}_xyz_m'] for d in data for s in ('raw','smoothed')]
    delta = np.concatenate(offsets)*1000
    axismax = max(1.,float(np.nanmax(np.abs(delta)))*1.13)
    normmax = max(1.,float(np.nanmax(np.linalg.norm(delta,axis=1)))*1.13)
    fig = plt.figure(figsize=(16.8,12.8))
    fig.subplots_adjust(left=.055,right=.945,bottom=.135,top=.85,hspace=.47,wspace=.28)
    ncols = len(paths)
    for col,(path,d) in enumerate(zip(paths,data),1):
        ax = fig.add_subplot(3,ncols,col,projection='3d')
        ad = fig.add_subplot(3,ncols,ncols+col)
        an = fig.add_subplot(3,ncols,2*ncols+col)
        for method,color in zip(METHODS,COLORS):
            xyz = d[f'{method}_xyz_m']
            style = '--' if method.endswith('smoothed') else '-'
            ax.plot(xyz[:,0],xyz[:,2],-xyz[:,1],color=color,lw=1.1,alpha=.78,ls=style)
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
        valid = int(np.isfinite(d['v2_raw_xyz_m']).all(axis=1).sum())
        ax.set_title(f'Clip {col} / {name}: {valid}/{len(d["time_s"])} valid',fontsize=12,pad=12)
        for stage,ls in (('raw','-'),('smoothed','--')):
            delta = (d[f'v2_{stage}_xyz_m']-d[f'v1_{stage}_xyz_m'])*1000
            for j,c in enumerate(AXIS_COLORS):
                ad.plot(d['time_s'],delta[:,j],color=c,ls=ls,lw=1.4,alpha=.9)
            an.plot(d['time_s'],np.linalg.norm(delta,axis=1),color='#7355a1',ls=ls,lw=1.55,alpha=.9)
        ad.axhline(0,color='#999999',lw=.6)
        ad.set_ylabel('V2 - V1 XYZ (mm)');ad.set_ylim(-axismax,axismax)
        ad.set_title('Center definition offset: X / Y / Z',fontsize=11)
        an.set_ylabel('V2 - V1 distance (mm)',color='#7355a1');an.set_ylim(0,normmax)
        an.tick_params(axis='y',colors='#7355a1')
        ar = an.twinx()
        ar.plot(d['time_s'],d['gripper_open_raw'],color='#999999',lw=1.0,alpha=.8)
        ar.set_ylim(-.04,1.04);ar.set_yticks([0,.5,1]);ar.set_ylabel('Raw open fraction',color='#777777')
        ar.tick_params(axis='y',colors='#777777',labelsize=9)
        median = np.nanmedian(np.linalg.norm((d['v2_raw_xyz_m']-d['v1_raw_xyz_m'])*1000,axis=1))
        an.set_title(f'Raw shift median: {median:.2f} mm | same opening',fontsize=11)
        for axis in (ad,an):
            axis.set_xlim(float(d['time_s'][0]),float(d['time_s'][-1]))
            axis.set_xlabel('Time (s)');axis.grid(alpha=.22);axis.tick_params(labelsize=9)
    handles = [Line2D([],[],color=c,lw=1.7,ls='--' if m.endswith('smoothed') else '-',label=l) for m,l,c in zip(METHODS,LABELS,COLORS)]
    fig.legend(handles=handles,loc='upper center',bbox_to_anchor=(.5,.925),ncol=4,frameon=False,fontsize=11)
    delta_handles = [Line2D([],[],color=c,lw=1.5,label=l) for c,l in zip(AXIS_COLORS,('Delta X','Delta Y','Delta Z'))]
    delta_handles += [Line2D([],[],color='#444444',lw=1.5,ls=ls,label=l) for ls,l in (('-','Raw offset'),('--','Smoothed offset'))]
    fig.legend(handles=delta_handles,loc='lower center',bbox_to_anchor=(.5,.025),ncol=5,frameon=False,fontsize=10)
    fig.suptitle('Four-anchor depth fusion: fingertip center V1 / distal-segment center V2\nSame depth translation; shared stage rotation and continuous opening.',fontsize=15,y=.982)
    fig.text(.5,.074,'V2 = mean(thumb tip, thumb IP, index tip, index DIP). All 3D panels share view and ranges; offset panels share ranges.',ha='center',fontsize=10)
    fig.text(.5,.052,'Center offset varies with hand articulation. This is not measured error or calibrated gripper-pad thickness; no 3D ground truth.',ha='center',fontsize=10)
    output.parent.mkdir(parents=True,exist_ok=True)
    for suffix in ('.png','.pdf'):
        fig.savefig(output.with_suffix(suffix),dpi=180,bbox_inches='tight',facecolor='white')
    plt.close(fig)
    print(output.with_suffix('.png'));print(output.with_suffix('.pdf'))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input-root',type=Path,default=ROOT/'new_data/wilor_four_anchor_v2')
    p.add_argument('--output',type=Path)
    a = p.parse_args()
    plot(a.input_root,a.output or a.input_root/'wilor_four_anchor_v2_paths')


if __name__=='__main__':
    main()
