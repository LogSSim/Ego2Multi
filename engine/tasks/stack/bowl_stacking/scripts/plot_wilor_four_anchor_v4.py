#!/usr/bin/env python3
"""Scientific plots of saved V3 distal-segment / V4 IP-DIP joint centers."""
from __future__ import annotations
import argparse
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
METHODS=('v3_raw','v4_raw','v3_smoothed','v4_smoothed')
LABELS=('V3 distal segment / raw','V4 IP-DIP center / raw','V3 distal segment / smoothed','V4 IP-DIP center / smoothed')
COLORS=('#ce770b','#087f8c','#ce770b','#087f8c')
AXIS_COLORS=('#cc3344','#27884f','#306fb8')


def plot(input_root,output):
    paths=sorted(input_root.glob('episode_*/center_comparison.npz'))
    if not paths:raise ValueError('No V4 center comparison files')
    data=[]
    for path in paths:
        with np.load(path,allow_pickle=False) as z:data.append({k:z[k].copy() for k in z.files})
    allpoints=np.concatenate([d[f'{m}_xyz_m'] for d in data for m in METHODS])
    finite=allpoints[np.isfinite(allpoints).all(axis=1)]
    minimum,maximum=finite.min(axis=0),finite.max(axis=0);span=np.maximum(maximum-minimum,.04)
    lo,hi=(minimum+maximum)/2-span*.57,(minimum+maximum)/2+span*.57
    offsets=[d[f'v4_{s}_xyz_m']-d[f'v3_{s}_xyz_m'] for d in data for s in ('raw','smoothed')]
    delta=np.concatenate(offsets)*1000
    axismax=max(1.,float(np.nanmax(np.abs(delta)))*1.13)
    normmax=max(1.,float(np.nanmax(np.linalg.norm(delta,axis=1)))*1.13)
    maxstep=max(1.,float(max(np.nanmax(np.linalg.norm(np.diff(d[f'{m}_xyz_m'],axis=0),axis=1))*1000 for d in data for m in METHODS))*1.1)
    fig=plt.figure(figsize=(16.8,16.3))
    fig.subplots_adjust(left=.055,right=.945,bottom=.105,top=.87,hspace=.53,wspace=.30)
    ncols=len(paths)
    for col,(path,d) in enumerate(zip(paths,data),1):
        ax=fig.add_subplot(4,ncols,col,projection='3d');ad=fig.add_subplot(4,ncols,ncols+col)
        an=fig.add_subplot(4,ncols,2*ncols+col);astep=fig.add_subplot(4,ncols,3*ncols+col)
        for method,color in zip(METHODS,COLORS):
            xyz=d[f'{method}_xyz_m'];style='--' if method.endswith('smoothed') else '-'
            ax.plot(xyz[:,0],xyz[:,2],-xyz[:,1],color=color,lw=1.1,alpha=.78,ls=style)
            astep.plot(d['time_s'][1:],np.linalg.norm(np.diff(xyz,axis=0),axis=1)*1000,color=color,lw=1.1,alpha=.8,ls=style)
        ax.set_xlim(lo[0],hi[0]);ax.set_ylim(lo[2],hi[2]);ax.set_zlim(-hi[1],-lo[1]);ax.set_box_aspect(span[[0,2,1]])
        ax.view_init(elev=24,azim=-58)
        for axis in (ax.xaxis,ax.yaxis,ax.zaxis):axis.set_major_locator(MaxNLocator(nbins=4))
        ax.set_xlabel('Camera X (m)',labelpad=8);ax.set_ylabel('Camera Z (m)',labelpad=8);ax.set_zlabel('-Camera Y (m)',labelpad=8);ax.tick_params(labelsize=9)
        name=path.parent.name.split('_')[2];valid=int(np.isfinite(d['v4_raw_xyz_m']).all(axis=1).sum())
        ax.set_title(f'Clip {col} / {name}: {valid}/{len(d["time_s"])} valid',fontsize=12,pad=12)
        for stage,ls in (('raw','-'),('smoothed','--')):
            shift=(d[f'v4_{stage}_xyz_m']-d[f'v3_{stage}_xyz_m'])*1000
            for j,c in enumerate(AXIS_COLORS):ad.plot(d['time_s'],shift[:,j],color=c,ls=ls,lw=1.4,alpha=.9)
            an.plot(d['time_s'],np.linalg.norm(shift,axis=1),color='#7355a1',ls=ls,lw=1.55,alpha=.9)
        ad.axhline(0,color='#999999',lw=.6);ad.set_ylabel('V4 - V3 XYZ (mm)');ad.set_ylim(-axismax,axismax);ad.set_title('Center definition offset: X / Y / Z',fontsize=11)
        an.set_ylabel('V4 - V3 distance (mm)',color='#7355a1');an.set_ylim(0,normmax);an.tick_params(axis='y',colors='#7355a1')
        ar=an.twinx();ar.plot(d['time_s'],d['gripper_open_raw'],color='#999999',lw=1.,alpha=.8)
        ar.set_ylim(-.04,1.04);ar.set_yticks([0,.5,1]);ar.set_ylabel('Raw open fraction',color='#777777');ar.tick_params(axis='y',colors='#777777',labelsize=9)
        median=np.nanmedian(np.linalg.norm((d['v4_raw_xyz_m']-d['v3_raw_xyz_m'])*1000,axis=1))
        an.set_title(f'Raw shift median: {median:.2f} mm | same opening',fontsize=11)
        astep.set_ylim(0,maxstep);astep.set_ylabel('Position step (mm / frame)');astep.set_title('Position step: orange V3 / cyan V4',fontsize=11)
        for axis in (ad,an,astep):
            axis.set_xlim(float(d['time_s'][0]),float(d['time_s'][-1]));axis.set_xlabel('Time (s)');axis.grid(alpha=.22);axis.tick_params(labelsize=9)
    handles=[Line2D([],[],color=c,lw=1.7,ls='--' if m.endswith('smoothed') else '-',label=l) for m,l,c in zip(METHODS,LABELS,COLORS)]
    fig.legend(handles=handles,loc='upper center',bbox_to_anchor=(.5,.93),ncol=4,frameon=False,fontsize=11)
    delta_handles=[Line2D([],[],color=c,lw=1.5,label=l) for c,l in zip(AXIS_COLORS,('Delta X','Delta Y','Delta Z'))]
    delta_handles += [Line2D([],[],color='#444444',lw=1.5,ls=ls,label=l) for ls,l in (('-','Raw'),('--','Smoothed'))]
    fig.legend(handles=delta_handles,loc='lower center',bbox_to_anchor=(.5,.022),ncol=5,frameon=False,fontsize=10)
    fig.suptitle('Four-anchor depth fusion: distal-segment center V3 / IP-DIP joint center V4\nSame depth translation; shared stage joint-midpoint rotation and continuous opening.',fontsize=15,y=.975)
    fig.text(.5,.063,'V3 = mean(thumb tip, thumb IP, index tip, index DIP). V4 = mean(thumb IP, index DIP). Shared 3D views and ranges.',ha='center',fontsize=10)
    fig.text(.5,.044,'Center offset and position step are between saved definitions, not measured error or calibrated gripper-pad thickness; no 3D truth.',ha='center',fontsize=10)
    output.parent.mkdir(parents=True,exist_ok=True)
    for suffix in ('.png','.pdf'):fig.savefig(output.with_suffix(suffix),dpi=180,bbox_inches='tight',facecolor='white')
    plt.close(fig);print(output.with_suffix('.png'));print(output.with_suffix('.pdf'))


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--input-root',type=Path,default=ROOT/'new_data/wilor_four_anchor_v4');p.add_argument('--output',type=Path)
    a=p.parse_args();plot(a.input_root,a.output or a.input_root/'wilor_four_anchor_v4_paths')


if __name__=='__main__':main()
