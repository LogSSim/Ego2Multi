"""Export the actual HEAD trajectory labels for an aligned waypoint review."""
import base64
import json
from pathlib import Path
import sys

import cv2
import h5py
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
from mpl_toolkits.mplot3d.art3d import Line3DCollection
import numpy as np

from bowls import initial_bowls
from new_skill_1118_remote_runtime import read, sha, write

RUN = Path('/opt/ego2multi/workspace/others/humanego/stack_bowls_20261130')
RAW = Path('/opt/ego2multi/workspace/data/humanego/stack_bowls_20261130')
SELECTED = RUN/'calibration120_wall4p5mm'
OUT = SELECTED/'waypoint_review'
EXAMPLES = (
    ('episode_20261130_103906_095321_246152', '姿态跳变', 'Closed pose jump', 80),
    ('episode_20261130_103041_341345_3b6ac9', '完成叠碗', 'Successful replay', 100),
    ('episode_20261130_103125_373818_d74eca', '动作缺帧', 'Interrupted action labels', 59),
)
OPEN, CLOSED, INVALID = '#167688', '#be651f', '#747c85'
AXIS = ('#e05a4f', '#1f9f75', '#3678d1')
RADIUS_MM = 60.
TOOL_MM = 38.


def uv(points, camera, intrinsic):
    world=np.asarray(points,float).reshape(-1,3)
    values=world@camera[:3,:3].T+camera[:3,3]
    with np.errstate(divide='ignore',invalid='ignore'):
        xy=values[:,:2]/values[:,2,None]*[intrinsic[0,0],intrinsic[1,1]]+intrinsic[:2,2]
    xy[values[:,2]<.025]=np.nan
    return xy


def finite_rows(values, decimals):
    result=[]
    for row in np.round(values,decimals):
        result.append(row.tolist() if np.isfinite(row).all() else None)
    return result


def case(name, label, title, focus):
    path=RUN/'actions'/name/'actions_marker_ours.npz'
    actions=read(path)
    obj_path=RUN/'object_tracks'/f'{name}.npz'
    track=read(obj_path)
    geom=read(RUN/'baseline'/'episodes'/name/'head/geometry.npz')
    path_capture=RAW/name/'episode.hdf5'
    with h5py.File(path_capture,'r') as file:
        source=[json.loads(row) for row in file['frames']]
        np.testing.assert_array_equal(actions['frame_index'],[r['index'] for r in source])
        np.testing.assert_array_equal(actions['head_image_timestamp_ns'],[r['head']['image_timestamp_ns'] for r in source])
        head_crop=file['data/head_left_rgb'][focus].copy()
    np.testing.assert_array_equal(track['frame_index'],actions['frame_index'])
    np.testing.assert_array_equal(track['head_image_timestamp_ns'],actions['head_image_timestamp_ns'])
    np.testing.assert_array_equal(geom['head_image_timestamp_ns'],actions['head_image_timestamp_ns'])
    position=actions['position_marker_m']*1000
    valid=actions['action_valid'].astype(bool)
    usable_position=actions['position_valid'].astype(bool)
    rotation=actions['rotation_matrix'].astype(float)
    assert np.isfinite(rotation[valid]).all() and np.isfinite(position[valid]).all()
    np.testing.assert_allclose(actions['T_marker_grasp'][valid,:3,3]*1000,position[valid],rtol=0,atol=1.e-8)
    np.testing.assert_array_equal(actions['T_marker_grasp'][valid,:3,:3],rotation[valid])
    position[~usable_position]=np.nan
    grip=actions['grasp_state'].astype(int)
    ms=(actions['head_image_timestamp_ns']-actions['head_image_timestamp_ns'][0])/1e6

    angle=np.full(len(ms),np.nan)
    ids=np.flatnonzero(valid[1:]&valid[:-1])+1
    trace=np.einsum('ijk,ijk->i',rotation[ids],rotation[ids-1])
    angle[ids]=np.rad2deg(np.arccos(np.clip((trace-1)/2,-1,1)))
    upper_lower=1000*initial_bowls(track['T_marker_object'],track['object_valid'])[:,:3,3]
    projects=np.full((len(ms),8),np.nan)
    w,h=head_crop.shape[1],head_crop.shape[0]
    for i in np.flatnonzero(usable_position&geom['head_marker_valid']):
        start=position[i]
        if valid[i]:
            world=np.vstack([start,start[None]+TOOL_MM*rotation[i].T])
        else:
            world=np.tile(start,(4,1))
        projects[i]=(uv(world/1000,geom['T_head_marker'][i],geom['K_head'])/[w,h]).ravel()

    replay=json.loads((SELECTED/'physical_replay'/f'{name}.json').read_text())
    assert replay['source_actions_sha256']==sha(path)
    assert replay['object_track_sha256']==sha(obj_path)
    assert replay['scene_xml_sha256']==sha(SELECTED/'scene/scene.xml')
    info=dict(id=name[17:23], episode=name, label=label, title=title, focus=focus,
              frame=actions['frame_index'].astype(int).tolist(), milliseconds=np.rint(ms).astype(int).tolist(),
              xyz=finite_rows(position,2),
              rotation=finite_rows(np.where(valid[:,None,None],rotation,np.nan).reshape(-1,9),5),
              binary=grip.tolist(), valid=valid.tolist(),
              tip_gap_mm=np.round(actions['orientation_tip_gap_m']*1000,1),
              step_turn_deg=np.round(angle,1), projection=finite_rows(projects,5),
              bowl_rims_mm=np.round(upper_lower,1),
              replay_span=[replay['first_source_row'],replay['exclusive_stop_row']],
              valid_count=int(valid.sum()),path_sha256=replay['source_actions_sha256'])
    return info, dict(position=position, rotation=rotation, angle=angle, valid=valid, grip=grip,
                      camera=geom['T_head_marker'][focus], intrinsic=geom['K_head'], raw=head_crop,
                      bowls=upper_lower, source=path_capture)


def visible_tool(ax, pos, rotation, *, alpha=1., linestyle='-', length=TOOL_MM):
    for k in range(3):
        end=pos+rotation[:,k]*length
        ax.plot(*np.stack([pos,end]).T,color=AXIS[k],alpha=alpha,linestyle=linestyle,lw=2.3)


def figure(cases):
    fig=plt.figure(figsize=(14.5,8.3),facecolor='#ffffff')
    spec=fig.add_gridspec(2,3,left=.052,right=.978,top=.888,bottom=.067,
                         wspace=.12,hspace=.025,height_ratios=[1.2,1.])
    fig.text(.052,.943,'Extracted robot waypoints',fontsize=23,weight='bold',color='#182a32')
    fig.text(.97,.945,'HEAD captures / tabletop marker frame',fontsize=11,color='#586871',ha='right')
    fig.legend(handles=[
        Line2D([0],[0],color=OPEN,lw=2,label='Open'),Line2D([0],[0],color=CLOSED,lw=2,label='Closed'),
        Line2D([0],[0],color=INVALID,lw=1.2,ls='--',label='Position available, action invalid'),
        Line2D([0],[0],color='#394953',ls=':',lw=1.2,label='Observed initial bowl rim'),
    ],loc='lower left',bbox_to_anchor=(.047,.012),frameon=False,ncol=4,fontsize=10)
    for column,(info,d) in enumerate(cases):
        ax=fig.add_subplot(spec[0,column],projection='3d',proj_type='ortho')
        pos,valid,grip=d['position'],d['valid'],d['grip']
        continuous=(np.diff(info['milliseconds'])<=120)&np.isfinite(pos[:-1]).all(1)&np.isfinite(pos[1:]).all(1)
        segments=np.stack([pos[:-1],pos[1:]],axis=1)
        good=continuous&valid[:-1]&valid[1:]
        for mask,color,style in ((good&(grip[1:]==0),OPEN,'solid'),(good&(grip[1:]==1),CLOSED,'solid'),
                                 (continuous&~good,INVALID,'dashed')):
            if not mask.any():
                continue
            lines=Line3DCollection(segments[mask],colors=color,linestyles=style,linewidths=2.3 if style=='solid' else 1)
            ax.add_collection3d(lines)
        for i,color in [(0,'#53636c'),(1,'#748087')]:
            center=d['bowls'][i]
            theta=np.linspace(0,2*np.pi,81)
            ax.plot(center[0]+RADIUS_MM*np.cos(theta),center[1]+RADIUS_MM*np.sin(theta),
                    np.full(len(theta),center[2]),color=color,linestyle=':',linewidth=1.25)
            ax.text(*center,('lower' if i==0 else 'upper'),ha='center',va='center',fontsize=8,color=color)
        chosen=info['focus']
        if valid[chosen]:
            visible_tool(ax,pos[chosen],d['rotation'][chosen])
        if info['id']=='103906':
            visible_tool(ax,pos[79],d['rotation'][79],alpha=.6,linestyle='--')
        if np.isfinite(pos[chosen]).all():
            ax.scatter(*pos[chosen],s=19,color='#111f23',depthshade=False)
        vals=pos[np.isfinite(pos).all(1)]
        low=np.minimum(vals.min(0),np.min(d['bowls']-[60,60,0],axis=0))
        high=np.maximum(vals.max(0),np.max(d['bowls']+[60,60,0],axis=0))
        ax.set_xlim(low[0]-16,high[0]+16)
        ax.set_ylim(low[1]-16,high[1]+16)
        ax.set_zlim(min(-8,low[2]-3),high[2]+12)
        ax.set_box_aspect([high[0]-low[0]+32,high[1]-low[1]+32,max(120.,high[2]+23)])
        ax.view_init(28,-65)
        ax.set_xlabel('X (mm)',labelpad=0)
        ax.set_ylabel('Y (mm)',labelpad=0)
        ax.set_zlabel('Z (mm)',labelpad=0)
        ax.xaxis.set_major_locator(MaxNLocator(nbins=4))
        ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
        ax.zaxis.set_major_locator(MaxNLocator(nbins=5))
        ax.tick_params(axis='both',labelsize=8,pad=0)
        ax.set_title(f"{info['id']}   {info['title']}",loc='left',fontsize=12,weight='bold',color='#263a43')
        screen=fig.add_subplot(spec[1,column])
        preview=cv2.resize(d['raw'],(640,360),interpolation=cv2.INTER_AREA)
        scale=np.array([640/d['raw'].shape[1],360/d['raw'].shape[0]])
        neighbors=range(max(0,chosen-12),min(len(pos),chosen+13))
        u=uv(pos[list(neighbors)]/1000,d['camera'],d['intrinsic'])*scale
        for j,row in enumerate(list(neighbors)[1:],1):
            if np.isfinite(u[j-1:j+1]).all():
                col=(22,118,136) if not grip[row] else (190,101,31)
                if not(valid[row-1] and valid[row]):
                    col=(116,124,133)
                cv2.line(preview,tuple(np.rint(u[j-1]).astype(int)),tuple(np.rint(u[j]).astype(int)),col,2,cv2.LINE_AA)
        for row in ([79,80] if info['id']=='103906' else [chosen]):
            if not np.isfinite(pos[row]).all():
                continue
            points=np.vstack([pos[row],pos[row]+TOOL_MM*d['rotation'][row].T]) if valid[row] else np.tile(pos[row],(4,1))
            pixels=uv(points/1000,d['camera'],d['intrinsic'])*scale
            if not np.isfinite(pixels).all():
                continue
            pix=np.rint(pixels).astype(int)
            cv2.circle(preview,tuple(pix[0]),4,(250,247,236),-1,cv2.LINE_AA)
            if valid[row]:
                for end,col in zip(pix[1:],[(226,76,59),(50,185,127),(57,118,237)]):
                    cv2.arrowedLine(preview,tuple(pix[0]),tuple(end),col,1 if row==79 else 2,cv2.LINE_AA,tipLength=.22)
        screen.imshow(preview)
        screen.set_xticks([])
        screen.set_yticks([])
        for spine in screen.spines.values():
            spine.set_visible(False)
        desc=f"HEAD frame {chosen}   |   " + ('closed' if grip[chosen] else 'open')
        if info['id']=='103906':
            desc+=f"   |   step 79 → 80: {d['angle'][80]:.1f}°"
        if not valid[chosen]:
            desc=f"HEAD frame {chosen}   |   missing rotation   |   replay stops at {info['replay_span'][1]-1}"
        screen.set_xlabel(desc,loc='left',color='#405760',fontsize=10,labelpad=5)
    fig.savefig(OUT/'waypoint_overview.jpg',dpi=150,pil_kwargs={'quality':93})
    plt.close(fig)


def sprite_payload(cases):
    width,height,cols=192,108,16
    tiles=[]
    for info,d in cases:
        stride=cols*width
        canvas=np.zeros(((len(info['frame'])+cols-1)//cols*height,stride,3),'u1')
        with h5py.File(d['source'],'r') as file:
            frames=file['data/head_left_rgb']
            for i,frame in enumerate(frames):
                y,x=(i//cols)*height,(i%cols)*width
                canvas[y:y+height,x:x+width]=cv2.resize(frame[:,:,::-1],(width,height),interpolation=cv2.INTER_AREA)
        tiles.append(canvas)
    for quality in (48,38,29,22,15):
        packed=[cv2.imencode('.webp',canvas,[cv2.IMWRITE_WEBP_QUALITY,quality]) for canvas in tiles]
        assert all(ok for ok,_ in packed)
        if sum(buf.size for _,buf in packed)<540_000:
            break
    assert sum(buf.size for _,buf in packed)<540_000
    for (info,_),(_,pack) in zip(cases,packed):
        info['head']=dict(width=width,height=height,columns=cols,
                          image='data:image/webp;base64,'+base64.b64encode(pack).decode('ascii'))


if __name__=='__main__':
    OUT.mkdir(exist_ok=True)
    cases=[case(*args) for args in EXAMPLES]
    figure(cases)
    print('Static waypoint preview available',flush=True)
    if '--overview-only' in sys.argv:
        sys.exit(0)
    sprite_payload(cases)
    write(OUT/'waypoint_data.json',[info for info,_ in cases])
    print(json.dumps([dict(id=info['id'],frames=len(info['frame']),valid=info['valid_count'],
                          focus=info['focus']) for info,_ in cases]),flush=True)

