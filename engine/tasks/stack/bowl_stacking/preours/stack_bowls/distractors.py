"""Locate the recorded distractors and reuse textured RoboCasa 365 assets."""
from __future__ import annotations

import argparse
from copy import deepcopy
import hashlib
from pathlib import Path
import sys
from xml.etree import ElementTree as ET

import cv2
import numpy as np

from geometry import optical_points

ASSET_ROOT = Path('/opt/ego2multi/workspace/data/robocasa365_online_assets_20261022/assets/objects/aigen_objs')
KINDS = ('grapes','teapot')


def spatial_points(rgb, depth, intrinsic, marker_camera, name):
    hue,saturation,value=cv2.split(cv2.cvtColor(rgb,cv2.COLOR_RGB2HSV))
    if name=='grapes':
        selected=((hue>=155)|(hue<13))&(saturation>=53)&(value<132)&(value>24)
    else:
        selected=(hue>=94)&(hue<=118)&(saturation>=35)&(value>57)
    mask=cv2.morphologyEx(selected.astype('u1'),cv2.MORPH_CLOSE,np.ones((9,9),'u1'))
    mask=cv2.morphologyEx(mask,cv2.MORPH_OPEN,np.ones((5,5),'u1'))
    _,labels,info,_=cv2.connectedComponentsWithStats(mask)
    choices=[]
    for idx in np.argsort(info[1:,cv2.CC_STAT_AREA])[-6:]+1:
        if info[idx,cv2.CC_STAT_AREA]<380:
            continue
        yy,xx=np.where((labels==idx)&np.isfinite(depth)&(depth>.12)&(depth<1.5))
        if len(yy)<260:
            continue
        step=max(1,len(yy)//3200)
        pts=optical_points(depth,yy[::step],xx[::step],intrinsic,marker_camera)
        good=((pts>=np.array([-.57,-.22,.011]))&(pts<=np.array([.06,.59,.16]))).all(1)
        if np.count_nonzero(good)<.55*len(pts):
            continue
        pts=pts[good]
        xy=np.median(pts[:,:2],axis=0)
        offsets=pts[:,:2]-xy
        _,axes=np.linalg.eigh(np.cov(offsets.T))
        long=axes[:,-1]
        axes=axes[:,::-1]
        spans=np.diff(np.quantile(offsets@axes,[.025,.975],axis=0),axis=0)[0]
        height=np.quantile(pts[:,2],.95)
        if not .036 < spans[0] < .23 or not .016 < spans[1] < .14:
            continue
        if name=='grapes' and (spans[0]<.062 or height>.092):
            continue
        if name=='teapot' and (height<.033 or height>.15):
            continue
        quality=len(pts)
        yaw=np.arctan2(long[1],long[0])%np.pi
        choices.append((quality,np.array([*xy,yaw,*spans,height],float)))
    return None if not choices else max(choices,key=lambda item:item[0])[1]


def fit_distractors(images, transforms, intrinsic, limit=10):
    """Use the unobstructed initial frames in the recorded HEAD image."""
    accum={name:[] for name in KINDS}
    for i, (rgb,depth) in enumerate(images):
        if i>=limit:
            break
        if not np.isfinite(transforms[i]).all():
            continue
        for name in KINDS:
            candidate=spatial_points(rgb,depth,intrinsic,transforms[i],name)
            if candidate is not None:
                accum[name].append(candidate)
    observed={}
    for name in KINDS:
        if len(accum[name]) < 3:
            continue
        values=np.stack(accum[name])
        median=np.median(values,axis=0)
        consistent=np.linalg.norm(values[:,:2]-median[:2],axis=1)<=.036
        if np.count_nonzero(consistent)<3:
            continue
        values=values[consistent]
        median=np.median(values,axis=0)
        yaw2=np.angle(np.mean(np.exp(2j*values[:,2])))
        observed[name]=dict(xy_m=median[:2].tolist(),yaw_rad=float((yaw2/2)%np.pi),
                            visible_xy_span_m=median[3:5].tolist(),height_p95_m=float(median[5]),
                            contributing_frames=len(values))
    return observed


def asset_spec(directory):
    path=directory/'model.xml'
    obj=ET.parse(path).getroot()
    mesh_nodes={node.attrib['name']:node for node in obj.findall('./asset/mesh')}
    materials={node.attrib['name']:node for node in obj.findall('./asset/material')}
    images={node.attrib['name']:node for node in obj.findall('./asset/texture')}
    body=obj.find(".//body[@name='object']")
    visual=next(node for node in body.findall('geom') if node.get('material') is not None and node.get('mesh'))
    material=materials[visual.attrib['material']]
    texture=images[material.attrib['texture']]
    bbox=body.find("geom[@name='reg_bbox']")
    box_pos=np.fromstring(bbox.attrib['pos'],sep=' ')
    box_size=np.fromstring(bbox.attrib['size'],sep=' ')
    collision=[node for node in body.findall('geom')
               if node.get('mesh') and node is not visual and node.get('contype','1')=='1']
    return mesh_nodes,visual,material,texture,collision,box_pos,box_size


def install(asset, world, directory, name, xy, yaw, length, height, destination=None,
            *, width=None, add_collision=True, mocap=True, match_color=None):
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'ego_scene_v1'))
    from model import element,quat,yaw_rotation
    meshes,visual,material,texture,collision,box_pos,box_size=asset_spec(directory)
    selected=[visual,*collision] if add_collision else [visual]
    long=int(np.argmax(box_size[:2]))
    if width is None:
        factor=length/(2*box_size[long]) if name=='grapes' else height/(2*box_size[2])
        factors=np.repeat(factor,3)
    else:
        target=np.array([width,width,height],float)
        target[long]=length
        factors=target/(2*box_size)
    phi=yaw-long*np.pi/2
    base=np.r_[xy, (.001-(box_pos[2]-box_size[2])*factors[2])]
    rotation=yaw_rotation(phi)
    local_center=box_pos*factors
    base[:2]-=rotation[:2,:2]@local_center[:2]
    kwargs=dict(mocap='true') if mocap else {}
    body=element(world,'body',name=f'prop_{name}',pos=base,quat=quat(rotation),**kwargs)
    payload=hashlib.sha256()
    filenames=[]

    def get_file(relative):
        source=(directory/relative).resolve()
        if not source.is_relative_to(directory.resolve()):
            raise ValueError(f'Invalid asset path {relative}')
        content=source.read_bytes()
        payload.update(content)
        filenames.append(relative)
        if destination is None:
            return str(source)
        copied=destination/f'{name}/{relative}'
        copied.parent.mkdir(parents=True,exist_ok=True)
        copied.write_bytes(content)
        return f'{name}/{relative}'

    texture=deepcopy(texture)
    texture.set('file',get_file(texture.attrib['file']))
    texture.set('name',f'{name}_texture')
    asset.append(texture)
    material=deepcopy(material)
    material.set('name',f'{name}_material')
    material.set('texture',f'{name}_texture')
    material.set('specular','.16')
    if match_color is not None:
        material.set('rgba',' '.join(map(str,[*match_color,1.])))
    asset.append(material)
    for i,geo in enumerate(selected):
        mesh=deepcopy(meshes[geo.attrib['mesh']])
        mesh.set('file',get_file(mesh.attrib['file']))
        from scipy.spatial.transform import Rotation
        refquat=np.fromstring(mesh.get('refquat','1 0 0 0'),sep=' ')
        axes=np.abs(Rotation.from_quat(refquat[[1,2,3,0]]).as_matrix()).round()
        if not np.all(axes.sum(axis=0)==1) or not np.all(axes.sum(axis=1)==1):
            raise ValueError(f'Mesh axis is not a quarter-turn: {mesh.attrib["name"]}')
        scale=np.fromstring(mesh.get('scale','1 1 1'),sep=' ')*(axes.T@factors)
        mesh.set('scale',' '.join(map(str,scale)))
        key=f'{name}_prop_mesh_{i}'
        mesh.set('name',key)
        asset.append(mesh)
        if i==0:
            element(body,'geom',name=f'{name}_prop_visual',type='mesh',mesh=key,
                    material=material.attrib['name'],contype='0',conaffinity='0',group='1')
        else:
            element(body,'geom',name=f'{name}_prop_collision_{i}',type='mesh',mesh=key,
                    rgba='0 0 0 0',group='3',solref='.008 1',friction='.72 .004 .0005')
    return dict(name=name,asset=directory.name,source=str(directory),asset_files=filenames,
                asset_payload_sha256=payload.hexdigest(),scale_body_axes=factors.tolist(),
                initial_xyz_m=base.tolist(),initial_quat=quat(rotation).tolist(),
                scaled_bbox_size_m=(2*box_size*factors).tolist(),local_xyz_center_m=local_center.tolist(),
                yaw_offset_rad=-long*np.pi/2,collision_meshes=len(selected)-1)


def candidates(out):
    import mujoco
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'ego_scene_v1'))
    from model import camera_xml,element,look_at
    thumbnails=[]
    for name in KINDS:
        for directory in sorted((ASSET_ROOT/name).glob(name+'_*'),key=lambda p:int(p.name.rsplit('_',1)[-1])):
            root=ET.Element('mujoco')
            asset=element(root,'asset')
            world=element(root,'worldbody')
            visual=element(root,'visual')
            element(visual,'global',offwidth=350,offheight=220)
            element(visual,'headlight',active=1,ambient='.42 .42 .42',diffuse='.47 .47 .47', specular='.08 .08 .08')
            element(world,'geom',name='background',type='plane',size='1 1 .1',rgba='.57 .58 .58 1')
            height=.095
            length=.16
            install(asset,world,directory,name,[0,0],.45,length,height,add_collision=False,mocap=False)
            C=look_at(np.array([.18,-.24,.23]),np.array([0,0,.042]))
            K=np.array([[325,0,175],[0,325,100],[0,0,1]])
            camera_xml(world,'cam',C,K,(350,220))
            model=mujoco.MjModel.from_xml_string(ET.tostring(root,encoding='unicode'))
            data=mujoco.MjData(model);mujoco.mj_forward(model,data)
            with mujoco.Renderer(model,width=350,height=220) as renderer:
                renderer.update_scene(data,camera='cam')
                thumb=renderer.render().copy()
            cv2.putText(thumb,directory.name,(8,22),cv2.FONT_HERSHEY_SIMPLEX,.57,(15,15,15),2)
            thumbnails.append(thumb)
    thumbnails.extend([np.zeros_like(thumbnails[0])]*((-len(thumbnails))%4))
    grid=np.vstack([np.hstack(thumbnails[i:i+4]) for i in range(0,len(thumbnails),4)])
    if not cv2.imwrite(str(out),grid[:,:,::-1]):
        raise IOError(out)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--candidates',type=Path,required=True)
    candidates(p.parse_args().candidates)
