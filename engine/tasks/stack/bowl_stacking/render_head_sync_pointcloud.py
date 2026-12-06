"""Build a synchronized RGB-D and waypoint comparison of HEAD and MuJoCo replay."""
import argparse
import base64
import json
from pathlib import Path
import zlib

import cv2
import h5py
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from export_failure_pointcloud import (AXES, CFG, CHAINS, camera_project, draw_line, draw_point,
                                      gripper_segments)
from fixed_lower_replay import DESTINATION
from new_skill_1118_remote_runtime import plain, read, sample, sha, transform, write
from palm_follow_replay import RUN
from render_head_sync_replay import DATA, SAMPLES, Review

OUT = DESTINATION/'head_sync_pointcloud'
STEP_M = .00025
OPEN = (164,138,255)
CLOSED = (255,164,80)
ACTUAL = (101,244,155)
HAND = (70,223,236)
JAW = (255,226,139)
CURRENT = (255,99,112)


def backproject(depth, rgb, intrinsic, camera, focus, limits):
    optical, colors, pixels, local = sample(depth,rgb,intrinsic,focus,*limits)
    coordinates = transform(camera,optical)
    reconstructed = transform(np.linalg.inv(camera),coordinates)
    image = reconstructed[:,:2]/reconstructed[:,2,None]*intrinsic.diagonal()[:2]+intrinsic[:2,2]
    np.testing.assert_allclose(image,pixels[:,::-1],atol=2e-4,rtol=0)
    np.testing.assert_array_equal(colors,rgb[pixels[:,0],pixels[:,1]])
    return coordinates, colors, local


def pack(points, colors, local):
    raw = np.rint(points/STEP_M)
    assert np.max(np.abs(raw),initial=0)<32768
    quantized = raw.astype('<i2')
    np.testing.assert_allclose(quantized*STEP_M,points,atol=STEP_M/2+1e-12,rtol=0)
    payload = zlib.compress(quantized.tobytes()+colors.tobytes(),level=4)
    return dict(count=len(points),local=local,data=base64.b64encode(payload).decode('ascii'))


def gripper_centerlines(model, data):
    wrist, palm = [data.geom(name).xpos.copy() for name in ('wrist','palm')]
    lines = [[wrist,palm]]
    for name in ('left_finger','right_finger'):
        geom = data.geom(name)
        direction = geom.xmat.reshape(3,3)[:,1]*model.geom(name).size[1]
        start,end = geom.xpos-direction,geom.xpos+direction
        lines.extend(([palm,start],[start,end]))
    return np.asarray(lines)


class PointcloudReview(Review):
    def clip_clouds(self, item, *, full=False, preview=False):
        name = item['episode']
        trace = read(DESTINATION/'physical_replay'/f'{name}.npz')
        n = len(trace['frame_index'])
        np.testing.assert_array_equal(trace['frame_index'],np.arange(n))
        d = self.rig.scene.data
        g = int(self.rig.model.joint('gripper_free').qposadr[0])
        sim_tcp = trace['qpos'][:,g:g+3]
        command = trace['source_T_marker_grasp']
        phase = trace['source_grasp_state']
        fit_path = RUN/'nn_v5_stage'/name/'nn_v5/episodes'/name/'nn_v5_stereo_fit.npz'
        with np.load(fit_path,allow_pickle=False) as fit:
            np.testing.assert_array_equal(fit['frame_index'],trace['frame_index'])
            np.testing.assert_array_equal(fit['zed_image_timestamp_ns'],trace['source_head_image_timestamp_ns'])
            skeleton = fit['keypoints_camera_m_standard21']
            fit_valid = fit['valid']
        with np.load(RUN/'hawor/head'/name/'hawor.npz',allow_pickle=False) as fit:
            np.testing.assert_array_equal(fit['frame_index'],trace['frame_index'])
            np.testing.assert_array_equal(fit['image_timestamp_ns'],trace['source_head_image_timestamp_ns'])
            alternate_skeleton = fit['joints_marker_m'][0]
            alternate_valid = fit['valid'][0]
        heights = 1000*(trace['qpos'][:,self.upper+2]-trace['qpos'][0,self.upper+2])
        with h5py.File(DATA/name/'episode.hdf5','r') as raw:
            metadata = json.loads(raw.attrs['metadata_json'])
            intrinsic = np.asarray(metadata['cameras']['head']['left']['K'])
            stream = raw['data/head_left_rgb']
            native_depth = raw['data/head_depth_m']
            for info,frame,pair in self.clip(item,full=full,overview=preview):
                row = frame['i']
                marker_from_camera = self.rig.cameras[0]
                camera_from_marker = np.linalg.inv(marker_from_camera)
                assert marker_from_camera.shape==(4,4)
                joints = skeleton[row] if fit_valid[row] else np.empty((0,3))
                fitted = transform(marker_from_camera,joints) if len(joints) else None
                rgbs = (stream[row],pair[:,320:,:])
                current = self.rig.hand_pose(d)
                np.testing.assert_allclose(current[:3,3],sim_tcp[row],atol=1e-10,rtol=0)
                jaw = gripper_centerlines(self.rig.model,d)
                sim_focus = transform(camera_from_marker,jaw.reshape(-1,3))
                renderer = self.rig.scene.renderer
                try:
                    renderer.enable_depth_rendering()
                    rendered_depth = renderer.render().copy()
                finally:
                    renderer.disable_depth_rendering()
                _, surfaces = self.rig.scene.class_mask()
                rendered_depth[~surfaces] = np.nan
                limits_real,limits_sim = ((18000,13500),(16000,12000)) if preview else ((2350,1500),(2200,1250))
                real=backproject(native_depth[row],rgbs[0],intrinsic,marker_from_camera,joints,limits_real)
                simulated=backproject(rendered_depth,rgbs[1],self.rig.all_k[0],marker_from_camera,sim_focus,limits_sim)
                frame.update(world_to_head=camera_from_marker,hand=fitted,
                             hawor=alternate_skeleton[row] if alternate_valid[row] else None,
                             command=command[row],executed=current,
                             virtual_gripper=gripper_segments(command[row],int(phase[row]),True,CFG),
                             replay_gripper=jaw)
                info.update(K=intrinsic,
                            image_size=[stream.shape[2],stream.shape[1]],
                            reference_view=camera_from_marker,
                            trace=dict(command_xyz=command[:,:3,3],actual_xyz=sim_tcp,closed=phase,
                                       sim_lift_mm=np.round(heights,2)))
                yield info,frame,(real,simulated)


def paint_cloud(frame, cloud, info, is_real, width=649, height=274):
    points, colors, local = cloud
    canvas = np.full((height,width,3),(8,15,25),np.uint8)
    center = frame['command'][:3,3]
    def project(values):
        uv, depth = camera_project(values,frame['world_to_head'],info['K'],center,width,height,orbit=True)
        return uv,depth
    uv,z = project(points)
    keep = np.flatnonzero((z>.03)&np.isfinite(uv).all(1)&(uv>=-2).all(1)&(uv<[width+2,height+2]).all(1))
    for i in keep[np.argsort(-z[keep])]:
        x,y = np.rint(uv[i]).astype(int)
        cv2.circle(canvas,(x,y),2 if i<local else 1,tuple(int(v) for v in colors[i]),-1)
    path = info['trace']
    lower=max(0,frame['i']-28)
    upper=min(info['source_frames']-1,frame['i']+28)
    if not is_real:
        draw_line(canvas,path['actual_xyz'][lower:upper+1],project,ACTUAL,2)
    for j in range(lower,upper):
        draw_line(canvas,path['command_xyz'][j:j+2],project,CLOSED if path['closed'][j+1] else OPEN,
                  2 if is_real else 1,dashed=not is_real)
    if is_real and frame['hand'] is not None:
        for chain in CHAINS:
            segment=frame['hand'][chain]
            draw_line(canvas,segment,project,(13,30,42),6)
            draw_line(canvas,segment,project,HAND,2)
        for joint in frame['hand']:
            draw_point(canvas,joint,project,HAND,2)
    pose,links = ((frame['command'],frame['virtual_gripper']) if is_real else
                  (frame['executed'],frame['replay_gripper']))
    for a,b in links:
        draw_line(canvas,(a,b),project,JAW,2,dashed=is_real)
    for axis,color in enumerate(AXES):
        draw_line(canvas,[pose[:3,3],pose[:3,3]+.045*pose[:3,axis]],project,color,2)
    draw_point(canvas,pose[:3,3],project,(8,15,25),7)
    draw_point(canvas,pose[:3,3],project,CURRENT,4)
    return Image.fromarray(canvas)


def overview(review, clips, font_path):
    image = Image.new('RGB',(1376,1132),'#09111c')
    draw = ImageDraw.Draw(image)
    def text(x,y,value,size,color='#edf5ff'):
        draw.text((x,y),value,fill=color,font=ImageFont.truetype(str(font_path),size),anchor='lt')
    text(32,23,'叠碗 replay · 同帧点云和轨迹',35)
    text(32,76,'手掌跟随 · 固定下碗 · 桌面 marker 坐标系',20,'#a8c0d9')
    text(32,116,'真实 HEAD 实测点云',21,'#dcecff')
    text(695,116,'同帧相机位姿 · MuJoCo 深度点云',21,'#97edd3')
    for index,item in enumerate(clips):
        info,frame,clouds = next(review.clip_clouds(item,preview=True))
        y = 157+314*index
        text(32,y,f'{info["id"]}  ·  {info["label"]}  ·  第 {frame["i"]} 帧',19,'#b9cee5')
        for side,cloud in enumerate(clouds):
            image.paste(paint_cloud(frame,cloud,info,side==0),(32+661*side,y+30))
    text(34,1100,'青色手骨架 · 紫色开爪路径 · 橙色闭爪路径 · 绿色仿真实际路径 · 黄线夹爪骨架 · 红点当前中心',16,'#b9cee5')
    temp=OUT/'head_replay_pointcloud_overview.partial'
    image.save(temp,format='JPEG',quality=94,subsampling=0)
    temp.replace(OUT/'head_replay_pointcloud_overview.jpg')


def gallery(review, queue, template):
    clips = []
    count = 0
    for item in queue:
        short = item['episode'].split('_')[2]
        full = short in SAMPLES
        frames = []
        meta = None
        for info,frame,(real,sim) in review.clip_clouds(item,full=full):
            if meta is None:
                meta=info
            frame.update(real=pack(*real),simulation=pack(*sim))
            frames.append(frame)
        assert meta is not None and frames
        assert len(meta['trace']['command_xyz'])==meta['source_frames']
        meta['frames']=frames
        clips.append(meta)
        count += len(frames)
        print(f'{short} paired point clouds {len(frames)}/{meta["source_frames"]}',flush=True)
    name='head_replay_pointcloud.html'
    start,end = template.read_text().split('POINTCLOUD_REPLAY_PAYLOAD')
    destination=OUT/name
    temp=destination.with_suffix('.partial')
    with temp.open('w') as f:
        f.write(start)
        json.dump(plain(clips),f,ensure_ascii=False,allow_nan=False,separators=(',',':'))
        f.write(end)
    temp.replace(destination)
    return dict(rendered_frames=count,clips=len(clips),whole_clips=sum(c['full'] for c in clips),
                source_path_points=sum(c['source_frames'] for c in clips),
                per_clip=[dict(id=c['id'],focus=c['focus'],markers=c['markers'],frames=len(c['frames']),
                               source_frames=c['source_frames']) for c in clips])


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--font',type=Path,required=True)
    p.add_argument('--template',type=Path)
    args=p.parse_args()
    OUT.mkdir(exist_ok=True)
    assert OUT.resolve()==OUT
    source=DESTINATION/'comparison.json'
    report=json.loads(source.read_text())
    assert report['episodes']==50 and report['fixed']['success']==20
    scene=DESTINATION/'scene'
    assert sha(scene/'scene.xml')==report['fixed_scene_sha256']
    index={r['episode'].split('_')[2]:r for r in report['rows']}
    review=PointcloudReview(scene)
    try:
        if not args.template:
            overview(review,[index[key] for key in SAMPLES],args.font)
        else:
            keys=(*SAMPLES,*(k for k in sorted(index) if k not in SAMPLES))
            result=gallery(review,[index[k] for k in keys],args.template)
            names=('head_replay_pointcloud_overview.jpg','head_replay_pointcloud.html')
            write(OUT/'head_replay_pointcloud_validation.json',dict(status='passed',camera='head',
                  real_depth='original native optical depth',simulation_depth='MuJoCo depth at matching HEAD pose',
                  point_quantization_m=STEP_M,synchronized_source_ids_and_timestamps=True,
                  point_reprojection_verified=True,replay_report_sha256=sha(source),
                  files={name:sha(OUT/name) for name in names},**result))
            print(json.dumps({k:v for k,v in result.items() if k!='per_clip'}),flush=True)
    finally:
        review.close()


if __name__=='__main__':
    main()
