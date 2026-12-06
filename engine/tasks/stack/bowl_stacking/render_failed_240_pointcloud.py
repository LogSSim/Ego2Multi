"""Export synchronized real and simulated point clouds from the 240 ms replay audit."""
import argparse
import json
from pathlib import Path

import h5py
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from export_failure_pointcloud import CFG, gripper_segments
from fixed_lower_replay import DESTINATION
from new_skill_1118_remote_runtime import plain, read, sha, transform, write
from palm_follow_replay import RUN
from render_head_sync_pointcloud import STEP_M, backproject, gripper_centerlines, pack, paint_cloud
from render_head_sync_replay import DATA, Review


SWEEP = DESTINATION/'gripper_hardware_sweep'
OUT = DESTINATION/'failure_240ms_pointcloud'
BASE = 'baseline'
LABELS = {BASE:'原长指垫', 'robotiq_pad':'Robotiq 指垫接触面', 'panda_pad':'Panda 指垫接触面',
          'force_4n':'原长指垫 · 每指 4 N', 'pair_060':'原长指垫 · 摩擦 0.60'}
COMPARE = ('104244','105530','103906','104312','103019','103125')
PRIMARY_MOVIE = '105530'
STILLS = ('104244','105530','103906')


def stage(row):
    if row['result']['success']:
        return '叠碗成功'
    if not row['result']['lifted']:
        return '未稳定抬起'
    if row['forces']['dropped_to_table_before_open']:
        return '松爪前掉回桌面'
    return '已抬起 · 未叠稳'


def orientation_degrees(q):
    return np.degrees(np.arccos(np.clip(1.-2.*(q[...,1]**2+q[...,2]**2),-1.,1.)))


class Renderer:
    def __init__(self, profile, report):
        scene = SWEEP/profile/'scene'
        assert sha(scene/'scene.xml')==report['scene_sha256']
        self.review = Review(scene)
        self.profile = profile
        self.rig = self.review.rig
        self.data = self.rig.scene.data
        model = self.rig.model
        self.upper = int(model.joint('upper_bowl_free').qposadr[0])
        self.lower = int(model.joint('lower_bowl_free').qposadr[0])
        self.hand = int(model.joint('gripper_free').qposadr[0])
        self.slides = [int(model.joint(f'{side}_slide').qposadr[0]) for side in ('left','right')]
        self.open_gap = abs(model.body('right_jaw').pos[0]-model.body('left_jaw').pos[0]) - sum(
            model.geom(f'{side}_finger').size[0] for side in ('left','right'))

    def start(self, row):
        result = row['result']
        self.rig.scene.set_distractors(result['distractors'],data=self.data)

    def shot(self, pose, base_height, camera, intrinsic, policy_intrinsic, dense):
        self.data.qpos[:] = pose
        self.rig.set_moving_head(camera,intrinsic,policy_intrinsic)
        rgb = self.rig.scene.rgb('head')
        renderer = self.rig.scene.renderer
        renderer.enable_depth_rendering()
        try:
            depth = renderer.render().copy()
        finally:
            renderer.disable_depth_rendering()
        _, surface = self.rig.scene.class_mask()
        depth[~surface] = np.nan
        actual = self.rig.hand_pose(self.data)
        np.testing.assert_allclose(actual[:3,3],pose[self.hand:self.hand+3],rtol=0.,atol=1e-10)
        jaw = gripper_centerlines(self.rig.model,self.data)
        cloud = backproject(depth,rgb,policy_intrinsic,camera,
                           transform(np.linalg.inv(camera),jaw.reshape(-1,3)),
                           (13200,10500) if dense else (2100,1120))
        height = (pose[self.upper+2]-base_height)*1000
        xy = (pose[self.upper:self.upper+2]-pose[self.lower:self.lower+2])*1000
        details = dict(executed=actual,replay_gripper=jaw,lift_mm=height,
                       bowl_tilt_deg=orientation_degrees(pose[self.upper+3:self.upper+7]),
                       bowl_offset_mm=np.linalg.norm(xy),jaw_gap_mm=1000*(self.open_gap+pose[self.slides].sum()))
        return details,cloud

    def close(self):
        self.review.close()


def frame_selection(trace, heights, report, short):
    action=trace['source_grasp_state']
    times=trace['source_head_image_timestamp_ns']
    close, = np.flatnonzero((action[1:]==1)&(action[:-1]==0))+1
    opened, = np.flatnonzero((action[1:]==0)&(action[:-1]==1))+1
    rise = np.flatnonzero((np.arange(len(action))>=close)&(np.arange(len(action))<opened)&(heights>=30.))
    lift = int(rise[0]) if len(rise) else int(np.argmax(heights))
    early = min(opened-1, int(np.searchsorted(times,times[close-1]+240_000_000)))
    after = min(opened-1, int(np.searchsorted(times,times[close-1]+400_000_000)))
    focus = after if not report['result']['lifted'] else opened-1
    if report['forces']['dropped_to_table_before_open'] and len(rise):
        lost = np.flatnonzero((np.arange(len(action))>lift)&(np.arange(len(action))<opened)&(heights<8.))
        if len(lost):
            focus = int(lost[0])
    markers = dict(preclose=close-1,close=close,early=early,after=after,lift=lift,open=opened,end=len(action)-1)
    keyframes = sorted({*markers.values(),opened-1,focus})
    frames = range(len(action)) if short==PRIMARY_MOVIE else keyframes
    return markers,int(focus),list(frames),set(keyframes)


def export_clip(short, selected, renderers, rows, gallery):
    source = rows[BASE][short]
    name = source['episode']
    action_file = DESTINATION/'actions'/name/'actions_marker_ours.npz'
    assert sha(action_file)==source['result']['source_actions_sha256']
    traces = {p:read(SWEEP/p/'physical_replay'/f'{name}.npz') for p in selected}
    baseline = traces[BASE]
    pts = baseline['source_T_marker_grasp']
    phase = baseline['source_grasp_state']
    n = len(phase)
    timestamps = baseline['source_head_image_timestamp_ns']
    np.testing.assert_array_equal(baseline['frame_index'],np.arange(n))
    for p,t in traces.items():
        for key in ('frame_index','source_head_image_timestamp_ns','source_T_marker_grasp','source_grasp_state','initial_objects'):
            np.testing.assert_array_equal(t[key],baseline[key])
        assert t['qpos'].shape==(n,renderers[p].rig.model.nq) and np.isfinite(t['qpos']).all()
        assert rows[p][short]['result']['source_actions_sha256']==source['result']['source_actions_sha256']
        renderers[p].start(rows[p][short])
    start_heights = {p:t['qpos'][0,renderers[p].upper+2] for p,t in traces.items()}
    h = (baseline['qpos'][:,renderers[BASE].upper+2]-start_heights[BASE])*1000
    markers,focus,frame_ids,alt_keys = frame_selection(baseline,h,source,short)
    fit_file = RUN/'nn_v5_stage'/name/'nn_v5/episodes'/name/'nn_v5_stereo_fit.npz'
    with np.load(fit_file,allow_pickle=False) as fit:
        np.testing.assert_array_equal(fit['frame_index'],baseline['frame_index'])
        np.testing.assert_array_equal(fit['zed_image_timestamp_ns'],timestamps)
        hand,hand_valid = fit['keypoints_camera_m_standard21'],fit['valid']
    catalog = {}
    for p,t in traces.items():
        index = renderers[p].hand
        row = rows[p][short]
        f = row['forces']
        catalog[p] = dict(label=LABELS[p],outcome=stage(row),success=row['result']['success'],
                          lifted=row['result']['lifted'],max_lift_mm=row['result']['max_lift_mm'],
                          peak_one_pad_n=f['measured_pad_normal_peak_one_pad_400ms_n'],
                          pre_open_offset_mm=1000*f['pre_open']['horizontal_offset_m'],
                          actual_xyz=t['qpos'][:,index:index+3])
    frames = []
    with h5py.File(DATA/name/'episode.hdf5','r') as raw, h5py.File(RUN/'observations'/f'{name}.h5','r') as obs:
        stream = raw['data/head_left_rgb']
        depth = raw['data/head_depth_m']
        metadata = json.loads(raw.attrs['metadata_json'])
        K = np.asarray(metadata['cameras']['head']['left']['K'])
        policy_K = obs['K'][:]
        assert obs.attrs['source_camera']=='head'
        np.testing.assert_array_equal(obs['head_image_timestamp_ns'][:],timestamps)
        np.testing.assert_array_equal(obs['frame_index'][:],baseline['frame_index'])
        raw_info = [json.loads(row) for row in raw['frames']]
        np.testing.assert_array_equal([r['index'] for r in raw_info],baseline['frame_index'])
        np.testing.assert_array_equal([r['head']['image_timestamp_ns'] for r in raw_info],timestamps)
        np.testing.assert_allclose(policy_K,np.array([[.25,0,-.375],[0,.25,-.375],[0,0,1]])@K,rtol=0.,atol=1e-9)
        cameras = obs['T_marker_head'][:]
        calibration = read(RUN/'baseline/episodes'/name/'head/geometry.npz')
        np.testing.assert_allclose(cameras,np.linalg.inv(calibration['T_head_marker']),atol=1e-9,rtol=0.)
        size = [stream.shape[2],stream.shape[1]]
        clip = dict(id=short,label=stage(source),variants=catalog,source_frames=n,focus=focus,
                    markers=markers, K=K,image_size=size,command_xyz=pts[:,:3,3],closed=phase)
        for i in frame_ids:
            camera = cameras[i]
            joints = hand[i] if hand_valid[i] else np.empty((0,3))
            frame = dict(i=i,time_s=(timestamps[i]-timestamps[0])/1e9,closed=bool(phase[i]),
                         world_to_head=np.linalg.inv(camera),hand=transform(camera,joints) if len(joints) else None,
                         command=pts[i],virtual_gripper=gripper_segments(pts[i],int(phase[i]),True,CFG),variants={})
            real = backproject(depth[i],stream[i],K,camera,joints,(2320,1300))
            frame['real'] = pack(*real)
            for p,t in traces.items():
                if p!=BASE and i not in alt_keys:
                    continue
                detail, cloud = renderers[p].shot(t['qpos'][i],start_heights[p],camera,K,policy_K,False)
                frame['variants'][p] = dict(**detail,cloud=pack(*cloud))
            if short in STILLS and i==focus:
                large_real = backproject(depth[i],stream[i],K,camera,joints,(16200,11000))
                detail, large_sim = renderers[BASE].shot(baseline['qpos'][i],start_heights[BASE],camera,K,policy_K,True)
                image_frame = {**frame,**detail}
                image_info = {**clip,'trace':dict(actual_xyz=catalog[BASE]['actual_xyz'],command_xyz=clip['command_xyz'],closed=phase)}
                gallery[short] = (paint_cloud(image_frame,large_real,image_info,True),
                                  paint_cloud(image_frame,large_sim,image_info,False),focus,detail)
            frames.append(frame)
        clip['frames']=frames
        destination = OUT/'data'/f'{short}.json'
        temp = destination.with_suffix('.partial')
        temp.write_text(json.dumps(plain(clip),ensure_ascii=False,separators=(',',':'),allow_nan=False))
        temp.replace(destination)
    sim_frames = {p:sum(p in frame['variants'] for frame in frames) for p in selected}
    print(json.dumps(dict(id=short,stage=stage(source),real=len(frames),sim=sim_frames),ensure_ascii=False),flush=True)
    return dict(id=short,label=stage(source),source_frames=n,head_frames=len(frames),simulation_frames=sim_frames,
                success=source['result']['success'],lifted=source['result']['lifted'],sha256=sha(destination))


def render_overview(stills, font):
    image=Image.new('RGB',(1376,1102),'#09111c')
    draw=ImageDraw.Draw(image)
    def text(x,y,value,size,fill='#edf5ff'):
        draw.text((x,y),value,fill=fill,font=ImageFont.truetype(str(font),size),anchor='lt')
    text(32,22,'240 ms 闭爪 · 失败点云回放',33)
    text(32,69,'真实 HEAD 实测点云 · 手骨架',20,'#dcecff')
    text(693,69,'同帧 MuJoCo 点云 · 实际夹爪',20,'#97edd3')
    titles={'104244':'未稳定抬起','105530':'松爪前掉回桌面','103906':'已抬起 · 未叠稳'}
    for index,short in enumerate(STILLS):
        left,right,frame,values=stills[short]
        y=113+320*index
        text(32,y,f'{short}  ·  {titles[short]}  ·  第 {frame} 帧  ·  上碗高度变化 {values["lift_mm"]:.1f} mm',20,'#c7dff4')
        image.paste(left,(32,y+35)); image.paste(right,(693,y+35))
    text(32,1077,'青色手骨架 · 紫色开爪路径 · 橙色闭爪路径 · 绿色仿真实际路径 · 黄线夹爪骨架',16,'#b9cee5')
    temp=OUT/'overview.partial'
    image.save(temp,format='JPEG',quality=94,subsampling=0)
    temp.replace(OUT/'overview.jpg')


def main(font):
    assert OUT.resolve()==OUT
    (OUT/'data').mkdir(parents=True,exist_ok=True)
    reports = {p:json.loads((SWEEP/p/'summary.json').read_text()) for p in LABELS}
    assert len({r['baseline_sha256'] for r in reports.values()})==1
    assert all(r['episodes']==50 and r['close_ramp_ms']==240 and r['source_actions_and_timestamps_match'] for r in reports.values())
    base_report=reports[BASE]
    assert base_report['success']==27 and base_report['lifted']==45
    rows = {p:{r['episode'].split('_')[2]:r for r in summary['rows']} for p,summary in reports.items()}
    common = [short for short,r in rows[BASE].items() if not r['result']['success']]
    selected = [*COMPARE,*(short for short in sorted(common) if short not in COMPARE)]
    assert len(common)==23 and len(selected)==24
    renderers = {}
    gallery = {}
    try:
        for p,r in reports.items():
            renderers[p] = Renderer(p,r)
        clips = [export_clip(short,LABELS if short in COMPARE else (BASE,),renderers,rows,gallery) for short in selected]
        render_overview(gallery,font)
        manifest = dict(status='complete',camera='head',point_quantization_m=STEP_M,close_ramp_ms=240,
                        claims=dict(baseline_failed=23,baseline_failed_to_lift=5,baseline_lifted_but_failed=18),
                        comparison_ids=COMPARE,full_source_baseline=PRIMARY_MOVIE,
                        synchronized_pose_depth_and_source_frame=True,
                        report_digests={p:sha(SWEEP/p/'summary.json') for p in LABELS},
                        overview_sha256=sha(OUT/'overview.jpg'),clips=clips)
        write(OUT/'manifest.json',manifest)
        print(json.dumps(dict(clips=len(clips),pointcloud_frames=sum(r['head_frames'] for r in clips),
                              sim_frames=sum(sum(r['simulation_frames'].values()) for r in clips))),flush=True)
    finally:
        for r in reversed(list(renderers.values())):
            r.close()


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--font',type=Path,required=True)
    main(parser.parse_args().font)
