"""Render and publish the exact HEAD point clouds and action labels for four failures."""
import argparse
import base64
import json
from pathlib import Path
import zlib

import cv2
import h5py
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from new_skill_1118_remote_runtime import read, sample, sha, transform, write
from preprocess.EmbodimentCleanRGB import CleanRGBConfig

RUN = Path('/opt/ego2multi/workspace/others/humanego/stack_bowls_20261130')
RAW = Path('/opt/ego2multi/workspace/data/humanego/stack_bowls_20261130')
SELECTED = RUN/'calibration120_wall4p5mm'
OUT = SELECTED/'failure_pointcloud'
EXAMPLES = [
    ('episode_20261130_103906_095321_246152', '闭合后姿态跳变', 80),
    ('episode_20261130_103125_373818_d74eca', '闭合后动作缺帧', 59),
    ('episode_20261130_102933_702153_69fc83', '闭合后夹不起', 58),
    ('episode_20261130_103610_899957_8b3004', '松爪后仍接触', 148),
]
SCALE = .00025
CHAINS = ([0, 1, 2, 3, 4], [0, 5, 6, 7, 8], [0, 9, 10, 11, 12],
          [0, 13, 14, 15, 16], [0, 17, 18, 19, 20])
CFG = CleanRGBConfig()
COLORS = dict(open=(155, 130, 246), closed=(247, 156, 66), invalid=(165, 179, 200),
              skeleton=(78, 231, 240), gripper=(255, 230, 134), point=(246, 92, 102))
AXES = ((255, 106, 105), (85, 234, 132), (116, 177, 255))

def gripper_segments(pose, state, valid, config):
    if not valid:
        return None
    # Match the HumanEgo virtual gripper rendered on the training RGB.
    half_width = (config.gripper_closed_m if state else config.gripper_open_m) / 2
    finger, root = config.gripper_finger_length_m, config.gripper_root_depth_m
    local = [[0, -finger-root, 0], [-half_width, -finger, 0],
             [half_width, -finger, 0], [-half_width, 0, 0], [half_width, 0, 0]]
    points = transform(pose, local)
    return points[[[0, 1], [0, 2], [1, 3], [2, 4]]]


def encoded(payload):
    return base64.b64encode(payload).decode('ascii')


def jpeg(rgb, quality):
    ok, value = cv2.imencode('.jpg', cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR),
                             [cv2.IMWRITE_JPEG_QUALITY, quality])
    assert ok
    return 'data:image/jpeg;base64,' + encoded(value)


def subset(path, keys):
    with np.load(path, allow_pickle=False) as data:
        return {key: data[key] for key in keys}


class Clip:
    def __init__(self, name, label=None, focus=None):
        self.name, self.label, self.focus = name, label, focus
        self.source = RAW/name/'episode.hdf5'
        self.observation = RUN/'observations'/f'{name}.h5'
        camera = RUN/'baseline/episodes'/name/'head'
        actions = RUN/'actions'/name/'actions_marker_ours.npz'
        self.raw = read(camera/'normal/actions_marker_raw.npz')
        self.normal = read(camera/'normal.npz')
        self.ours = read(actions)
        self.geom = read(camera/'geometry.npz')
        self.fit = subset(RUN/'nn_v5_stage'/name/'nn_v5/episodes'/name/'nn_v5_stereo_fit.npz',
                          ['frame_index', 'zed_image_timestamp_ns', 'valid', 'keypoints_camera_m_standard21'])
        self.hawor = subset(RUN/'hawor/head'/name/'hawor.npz',
                            ['frame_index', 'image_timestamp_ns', 'valid', 'T_camera_marker', 'joints_marker_m'])
        self.replay_path = SELECTED/'physical_replay'/f'{name}.json'
        self.replay = json.loads(self.replay_path.read_text())
        assert not self.replay['success']
        assert self.replay['source_actions_sha256'] == sha(actions)
        assert self.replay['object_track_sha256'] == sha(RUN/'object_tracks'/f'{name}.npz')
        assert self.replay['scene_xml_sha256'] == sha(SELECTED/'scene/scene.xml')
        self.index = self.ours['frame_index']
        self.stamps = self.ours['head_image_timestamp_ns']
        self.K = self.geom['K_head']
        for data, key in [(self.raw, 'head_image_timestamp_ns'), (self.normal, 'head_image_timestamp_ns'),
                          (self.geom, 'head_image_timestamp_ns'), (self.fit, 'zed_image_timestamp_ns'),
                          (self.hawor, 'image_timestamp_ns')]:
            np.testing.assert_array_equal(data['frame_index'], self.index)
            np.testing.assert_array_equal(data[key], self.stamps)
        np.testing.assert_allclose(self.hawor['T_camera_marker'], self.geom['T_head_marker'],
                                   rtol=0, atol=1e-10, equal_nan=True)
        self.transforms = self.geom['T_head_marker']
        self.marker = self.geom['head_marker_valid']
        self.poses = self.ours['T_marker_grasp']
        self.valid = self.ours['action_valid'] & self.marker
        self.grasp = self.ours['grasp_state']
        self.tcp = self.ours['position_marker_m'].copy()
        self.tcp[~(self.marker & self.ours['position_valid'])] = np.nan
        self.turn = np.full(len(self.index), np.nan)
        ids = np.flatnonzero(self.valid[:-1] & self.valid[1:]) + 1
        rotations = self.poses[:, :3, :3]
        trace = np.einsum('ijk,ijk->i', rotations[ids], rotations[ids-1])
        self.turn[ids] = np.degrees(np.arccos(np.clip((trace-1)/2, -1, 1)))
        np.testing.assert_allclose(self.poses[self.valid, :3, 3], self.tcp[self.valid], rtol=0, atol=1e-10)
        self.stop = self.replay['exclusive_stop_row']
        self.first = self.replay['first_source_row']
        if focus is None:
            self.label, self.focus, self.note = self.representative_frame()
            return
        cases = {
            80: f'79 → 80 帧，旋转 {self.turn[focus]:.1f}°，中心只移动 '
                f'{1000*np.linalg.norm(self.tcp[focus]-self.tcp[focus-1]):.2f} mm',
            59: f'第 {focus} 帧指尖距 {1000*self.ours["orientation_tip_gap_m"][focus]:.1f} mm，回放停在上一帧',
            58: f'第 {focus} 帧闭合，整段最高抬升 {self.replay["max_lift_mm"]:.1f} mm',
            148: f'第 {focus} 帧发出开爪动作，回放结束时夹爪仍与上碗接触',
        }
        if focus == 148:
            assert self.replay['final_stack']['either_gripper_contact'] and self.replay['lifted']
        if focus == 59:
            assert int(self.index[self.stop]) == focus and not self.valid[focus]
        self.note = cases[focus]

    def changes(self, state):
        matching = self.ours['grasp_valid'][1:] & (self.grasp[:-1]==1-state) & (self.grasp[1:]==state)
        return (np.flatnonzero(matching)+1).tolist()

    def representative_frame(self):
        replay = self.replay
        if not replay['complete_grasp_cycle']:
            row = min(self.stop,len(self.index)-1)
            return ('回放未完成抓取周期', row,
                    f'实际播入 {replay["included_frame_count"]} / {len(self.index)} 帧，最后播入第 '
                    f'{self.index[self.stop-1]} 帧')
        if not replay['lifted']:
            row = next((i for i in self.changes(1) if self.first <= i < self.stop),self.first)
            return ('未稳定抬起', row,
                    f'第 {self.index[row]} 帧进入闭爪附近，仿真最高抬升 {replay["max_lift_mm"]:.1f} mm')
        row = next((i for i in self.changes(0) if self.first <= i < self.stop),self.stop-1)
        contact = replay['final_stack']['either_gripper_contact']
        label = '抬起后仍接触夹爪' if contact else '抬起后未稳定套叠'
        return label, row, f'仿真最高抬升 {replay["max_lift_mm"]:.1f} mm，{label}'

    def keyframes(self):
        rows = {self.focus, self.stop-1}
        if self.focus > 0:
            rows.add(self.focus-1)
        if self.first > 0:
            rows.add(self.first)
        if self.stop < len(self.index):
            rows.add(self.stop)
        for state in [1,0]:
            changes = self.changes(state)
            if changes:
                row = changes[0]
                rows.update([row-1,row])
        closed = np.where(self.grasp==1,self.turn,np.nan)
        if np.isfinite(closed).any():
            row = int(np.nanargmax(closed))
            rows.update([row-1,row])
        return sorted(rows)

    def check_capture(self, cap, obs):
        frame_meta = [json.loads(frame) for frame in cap['frames']]
        np.testing.assert_array_equal([f['index'] for f in frame_meta], self.index)
        np.testing.assert_array_equal([f['head']['image_timestamp_ns'] for f in frame_meta], self.stamps)
        metadata = json.loads(cap.attrs['metadata_json'])
        np.testing.assert_allclose(metadata['cameras']['head']['left']['K'], self.K, rtol=0, atol=1e-10)
        for key, reference in [('frame_index', self.index), ('head_image_timestamp_ns', self.stamps),
                               ('action_valid', self.ours['action_valid']), ('T_marker_grasp', self.poses)]:
            np.testing.assert_allclose(obs[key][:], reference, rtol=0, atol=1e-9, equal_nan=True)
        assert obs.attrs['source_camera'] == 'head'

    def capture_frame(self, cap, row, local_limit, scene_limit):
        native = cap['data/head_left_rgb'][row]
        depth = cap['data/head_depth_m'][row]
        joints = self.fit['keypoints_camera_m_standard21'][row] if self.fit['valid'][row] else np.empty((0,3))
        xyz, rgb, pixels, local = sample(depth, native, self.K, joints, local_limit, scene_limit)
        marker_valid = self.marker[row]
        if marker_valid:
            inverse = np.linalg.inv(self.transforms[row])
            xyz = transform(inverse, xyz)
            joints = transform(inverse, joints)
        np.testing.assert_array_equal(rgb, native[pixels[:, 0], pixels[:, 1]])
        return native, xyz, rgb, joints, local

    def payload(self, *, preview_only=False):
        result = []
        source_rows = self.keyframes() if preview_only else range(len(self.index))
        with h5py.File(self.source, 'r') as cap, h5py.File(self.observation, 'r') as obs:
            self.check_capture(cap, obs)
            shape = cap['data/head_depth_m'].shape
            for preview_row, row in enumerate(source_rows):
                local_limit, scene_limit = (2300,1600) if preview_only else (3200,2100)
                native, xyz, colors, joints, local = self.capture_frame(cap, row, local_limit, scene_limit)
                quantized = np.rint(xyz/SCALE)
                assert np.abs(quantized).max(initial=0) < 32768
                np.testing.assert_allclose(quantized*SCALE, xyz, rtol=0, atol=SCALE/2+1e-12)
                cloud = zlib.compress(quantized.astype('<i2').tobytes() + colors.tobytes(), level=4)
                rgb = cv2.resize(native, (480, 270), interpolation=cv2.INTER_AREA)
                # Use the stored training image for the optional right-panel view.
                frame = dict(row=preview_row, source_row=row, index=self.index[row],
                    time_s=(self.stamps[row]-self.stamps[0])/1e9,
                    marker_valid=self.marker[row], T_head_marker=self.transforms[row], point_count=len(xyz),
                    local_count=local, cloud=encoded(cloud), rgb=jpeg(rgb, 83), gripper=jpeg(obs['rgb'][row], 84),
                    grasp_state=self.grasp[row], grasp_valid=self.ours['grasp_valid'][row],
                    orientation_valid=self.ours['orientation_valid'][row], action_valid=self.valid[row],
                    turn_deg=self.turn[row], tip_gap_mm=self.ours['orientation_tip_gap_m'][row]*1000,
                    tcp=self.tcp[row], skeleton=joints if len(joints) else None,
                    grippers={}, replayed=self.first <= row < self.stop)
                if self.marker[row] and self.hawor['valid'][0, row]:
                    frame['hawor'] = self.hawor['joints_marker_m'][0, row]
                for key, action in [('raw', self.raw), ('baseline', self.normal), ('optimized', self.ours)]:
                    pose = action['T_marker_grasp'][row]
                    valid = bool(self.marker[row] and action['action_valid'][row])
                    frame[key] = pose if valid else None
                    frame['grippers'][key] = gripper_segments(pose, int(self.grasp[row]), valid, CFG)
                result.append(frame)
        replay_path = []
        if preview_only:
            for row in range(len(self.index)):
                pose = dict(tcp=self.tcp[row], action_valid=self.valid[row], grasp_state=self.grasp[row],
                            time_s=(self.stamps[row]-self.stamps[0])/1e9)
                for key, action in [('raw', self.raw), ('baseline', self.normal)]:
                    if self.marker[row] and action['action_valid'][row]:
                        pose[key] = action['T_marker_grasp'][row]
                replay_path.append(pose)
        view_row = self.focus
        if not self.marker[view_row]:
            valid_marker_rows = np.flatnonzero(self.marker)
            view_row = int(valid_marker_rows[np.argmin(abs(valid_marker_rows-view_row))])
        return dict(episode=self.name, label=self.label, note=self.note, focus=source_rows.index(self.focus),
                    frames=len(result), source_frames=len(self.index), source_last_index=int(self.index[-1]),
                    preview_only=preview_only, replay_path=replay_path,
                    frames_data=result, camera='HEAD', fps=15, K=self.K, image_size=[shape[2],shape[1]],
                    initial_T_head_marker=self.transforms[view_row],
                    marker_id=int(self.geom['reference_marker_id']),
                    marker_size_m=float(self.geom['marker_size_m']), replay_stop=self.stop,
                    source_action_sha256=self.replay['source_actions_sha256'],
                    scene_sha256=self.replay['scene_xml_sha256'])


def camera_project(points, view, intrinsic, anchor, width, height, orbit=False):
    camera = transform(view, np.asarray(points).reshape(-1, 3))
    center = transform(view, anchor)
    if orbit:
        yaw, pitch = .36, -.21
        y, p = np.cos(yaw), np.cos(pitch)
        s, q = np.sin(yaw), np.sin(pitch)
        rotate = np.array([[y, 0, s], [q*s, p, -q*y], [-p*s, q, p*y]])
        camera = (camera-center) @ rotate.T + center
    with np.errstate(divide='ignore', invalid='ignore'):
        uv = camera[:,:2] / camera[:,2,None] * [intrinsic[0,0], intrinsic[1,1]]
    offset = center[:2] / center[2] * [intrinsic[0,0], intrinsic[1,1]]
    return (uv-offset)*.46 + [width*.49, height*.54], camera[:,2]


def draw_line(canvas, points, projection, color, thickness, dashed=False):
    uv, depth = projection(points)
    for first, second, d1, d2 in zip(uv[:-1], uv[1:], depth[:-1], depth[1:]):
        if min(d1,d2) <= .03 or not np.isfinite([first,second]).all():
            continue
        if np.abs([first,second]).max() > 5000:
            continue
        stops = np.linspace(first, second, 9).astype(int) if dashed else np.array([first,second]).astype(int)
        for start, stop in zip(stops[::2], stops[1::2]):
            cv2.line(canvas, tuple(start), tuple(stop), color, thickness, cv2.LINE_AA)


def draw_point(canvas, position, projection, color, radius):
    uv, depth = projection(position)
    if depth[0] > .03 and np.isfinite(uv[0]).all() and np.abs(uv[0]).max() < 5000:
        cv2.circle(canvas, tuple(np.rint(uv[0]).astype(int)), radius, color, -1, cv2.LINE_AA)


def panel(clip, capture, row, width, height, cloud):
    raw, points, colors, joints, local = capture
    view = clip.transforms[row]
    anchor = clip.tcp[row]
    if not np.isfinite(anchor).all():
        anchor = joints[0]
    assert clip.marker[row] and np.isfinite(anchor).all()
    def project(values):
        return camera_project(values, view, clip.K, anchor, width, height, cloud)
    if cloud:
        canvas = np.full((height,width,3), (9, 17, 28), np.uint8)
        projected, z = project(points)
        keep = np.flatnonzero((z > .03) & np.isfinite(projected).all(1) &
                              (projected >= -2).all(1) & (projected < [width+2,height+2]).all(1))
        for i in keep[np.argsort(-z[keep])]:
            x, y = np.rint(projected[i]).astype(int)
            cv2.circle(canvas, (x,y), 2 if i < local else 1, tuple(int(v) for v in colors[i]), -1)
    else:
        center = transform(view, anchor)
        uv = center[:2]/center[2]*[clip.K[0,0],clip.K[1,1]] + clip.K[:2,2]
        affine = np.array([[.46,0,width*.49-.46*uv[0]],[0,.46,height*.54-.46*uv[1]]])
        canvas = cv2.warpAffine(raw, affine, (width,height), borderValue=(9,17,28))
        canvas = (canvas.astype(float)*.80).astype('uint8')
    around = range(max(0,row-19),min(len(clip.tcp)-1,row+19))
    for i in around:
        continuous = clip.stamps[i+1] - clip.stamps[i] <= 120_000_000
        if continuous and np.isfinite(clip.tcp[i:i+2]).all():
            good = clip.valid[i] and clip.valid[i+1]
            key = ('closed' if clip.grasp[i+1] else 'open') if good else 'invalid'
            draw_line(canvas, clip.tcp[i:i+2], project, COLORS[key], 2, not good)
    if len(joints):
        for chain in CHAINS:
            draw_line(canvas, joints[chain], project, (18,35,43), 5)
            draw_line(canvas, joints[chain], project, COLORS['skeleton'], 2)
        for joint in joints:
            draw_point(canvas, joint, project, COLORS['skeleton'], 2)
    if clip.focus == 80 and clip.valid[row-1]:
        previous = clip.poses[row-1]
        for index, color in enumerate(AXES):
            draw_line(canvas, [previous[:3,3],previous[:3,3]+.068*previous[:3,index]],
                      project, color, 2, dashed=True)
    if clip.valid[row]:
        spans = gripper_segments(clip.poses[row], int(clip.grasp[row]), True, CFG)
        for segment in spans:
            draw_line(canvas, segment, project, COLORS['gripper'], 2, dashed=True)
        for index, color in enumerate(AXES):
            draw_line(canvas, [anchor,anchor+.068*clip.poses[row,:3,index]], project, color, 2)
    draw_point(canvas, clip.tcp[row], project, (9,17,28), 7)
    draw_point(canvas, clip.tcp[row], project, COLORS['point'], 4)
    return Image.fromarray(canvas)


def poster(clips, font_path):
    width, height = 1480, 1060
    image = Image.new('RGB', (width, height), '#09111c')
    draw = ImageDraw.Draw(image)
    def text(x, y, message, size, color='#edf5ff'):
        draw.text((x,y), message, fill=color, font=ImageFont.truetype(font_path,size), anchor='lt')
    text(36, 33, '叠碗 replay 失败片段', 42)
    text(38, 96, 'HEAD 实测深度点云与同帧 RGB · 桌面 marker 坐标系', 22, '#afc4db')
    for col, key, label in [(38,'skeleton','双目拟合手骨架'),(282,'open','开爪路径'),(462,'closed','闭爪路径'),
                            (641,'invalid','动作缺帧'),(810,'gripper','虚拟夹爪'),(1007,'point','当前路径点')]:
        color = COLORS[key]
        draw.ellipse((col,141,col+11,152), fill=color)
        text(col+19,137,label,17,color)
    for i, clip in enumerate(clips):
        x, y = 36 + (i%2)*718, 181+(i//2)*419
        draw.rounded_rectangle((x,y,x+690,y+389), radius=11, fill='#122033', outline='#2c4159', width=1)
        text(x+16,y+15,f'{clip.name[17:23]}  {clip.label}',24)
        text(x+16,y+51,clip.note,16,'#b9cee5')
        with h5py.File(clip.source, 'r') as cap, h5py.File(clip.observation,'r') as obs:
            clip.check_capture(cap, obs)
            frame=clip.capture_frame(cap, clip.focus, 18000, 14000)
        for j, (is_cloud, label) in enumerate([(True,'实测点云 · 斜视'), (False,'同帧 HEAD RGB')]):
            left = x+13+j*335
            image.paste(panel(clip, frame, clip.focus,329,264,is_cloud),(left,y+85))
            text(left+3,y+361,label,16,'#aac2de')
        text(x+599,y+361,f'第 {clip.focus} 帧',16,'#aac2de')
    text(38, 1013, '103906 的虚线坐标轴为第 79 帧。103125 第 59 帧仍有位置点，姿态无效。', 17, '#aac2de')
    temporary = OUT/'failure_pointcloud_overview.partial'
    image.save(temporary,format='JPEG',quality=94,subsampling=0)
    temporary.replace(OUT/'failure_pointcloud_overview.jpg')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('mode',choices=['poster','html','index'])
    parser.add_argument('resource',type=Path)
    args = parser.parse_args()
    OUT.mkdir(exist_ok=True)
    if args.mode == 'index':
        report = json.loads((SELECTED/'physical_replay/summary.json').read_text())
        assert not report['errors'] and len(report['per_episode']) == report['total'] == 50
        observed = {row['episode']:row for row in report['per_episode'] if not row['success']}
        assert len(observed) == report['total']-report['successes']
        examples = {example[0]:example for example in EXAMPLES}
        ordered = [*examples,*(name for name in sorted(observed) if name not in examples)]
        clips = [Clip(*examples.get(name,(name,))) for name in ordered]
        assert len(clips) == len(observed)
    else:
        clips = [Clip(*example) for example in EXAMPLES]
    if args.mode == 'poster':
        poster(clips, str(args.resource))
        return
    payload = []
    for clip in clips:
        data = clip.payload(preview_only=args.mode=='index')
        payload.append(data)
        print(f'{clip.name}: {data["frames"]} HEAD frames, {len(clip.index)} trajectory rows',flush=True)
    name = 'all_failed_waypoints' if args.mode=='index' else 'failure_pointcloud'
    tmp_data = OUT/(name+'_data.partial')
    write(tmp_data,payload)
    template = args.resource.read_text()
    assert template.count('POINTCLOUD_DATA_SENTINEL') == 1
    before, after = template.split('POINTCLOUD_DATA_SENTINEL')
    tmp_html = OUT/(name+'.partial')
    with tmp_html.open('wb') as f, tmp_data.open('rb') as data:
        f.write(before.encode())
        while chunk := data.read(1024*1024):
            f.write(chunk)
        f.write(after.encode())
    final_html = OUT/(name+'.html')
    tmp_html.replace(final_html)
    tmp_data.unlink()
    receipt = 'index_validation.json' if args.mode=='index' else 'validation.json'
    write(OUT/receipt, dict(camera='HEAD', metres_per_integer=SCALE,
          capture_frame_identity_verified=True, calibration_verified=True, raw_depth_sampled=True,
          successful_replays_included=0, files={final_html.name:sha(final_html)},
          overview_sha256=sha(OUT/'failure_pointcloud_overview.jpg'),
          clips=[dict(episode=c.name, frame_count=len(c.index), focus=c.focus,
                      marker_valid=int(c.marker.sum()), replay_stop=c.stop,
                      point_cloud_frames=len(item['frames_data']),
                      full_trajectory_frames=len(c.index),
                      replay_sha256=sha(c.replay_path), actions_sha256=c.replay['source_actions_sha256'])
                 for c,item in zip(clips,payload)]))


if __name__ == '__main__':
    main()
