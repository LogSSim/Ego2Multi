"""Render synchronized original and palm-follow HEAD point clouds from the paired replay."""
import argparse
import json
from pathlib import Path
import subprocess

import cv2
import h5py
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from export_failure_pointcloud import (AXES, CFG, CHAINS, COLORS, EXAMPLES as ORIGINAL_EXAMPLES,
                                      Clip, camera_project, draw_line, draw_point, gripper_segments)
from palm_follow_replay import CALIBRATION, EXAMPLES, OUTPUT, SCENE, SELECTED, read, sha, step_turns, write

SIDES = ((255, 197, 104), (123, 245, 186))
TITLES = ('103906  ·  闭爪后的姿态跳变', '103125  ·  指尖间距过小后的缺帧', '103610  ·  松爪后的套叠')


def input_cases(report):
    cases = {row['episode']: row for row in report['per_episode']}
    for index, definition in enumerate(ORIGINAL_EXAMPLES[i] for i in (0, 1, 3)):
        clip = Clip(*definition)
        if index < len(EXAMPLES):
            assert clip.name == EXAMPLES[index]
        entry = cases[clip.name]
        path = OUTPUT/'actions'/clip.name/'actions_marker_ours.npz'
        assert entry['candidate']['source_actions_sha256'] == sha(path)
        assert entry['original']['source_actions_sha256'] == clip.replay['source_actions_sha256']
        action = read(path)
        for key in ('frame_index','head_image_timestamp_ns','position_marker_m','grasp_state','position_valid'):
            np.testing.assert_array_equal(action[key], clip.ours[key])
        yield clip, action, step_turns(action), entry


def display_panel(clip, capture, row, action, side, width, height):
    _, cloud, rgb, skeleton, local_count = capture
    view = clip.transforms[row]
    anchor = clip.tcp[row]
    canvas = np.full((height,width,3), (9,17,28), np.uint8)
    assert clip.marker[row] and np.isfinite(anchor).all()

    def projection(points):
        screen, depth = camera_project(points, view, clip.K, anchor, width, height, orbit=True)
        center = np.array([width*.49,height*.54])
        return (screen-center)*1.56+center, depth

    pixels, depth = projection(cloud)
    keep = np.flatnonzero((depth > .03) & np.isfinite(pixels).all(1) &
                          (pixels >= -2).all(1) & (pixels < [width+2,height+2]).all(1))
    for index in keep[np.argsort(-depth[keep])]:
        x,y = np.rint(pixels[index]).astype(int)
        color = tuple(int(component) for component in rgb[index])
        cv2.circle(canvas, (x,y), 2 if index < local_count else 1, color, -1)
    valid = action['action_valid']
    for index in range(max(0,row-24), min(len(clip.tcp)-1,row+24)):
        points = clip.tcp[index:index+2]
        if not np.isfinite(points).all() or clip.stamps[index+1]-clip.stamps[index] > 120_000_000:
            continue
        good = valid[index] and valid[index+1]
        phase = ('closed' if clip.grasp[index+1] else 'open') if good else 'invalid'
        draw_line(canvas, points, projection, COLORS[phase], 2, dashed=not good)
    if len(skeleton):
        for chain in CHAINS:
            draw_line(canvas,skeleton[chain],projection,(18,35,43),6)
            draw_line(canvas,skeleton[chain],projection,COLORS['skeleton'],2)
        for joint in skeleton:
            draw_point(canvas,joint,projection,COLORS['skeleton'],3)

    poses = action['T_marker_grasp']
    for previous in (True,False):
        shown = row-1 if previous else row
        if not valid[shown]:
            continue
        pose = poses[shown]
        center = pose[:3,3]
        for axis,color in enumerate(AXES):
            draw_line(canvas,[center,center+.075*pose[:3,axis]],projection,color,
                      2 if previous else 3,dashed=previous)
        if not previous:
            for segment in gripper_segments(pose,int(clip.grasp[row]),True,CFG):
                draw_line(canvas,segment,projection,SIDES[side],3,dashed=True)
    draw_point(canvas,anchor,projection,(9,17,28),8)
    draw_point(canvas,anchor,projection,COLORS['point'],5)
    return Image.fromarray(canvas)


def status_line(row, frame, turn):
    if not np.isfinite(turn):
        angle = '姿态缺失'
    else:
        angle = f'与上一帧转角 {turn:.1f}°'
    consumed = row['first_source_row'] <= frame < row['exclusive_stop_row']
    result = '稳定叠碗' if row['success'] else ('抬起，未叠稳' if row['lifted'] else '未稳定抬起')
    status = '本帧已回放' if consumed else '本帧未播入'
    return f'{angle}  ·  {status}  ·  {result}'


def poster(report, cases, font):
    image = Image.new('RGB',(1496,1124),'#09111c')
    draw = ImageDraw.Draw(image)
    def text(x,y,value,size,color='#edf5ff'):
        draw.text((x,y),value,fill=color,font=ImageFont.truetype(font,size),anchor='lt')
    text(36,29,'叠碗姿态对照',43)
    text(36,91,'同帧 HEAD 实测点云 · 桌面 marker 坐标系',22,'#b7cbe1')
    old,new = report['aggregates']['original'],report['aggregates']['candidate']
    text(36,135,f'闭爪 ≥30° 跳变  {old["paired_closed_jumps_ge30"]} → {new["paired_closed_jumps_ge30"]}'
         f'    │    完整周期  {old["complete_grasp_cycle"]} → {new["complete_grasp_cycle"]}'
         f'    │    稳定叠碗  {old["success"]}/{report["total"]} → {new["success"]}/{report["total"]}',
         21,'#b7cbe1')
    for index,(clip,action,turn,entry) in enumerate(cases[:2]):
        y = 190 + 424*index
        draw.rounded_rectangle((35,y,1461,y+401),radius=12,fill='#122033',outline='#2c4159',width=1)
        text(52,y+13,TITLES[index],27)
        frame = clip.focus
        text(1254,y+17,f'HEAD 第 {frame} 帧',18,'#aac2de')
        with h5py.File(clip.source,'r') as capture,h5py.File(clip.observation,'r') as observation:
            clip.check_capture(capture,observation)
            point_data = clip.capture_frame(capture,frame,18000,13500)
        for side,(name,label,values,turns) in enumerate((
                ('original','原版 · HaWoR 指尖姿态',clip.ours,clip.turn),
                ('candidate','闭爪后 · 手掌跟随',action,turn))):
            x = 51 + side*700
            text(x,y+61,label,22,SIDES[side])
            image.paste(display_panel(clip,point_data,frame,values,side,688,264),(x,y+94))
            text(x+2,y+372,status_line(entry[name],frame,turns[frame]),17,'#b9cee5')
    text(36,1054,'青色是双目拟合手骨架，红点是两版共同的夹爪中心。三色实线是当前帧姿态，虚线是上一帧。',17,'#aac2de')
    text(36,1084,'上方跳变次数只统计两版均有效的连续闭爪帧，碗壁厚 4.5 mm。',17,'#aac2de')
    temp = OUTPUT/'palm_follow_overview.partial'
    image.save(temp,format='JPEG',quality=94,subsampling=0)
    temp.replace(OUTPUT/'palm_follow_overview.jpg')


def offline_viewer(report, cases, template):
    cached = (SELECTED/'failure_pointcloud/failure_pointcloud.html')
    html = cached.read_text()
    marker = '<script type="application/json" id="clipData">'
    source = json.loads(html.split(marker,1)[1].split('</script>',1)[0])
    data = {clip['episode']:clip for clip in source}
    payload = []
    for clip, action, turns, entry in cases:
        previous = data[clip.name]
        old, new = entry['original'],entry['candidate']
        old_state = '稳定叠碗' if old['success'] else ('抬起未叠稳' if old['lifted'] else '未稳定抬起')
        new_state = '稳定叠碗' if new['success'] else ('抬起未叠稳' if new['lifted'] else '未稳定抬起')
        previous.update(label=TITLES[len(payload)].split('·',1)[1].strip(),
                        paired_before=old,paired_after=new,
                        note=f'回放帧数 {old["included_frame_count"]} → {new["included_frame_count"]} · '
                             f'{old_state} → {new_state}',
                        focus=clip.focus, aggregate=report['aggregates'], replay_total=report['total'])
        for row,frame in enumerate(previous['frames_data']):
            assert frame['row']==frame['index']==action['frame_index'][row]
            assert frame['action_valid']==clip.valid[row]
            assert np.isclose(frame['time_s'],(clip.stamps[row]-clip.stamps[0])/1e9,rtol=0,atol=1e-12)
            previous_pose = frame['optimized']
            if previous_pose is not None:
                np.testing.assert_array_equal(previous_pose,clip.poses[row])
            candidate_pose = action['T_marker_grasp'][row]
            valid = bool(action['action_valid'][row])
            if valid:
                np.testing.assert_array_equal(candidate_pose[:3,3],frame['tcp'])
            frame.update(raw=previous_pose, original_valid=bool(clip.valid[row]),
                         original_turn_deg=frame['turn_deg'], original_replayed=frame['replayed'],
                         optimized=candidate_pose if valid else None, action_valid=valid,
                         orientation_valid=bool(action['orientation_valid'][row]),
                         turn_deg=turns[row], replayed=new['first_source_row']<=row<new['exclusive_stop_row'],
                         palm_mode=int(action['palm_follow_mode'][row]),grippers={
                             'raw':frame['grippers']['optimized'],
                             'optimized':gripper_segments(candidate_pose,int(clip.grasp[row]),valid,CFG)})
            frame.pop('gripper',None)
            frame.pop('baseline',None)
        payload.append(previous)
    before,after = template.read_text().split('POINTCLOUD_DATA_SENTINEL')
    temporary = OUTPUT/'palm_follow_comparison.partial'
    with temporary.open('w') as file:
        file.write(before)
        from new_skill_1118_remote_runtime import plain
        json.dump(plain(payload),file,ensure_ascii=False,allow_nan=False,separators=(',',':'))
        file.write(after)
    temporary.replace(OUTPUT/'palm_follow_comparison.html')


def simulation_video(case, font_path):
    import mujoco
    from replay import BowlRig

    clip, _, _, entry = case
    old,new = entry['original'],entry['candidate']
    assert not old['success'] and new['success']
    paths = [parent/'physical_replay'/f'{clip.name}.npz' for parent in (SELECTED,OUTPUT)]
    traces = [read(path) for path in paths]
    np.testing.assert_array_equal(traces[0]['initial_objects'],traces[1]['initial_objects'])
    np.testing.assert_array_equal(traces[0]['source_grasp_state'],traces[1]['source_grasp_state'])
    assert old['first_source_row']==new['first_source_row']==0
    assert len(traces[0]['executed_qpos'])==len(traces[1]['executed_qpos'])
    simulator = BowlRig(SCENE,CALIBRATION,np.array([[-.43,.18],[-.20,.40]]))
    height,width = 352,960
    output = OUTPUT/'103610_replay_comparison.mp4'
    temporary = output.with_name('103610_replay_comparison.partial.mp4')
    command = ['ffmpeg','-v','error','-y','-f','rawvideo','-pix_fmt','rgb24','-video_size',f'{width}x{height}',
               '-framerate','15','-i','-','-an','-c:v','libx264','-threads','2','-preset','fast',
               '-crf','19','-pix_fmt','yuv420p','-movflags','+faststart',str(temporary)]
    face = ImageFont.truetype(font_path,19)
    plate = Image.new('RGB',(width,height),'#122033')
    labels = ImageDraw.Draw(plate)
    labels.text((14,10),'103610  ·  同一 MuJoCo 相机',fill='#dcecff',font=face)
    labels.text((14,34),'原版 · 上碗挂在夹爪上',fill=SIDES[0],font=face)
    labels.text((494,34),'手掌跟随版 · 成功套叠',fill=SIDES[1],font=face)
    first = max(0,clip.focus-64)
    last = len(traces[0]['executed_qpos'])
    scene = simulator.scene
    scene.data = mujoco.MjData(simulator.model)
    scene.set_distractors(old['distractors'],data=scene.data)
    static_qpos = [trace['executed_qpos'] for trace in traces]
    with subprocess.Popen(command,stdin=subprocess.PIPE) as process:
        try:
            for row in range(first,last):
                image = plate.copy()
                for side,trajectory in enumerate(static_qpos):
                    scene.data.qpos[:] = trajectory[row]
                    mujoco.mj_forward(simulator.model,scene.data)
                    rgb = cv2.resize(scene.rgb('head'),(478,268),interpolation=cv2.INTER_LINEAR)
                    image.paste(Image.fromarray(rgb),(side*480+1,58))
                frame_note = f'源帧 {row} / {len(clip.index)-1}' if row < len(clip.index) else '松爪后保持'
                status = '打开' if clip.grasp[min(row,len(clip.index)-1)]==0 else '闭合'
                ImageDraw.Draw(image).text((14,328),f'{frame_note} · 夹爪 {status}',fill='#b7cbe1',font=face)
                process.stdin.write(image.tobytes())
            process.stdin.close()
            assert process.wait(timeout=25)==0
        finally:
            simulator.close()
    temporary.replace(output)
    write(OUTPUT/'video_validation.json',dict(status='passed',camera='simulation FIX',episode=clip.name,
          first_source_row=first,frames=last-first,fps=15,sha256=sha(output),
          original_replay_trace_sha256=sha(paths[0]),candidate_replay_trace_sha256=sha(paths[1])))
    print(f'Rendered {last-first} paired simulation frames',flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--font',type=Path,required=True)
    p.add_argument('--template',type=Path)
    p.add_argument('--video',action='store_true')
    args = p.parse_args()
    report_file = OUTPUT/'comparison.json'
    report = json.loads(report_file.read_text())
    assert report['status']=='complete' and report['total']==50
    cases = list(input_cases(report))
    if args.video:
        simulation_video(cases[-1],str(args.font))
        return
    if args.template is None:
        p.error('--template is required for the HEAD point-cloud viewer')
    poster(report,cases,str(args.font))
    offline_viewer(report,cases,args.template)
    paths = ('palm_follow_overview.jpg','palm_follow_comparison.html','comparison.json')
    write(OUTPUT/'review_validation.json',dict(status='passed',cameras=['head'],
          episodes=[c.name for c,*_ in cases],files={name:sha(OUTPUT/name) for name in paths}))
    print('Published synchronized HEAD palm-follow point-cloud review',flush=True)

if __name__=='__main__':
    main()
