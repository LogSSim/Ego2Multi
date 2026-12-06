#!/usr/bin/env python3
"""Build a human review gallery from existing closed-grasp comparison PNGs.

This is a read-only consumer of prepared action/state arrays and existing
comparison images. It never reruns perception or changes training data.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import html
import json
import math
import os
from pathlib import Path
import subprocess
import sys

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from preprocess.HumanEgoZED import sha, write_json


def choose_preview(root, row):
    name = row['episode']
    path = root/'episodes'/(name+'.npz')
    with np.load(path,allow_pickle=False) as archive:
        state = archive['state_action10']
        target = archive['target_action10']
        valid = archive['valid']
        frames = archive['frame_index']
        times = archive['time_s']
    available = sorted(int(p.stem) for p in (root/'comparisons'/name).glob('*.png') if p.stem.isdigit())
    if not available:
        raise ValueError(f'{name}: no existing comparison images')
    closed = valid & (state[:,9]>.5) & (target[:,9]>.5)
    ends = np.flatnonzero(np.diff(np.r_[False,closed,False]))
    runs = list(zip(ends[::2],ends[1::2]))
    if runs:
        start,end = max(runs,key=lambda pair:pair[1]-pair[0])
        ideal = (start+end-1)/2
        candidates = [i for i in available if closed[i]]
        reason = 'nearest saved comparison to the center of the longest valid both-closed interval'
    else:
        start,end = None,None
        ideal = (len(valid)-1)/2
        candidates = [i for i in available if valid[i] and state[i,9]>.5]
        reason = 'no interval with both current and target closed; current-closed comparison fallback'
    if not candidates:
        candidates = available
        reason += '; no closed comparison PNG available, nearest chronological comparison'
    frame = min(candidates,key=lambda i:abs(i-ideal))
    png = root/'comparisons'/name/f'{frame:06d}.png'
    image = cv2.imread(str(png))
    if image is None:
        raise ValueError(f'Cannot decode {png}')
    return dict(episode=name,frame_row=frame,frame_index=int(frames[frame]),time_s=float(times[frame]),
        current_grasp=float(state[frame,9]),target_grasp=float(target[frame,9]),valid=bool(valid[frame]),
        selected_from_existing_png=True,selection_reason=reason,
        longest_both_closed_interval_rows=None if start is None else [int(start),int(end)],
        comparison_png=str(png.resolve()),comparison_png_sha256=sha(png),
        comparison_video=str((root/'comparisons'/(name+'.mp4')).resolve()),
        prepared_episode=str(path.resolve()),prepared_episode_sha256=row['output_sha256'],
        source_prepared_sha256=row['source_sha256'],source_root=str(root.resolve())),image


def title_tile(image,title,width=320):
    height = round(image.shape[0]*width/image.shape[1])
    resized = cv2.resize(image,(width,height),interpolation=cv2.INTER_AREA)
    tile = np.full((height+24,width,3),28,np.uint8)
    tile[24:] = resized
    cv2.putText(tile,title,(5,16),cv2.FONT_HERSHEY_SIMPLEX,.37,(240,240,240),1,cv2.LINE_AA)
    return tile


def sheet(tiles,columns=5):
    height,width = tiles[0].shape[:2]
    canvas = np.full((math.ceil(len(tiles)/columns)*height,columns*width,3),18,np.uint8)
    for i,tile in enumerate(tiles):
        y,x = (i//columns)*height,(i%columns)*width
        canvas[y:y+height,x:x+width] = tile
    return canvas


def relative_url(path,output):
    from urllib.parse import quote
    return quote(os.path.relpath(path,output),safe='/')


def decode_video(ffprobe, path, expected_frames):
    """Count decoded frames and inspect the actual browser-compatible stream."""
    result = subprocess.run([str(ffprobe),'-v','error','-select_streams','v:0',
        '-count_frames','-show_entries','stream=codec_name,pix_fmt,nb_read_frames,width,height,r_frame_rate',
        '-of','json',str(path)],check=True,capture_output=True,text=True)
    streams = json.loads(result.stdout)['streams']
    if len(streams) != 1:
        raise ValueError(f'{path}: expected one video stream')
    stream = streams[0]
    if stream['codec_name'] != 'h264' or stream['pix_fmt'] != 'yuv420p':
        raise ValueError(f'{path}: expected H.264 yuv420p, got {stream}')
    if int(stream['nb_read_frames']) != expected_frames:
        raise ValueError(f'{path}: decoded {stream["nb_read_frames"]}, expected {expected_frames}')
    return stream


def browser_video(source, output, name, expected_frames, ffmpeg):
    """Transcode only owned review copies; preserve original shard hash links."""
    source = Path(source)
    ffmpeg = Path(ffmpeg).resolve()
    ffprobe = ffmpeg.with_name('ffprobe')
    if not ffmpeg.is_file() or not ffprobe.is_file():
        raise FileNotFoundError('Review transcoding requires ffmpeg and adjacent ffprobe binaries')
    destination = output/'review_videos'/(name+'.mp4')
    destination.parent.mkdir(parents=True,exist_ok=True)
    receipt = destination.with_suffix('.json')
    original_sha = sha(source)
    if destination.is_file() and receipt.is_file():
        previous = json.loads(receipt.read_text())
        if previous.get('source_sha256') == original_sha and previous.get('output_sha256') == sha(destination):
            stream = decode_video(ffprobe,destination,expected_frames)
            return str(destination),dict(previous,stream=stream,reused=True)
    temporary = destination.with_name(destination.stem+f'.{os.getpid()}.partial.mp4')
    command = [str(ffmpeg),'-nostdin','-hide_banner','-loglevel','error','-y',
        '-i',str(source),'-map','0:v:0','-an','-c:v','libx264','-preset','fast',
        '-crf','20','-pix_fmt','yuv420p','-movflags','+faststart','-threads','2',str(temporary)]
    try:
        subprocess.run(command,check=True,capture_output=True,text=True)
        stream = decode_video(ffprobe,temporary,expected_frames)
        if sha(source) != original_sha:
            raise ValueError(f'Original comparison video changed during transcoding: {source}')
        os.replace(temporary,destination)
    finally:
        if temporary.exists():
            temporary.unlink()
    result = dict(source=str(source.resolve()),source_sha256=original_sha,output=str(destination),
        output_sha256=sha(destination),frames=expected_frames,stream=stream,
        original_comparison_file_unchanged=True,codec='H264',pixel_format='yuv420p',
        faststart=True,ffmpeg=str(ffmpeg),crf=20,preset='fast',full_decode_frame_count_verified=True)
    write_json(receipt,result)
    return str(destination),result


def run(args):
    rows = []
    for root in args.inputs:
        root = root.resolve()
        report = json.loads((root/'preparation_report.json').read_text())
        if not args.allow_incomplete and report['status'] != 'passed':
            raise ValueError(f'{root}: preprocessing incomplete')
        rows.extend((root,row) for row in report['episodes'])
    rows.sort(key=lambda pair:pair[1]['episode'])
    names = [row['episode'] for _,row in rows]
    if len(names) != len(set(names)):
        raise ValueError('Repeated episodes in review inputs')
    if not rows:
        raise ValueError('No completed episodes to review yet')
    output = args.output.resolve()
    output.mkdir(parents=True,exist_ok=True)
    selections,final_tiles,pair_tiles,full_images = [],[],[],[]
    for number,(root,row) in enumerate(rows,1):
        selected,image = choose_preview(root,row)
        selected['review_index'] = number
        browser_path,video_receipt = browser_video(selected['comparison_video'],output,
            row['episode'],row['frames'],args.ffmpeg)
        selected.update(browser_comparison_video=browser_path,review_video_encoding=video_receipt)
        print(f'[{number}/{len(rows)}] H264 reviewed {row["episode"]}: {row["frames"]} decoded frames',flush=True)
        selections.append(selected)
        h,w = image.shape[:2]
        final = image[h//2:,w//2:]
        original = image[:h//2,:w//2]
        pair = np.concatenate((original,final),axis=1)
        title = f'{number:02d} {selected["episode"][-6:]} f{selected["frame_row"]} grip={selected["current_grasp"]:.0f}'
        final_tiles.append(title_tile(final,title))
        pair_tiles.append(title_tile(pair,title,width=640))
        full_images.append(image)
    cv2.imwrite(str(output/'review_contact_sheet.png'),sheet(final_tiles))
    cv2.imwrite(str(output/'review_raw_vs_clean_sheet.png'),sheet(pair_tiles))
    example_indices = sorted(set(np.linspace(0,len(selections)-1,min(5,len(selections))).astype(int).tolist()))
    example_images = [title_tile(full_images[i],f'{i+1:02d} {selections[i]["episode"]} frame {selections[i]["frame_row"]}',width=640)
                      for i in example_indices]
    cv2.imwrite(str(output/'review_grasp_examples.png'),sheet(example_images,columns=1))
    selection_report = dict(created_utc=datetime.now(timezone.utc).isoformat(),episodes_count=len(selections),
        source_inputs=list(map(lambda p:str(p.resolve()),args.inputs)),
        review_source_sha256=sha(__file__),depth_arrays_deserialized=False,
        no_perception_or_training_rerun=True,no_training_labels_changed=True,
        original_comparison_videos_unchanged=True,browser_video_codec='H264/yuv420p',
        selected_example_indices=[i+1 for i in example_indices],episodes=selections)
    write_json(output/'review_selection.json',selection_report)
    cards = []
    for row in selections:
        title = html.escape(f'{row["review_index"]:02d} {row["episode"]} — frame {row["frame_row"]}, {row["time_s"]:.2f}s')
        png = html.escape(relative_url(row['comparison_png'],output),quote=True)
        video = html.escape(relative_url(row['browser_comparison_video'],output),quote=True)
        cards.append(f'<article><h2>{title}</h2><a href="{png}"><img loading="lazy" src="{png}"></a>'
                     f'<p>Current grasp {row["current_grasp"]:.0f}; target grasp {row["target_grasp"]:.0f}. '
                     f'<a href="{video}">Full comparison video</a></p><video controls preload="none" poster="{png}" src="{video}"></video></article>')
    page = '<!doctype html><meta charset="utf-8"><title>HumanEgo RGB preprocessing review</title>'
    page += '<style>body{margin:24px;background:#15181d;color:#edf0f4;font:15px sans-serif}main{display:grid;grid-template-columns:repeat(auto-fit,minmax(620px,1fr));gap:24px}article{background:#242a33;padding:14px;border-radius:10px}h2{font-size:15px}img,video{width:100%}a{color:#95caff}</style>'
    page += f'<h1>HumanEgo RGB preprocessing — {len(selections)} episodes</h1>'
    page += '<p>One existing closed-grasp comparison per episode. Original RGB / mask / LaMa / virtual-gripper input. Inpainting is synthesized; inspect retained objects and residual arm pixels.</p>'
    page += '<main>' + ''.join(cards) + '</main>'
    (output/'review_gallery.html').write_text(page)
    print(json.dumps(dict(status='passed',episodes_count=len(selections),output=str(output)),ensure_ascii=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--inputs',type=Path,nargs='+',required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--allow-incomplete',action='store_true')
    parser.add_argument('--ffmpeg',type=Path,default=ROOT/'preours/.env/bin/ffmpeg')
    run(parser.parse_args())


if __name__ == '__main__':
    main()
