#!/usr/bin/env python3
"""Render the v2 pilot from cached protected masks and build its comparison UI."""
from __future__ import annotations
import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT/'preours')]
from optimize_skill_marker_pilot import read, write, sha


def wait_for(path, deadline):
    while not path.exists():
        if time.monotonic() > deadline:
            raise TimeoutError(path)
        time.sleep(3)


def relative(path, base):
    return os.path.relpath(path, base)


def save_image(path, rgb):
    if not cv2.imwrite(str(path), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 92]):
        raise IOError(path)


def gripper_segments(pose, state, valid, config):
    if not valid:
        return None
    half = (config.gripper_closed_m if state else config.gripper_open_m)/2
    finger, root = config.gripper_finger_length_m, config.gripper_root_depth_m
    local = np.array([[0, -finger-root, 0], [-half, -finger, 0],
                      [half, -finger, 0], [-half, 0, 0], [half, 0, 0]])
    points = local @ pose[:3, :3].T+pose[:3, 3]
    return points[np.array([[0, 1], [0, 2], [1, 3], [2, 4]])]


def lama_engine():
    # The final protected, dilated masks are immutable baseline artifacts. Reuse
    # them exactly, then run only LaMa; do not redilate or erase a marker twice.
    from post_process import prepare_cuda_runtime
    prepare_cuda_runtime()
    from preprocess.EmbodimentCleanRGB import CleanImageEngine, CleanRGBConfig
    sys.path.insert(0, str(ROOT/'preours/post_deps'))
    import torch
    import onnxruntime as ort
    from huggingface_hub import hf_hub_download
    torch.set_num_threads(3)
    config = CleanRGBConfig(protected_object_prompt='yellow lemon . yellow ball . blue ring .')
    weights = hf_hub_download(config.lama_repo_id, config.lama_filename,
                             cache_dir=str(ROOT/'preours/post_cache/hub'), local_files_only=True)
    options = ort.SessionOptions(); options.intra_op_num_threads = 3; options.inter_op_num_threads = 1
    session = ort.InferenceSession(weights, sess_options=options, providers=[('CUDAExecutionProvider',
        {'device_id':0, 'cudnn_conv_algo_search':'HEURISTIC', 'gpu_mem_limit':3*1024**3, 'use_tf32':0}), 'CPUExecutionProvider'])
    if 'CUDAExecutionProvider' not in session.get_providers():
        raise RuntimeError('LaMa GPU provider unavailable')
    session.disable_fallback()
    engine = CleanImageEngine.__new__(CleanImageEngine)
    engine.config = replace(config, mask_dilation_px=1)
    engine.inpainter = session
    return engine, config, dict(lama_sha256=sha(weights), providers=session.get_providers(),
        mask_source='reuse identical existing per-frame final protected DINO/SAM2 masks; no redilation',
        no_new_segmentation=True, script_sha256=sha(__file__))


def render_sequence(output, source, episode, role, engine, config, contract, reuse_root=None, comparison_root=None):
    from preprocess.EmbodimentCleanRGB import render_virtual_gripper
    import imageio_ffmpeg
    folder = output/'data'/role/episode
    normal, ours = read(folder/'normal.npz'), read(folder/'ours.npz')
    n = len(normal['frame_index']); oldpath = source/'data'/role/'normal'/episode/'rgbd.npz'
    # RGB contains an old virtual gripper and must never be reused as a clean
    # background. Start from the original RGB and the final protected mask.
    fields = ['depth', 'arm_removal_mask', 'camera_matrix', 'original_camera_matrix',
              'T_marker_camera', 'camera_pose_encoding18', 'frame_index']
    with np.load(oldpath, allow_pickle=False) as z:
        old = {k:z[k] for k in fields}
        oldmeta = json.loads(str(z['metadata_json']))
    np.testing.assert_array_equal(old['frame_index'], normal['frame_index'])
    cached_clean=None
    if reuse_root is not None:
        cache_path=reuse_root/'data'/role/episode/'cleaned_rgb.npz'
        cached=read(cache_path)
        np.testing.assert_array_equal(cached['frame_index'],normal['frame_index'])
        np.testing.assert_array_equal(cached['head_image_timestamp_ns'],normal['head_image_timestamp_ns'])
        receipt=json.loads((reuse_root/'data'/role/episode/'visual_validation.json').read_text())
        if receipt['source_rgbd_sha256']!=sha(oldpath) or receipt['status']!='passed':
            raise ValueError('Clean background has a different source or failed validation')
        cached_clean=cached['rgb']
        contract=dict(contract,clean_cache_path=str(cache_path),clean_cache_sha256=sha(cache_path),
                      source_visual_validation_sha256=sha(reuse_root/'data'/role/episode/'visual_validation.json'))
    converted = source/'converted'/episode
    records = [json.loads(s) for s in (converted/'frames.jsonl').read_text().splitlines()]
    meta = json.loads((converted/'metadata.json').read_text())
    camera = meta['cameras'][role]; fps = meta['settings']['fps']
    view = output/'viewer'/role/episode; view.mkdir(parents=True, exist_ok=False)
    images = view/'frames'; images.mkdir()
    pcbase = source/'pointcloud'/role/episode
    pc = json.loads((pcbase/'episode.json').read_text())
    baseline = {v:read(source/'data'/role/v/episode/('actions_marker_smoothed.npz' if v=='normal' else 'actions_marker_ours.npz')) for v in ('normal', 'ours')}
    previous_skeleton=None
    if comparison_root is not None:
        baseline={v:read(comparison_root/'data'/role/episode/f'{v}.npz') for v in ('normal','ours')}
        previous_skeleton=read(comparison_root/'data'/role/episode/'skeleton.npz')
        np.testing.assert_array_equal(previous_skeleton['frame_index'],normal['frame_index'])
    hawor_path = ROOT/'our_data/1112_50_hawor_fix5/episodes'/episode/'hawor.npz'
    hawor = read(hawor_path) if role=='fix' and hawor_path.exists() else None
    if hawor is not None:
        np.testing.assert_array_equal(hawor['frame_index'], normal['frame_index'])
        np.testing.assert_array_equal(hawor['image_timestamp_ns'], normal['head_image_timestamp_ns'])
    rgb = {v:np.empty((n, 2, 180, 320, 3), np.uint8) for v in ('normal', 'ours')}
    clean = np.empty_like(rgb['normal']); frames = []; writers = {}
    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    for v in ('normal', 'ours'):
        for eye in (0, 1):
            writers[v, eye] = subprocess.Popen([ffmpeg, '-hide_banner', '-loglevel', 'error', '-y', '-f', 'rawvideo',
                '-pixel_format', 'rgb24', '-video_size', '320x180', '-framerate', str(fps), '-i', 'pipe:0',
                '-an', '-c:v', 'libx264', '-threads', '1', '-crf', '20', '-preset', 'fast', '-pix_fmt', 'yuv420p',
                '-movflags', '+faststart', str(view/f'{v}_{"right" if eye else "left"}.mp4')], stdin=subprocess.PIPE)
    def load_raw(i):
        with np.load(converted/records[i]['file'], allow_pickle=False) as z:
            return [z[role+'_'+eye+'_rgb'] for eye in ('left', 'right')]
    mask_pixels, preserved = 0, 0
    try:
        with ThreadPoolExecutor(max_workers=4) as pool:
            pending = {i:pool.submit(load_raw, i) for i in range(min(n, 5))}
            for i in range(n):
                native = pending.pop(i).result()
                if i+5 < n:
                    pending[i+5] = pool.submit(load_raw, i+5)
                for eye, name in enumerate(('left', 'right')):
                    image = cv2.resize(native[eye], (320, 180), interpolation=cv2.INTER_AREA)
                    mask = old['arm_removal_mask'][i, eye].astype(np.uint8)*255
                    cleaned, expanded = (engine.inpaint(image, mask) if cached_clean is None else (cached_clean[i,eye],mask))
                    np.testing.assert_array_equal(expanded, mask)
                    np.testing.assert_array_equal(cleaned[mask==0], image[mask==0])
                    mask_pixels += int((mask>0).sum()); preserved += int((mask==0).sum())
                    clean[i, eye] = cleaned
                    save_image(images/f'{i:06d}.raw_{name}.jpg', native[eye])
                    save_image(images/f'{i:06d}.clean_{name}.jpg', cleaned)
                    for v, data in [('normal', normal), ('ours', ours)]:
                        action = data['action'][i].copy()
                        if not data['action_valid'][i]:
                            action[:] = np.nan
                        rendered, _ = render_virtual_gripper(cleaned, action, old['camera_matrix'][eye],
                                                             old['T_marker_camera'][i, eye], np.eye(4), config)
                        rgb[v][i, eye] = rendered
                        writers[v, eye].stdin.write(rendered.tobytes())
                        save_image(images/f'{i:06d}.{v}_{name}.jpg', rendered)
                pf = pc['frames_data'][i]
                np.testing.assert_equal(pf['index'], int(normal['frame_index'][i]))
                marker_valid = pf['marker_valid']
                frame = dict(row=i, index=pf['index'], time_s=float(normal['time_s'][i]),
                    timestamp_ns=str(int(normal['head_image_timestamp_ns'][i])), marker_valid=marker_valid,
                    T_camera_marker=pf['T_head_marker'], cloud_frame=pf['cloud_frame'],
                    point_count=pf['point_count'], local_count=pf['local_count'],
                    cloud=relative(pcbase/pf['cloud'], view), mask=relative(pcbase/pf['hand_mask'], view),
                    old_skeleton=(pf['skeleton'] if previous_skeleton is None else
                        previous_skeleton['keypoints_marker_m_standard21' if marker_valid else 'keypoints_camera_m_standard21'][i]),
                    new_skeleton=normal['keypoints_marker_m_standard21'][i] if marker_valid else normal['keypoints_camera_m_standard21'][i],
                    hawor_skeleton=(hawor['joints_marker_m'][0, i] if marker_valid else hawor['joints_camera_m'][0, i]) if hawor is not None else None,
                    aperture_mm=float(normal['aperture_m'][i]*1000), gap_ratio=float(normal['normalized_gap'][i]),
                    old_state=int(baseline['normal']['grasp_state'][i]), new_state=int(normal['grasp_state'][i]),
                    quality_weight=float(normal['quality_weight'][i]), review=bool(normal['review_required'][i]),
                    tip_supported=bool(normal['tip_stereo_supported'][i]),
                    repaired=bool(ours['xyz_repair_mask'][i]), variants={})
                frame['thumb_lengths_mm']=np.linalg.norm(np.diff(normal['keypoints_camera_m_standard21'][i,1:5],axis=0),axis=-1)*1000
                old_j=np.asarray(frame['old_skeleton'])
                frame['old_thumb_lengths_mm']=np.linalg.norm(np.diff(old_j[1:5],axis=0),axis=-1)*1000
                for v, data in [('normal', normal), ('ours', ours)]:
                    frame['variants'][v] = dict(center=data['position_marker_m'][i], old_center=baseline[v]['position_marker_m'][i],
                        valid=bool(data['action_valid'][i]), gripper=gripper_segments(data['T_marker_grasp'][i], data['grasp_state'][i], data['action_valid'][i], config))
                frames.append(frame)
                if i%40 == 0:
                    print(json.dumps(dict(stage='render', role=role, episode=episode, frame=i, frames=n)), flush=True)
    finally:
        for p in writers.values():
            p.stdin.close()
        codes = [p.wait() for p in writers.values()]
    if any(codes):
        raise RuntimeError('Video encoder failed')
    for v, data in [('normal', normal), ('ours', ours)]:
        payload = dict(data, **{k:a for k, a in old.items() if k!='frame_index'}, rgb=rgb[v])
        description = json.loads(str(data['metadata_json']))
        description.update(visual_preprocessing_contract=dict(oldmeta['visual_preprocessing_contract'],
            pilot_reuse=contract, rendered_pose_variant=v, rendered_pose_uses_future_frames=True),
            source_rgbd_sha256=sha(oldpath), source_hdf5_sha256=oldmeta.get('source_hdf5_sha256'),
            right_depth_is_derived=True, camera_names=[role+'_left', role+'_right'])
        payload['metadata_json'] = np.asarray(json.dumps(description))
        np.savez_compressed(folder/f'{v}_rgbd.npz', **payload)
    np.savez_compressed(folder/'cleaned_rgb.npz', rgb=clean, frame_index=normal['frame_index'],
                        head_image_timestamp_ns=normal['head_image_timestamp_ns'], contract_json=np.asarray(json.dumps(contract)))
    write(view/'episode.json', dict(episode=episode, role=role, frames=n, fps=fps,
        K=old['original_camera_matrix'][0], K_right=old['original_camera_matrix'][1],
        image_size=camera['left']['image_size'], baseline_m=camera['stereo_baseline_m'], targets=pc['targets'],
        frames_data=frames, report=json.loads((folder/'report.json').read_text())))
    write(folder/'visual_validation.json', dict(status='passed', frames=n, eyes=2,
        original_rgb_source=str(converted), source_rgbd_sha256=sha(oldpath),
        exact_original_mask_reused=True, mask_pixels=mask_pixels, unmasked_pixels_preserved=preserved,
        protected_pixels_not_modified_by_inpainting=True, pointcloud_original_measurements_unchanged=True,
        virtual_gripper_drawn_after_cleanup=True, new_normal_and_ours_rendered_separately=True, contract=contract))


def scientific_figures(output, source, manifest):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.font_manager import FontProperties
    font = FontProperties(fname='/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc')
    plt.rcParams.update({'font.family':font.get_name(), 'axes.unicode_minus':False, 'font.size':10})
    bones = json.loads((output/'calibration/bone_comparison.json').read_text())
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5), gridspec_kw={'width_ratios':[3, 1]})
    x = np.arange(15)
    axes[0].bar(x-.18, bones['old_bone_mm'], .36, color='#a170c4', label='旧骨长')
    axes[0].bar(x+.18, bones['new_bone_mm'], .36, color='#16a78b', label='多段估计')
    axes[0].set_xticks(x, [f'{f}{j}' for f in ['拇','食','中','无名','小'] for j in [1,2,3]], rotation=45)
    axes[0].set_ylabel('固定段长 / mm'); axes[0].legend(); axes[0].grid(axis='y', alpha=.2)
    v = json.loads((output/'calibration/heldout_validation.json').read_text())
    axes[1].bar(['旧骨长','新骨长'], [v['old_lengths']['median'],v['new_lengths']['median']], color=['#a170c4','#16a78b'])
    axes[1].set_ylabel('留出观测重投影中位数 / px'); axes[1].grid(axis='y', alpha=.2)
    personalized=manifest.get('anatomy_model')=='MANO'
    fig.suptitle('个人手型：前 3 段标定，后 2 段验证' if personalized else '骨长固定于整批：前 3 段标定，后 2 段验证')
    if personalized:
        axes[0].set_ylabel('中立姿态参考段长 / mm（末端为皮肤点）')
        axes[1].set_xticks([0,1],['初始手型','个人手型'])
    fig.text(.5, .012, '左右目检测一致性，不代表真实 3D / 骨长误差；未提供实体尺量。', ha='center', fontsize=9)
    fig.tight_layout(rect=[0,.04,1,.94]); fig.savefig(output/'bone_comparison.png', dpi=150); plt.close(fig)
    fig, axes = plt.subplots(5, 2, figsize=(13, 15))
    for row, ep in enumerate(manifest['episodes']):
        for col, role in enumerate(['head','fix']):
            p = read(output/'data'/role/ep/'normal.npz'); a = axes[row,col]
            n = len(p['time_s']); oldfit = read(source/'hand'/role/ep/'nn_v5/episodes'/ep/'nn_v5_stereo_fit.npz')
            j = oldfit['keypoints_camera_m_standard21']
            if manifest.get('comparison_root'):
                j=read(Path(manifest['comparison_root'])/'data'/role/ep/'skeleton.npz')['keypoints_camera_m_standard21']
            gap = np.linalg.norm(j[:,4]-j[:,8],axis=-1)
            a.plot(p['time_s'], gap*1000, color='#a170c4', label='旧指尖间距')
            a.plot(p['time_s'], p['aperture_m']*1000, color='#16a78b', label='新指尖间距')
            a.fill_between(p['time_s'], 0, 1, where=p['grasp_state']==1, transform=a.get_xaxis_transform(), color='#16a78b', alpha=.13, label='新闭合区间')
            old_state=p['legacy_grasp_state']
            if manifest.get('comparison_root'):
                old_state=read(Path(manifest['comparison_root'])/'data'/role/ep/'normal.npz')['grasp_state']
            for k in np.flatnonzero(np.diff(old_state))+1:
                a.axvline(p['time_s'][k], color='#a170c4', ls=':', alpha=.8)
            a.set_title(f'{role.upper()} · 第 {row+1} 段'); a.set_ylabel('指尖间距 / mm'); a.set_xlabel('时间 / s'); a.grid(alpha=.2)
            if row==0: a.legend(fontsize=8)
    fig.suptitle('开合标签来自同一套拟合后骨架；紫色虚线为旧切换帧', y=.997)
    fig.tight_layout(); fig.savefig(output/'aperture_review.png', dpi=120); plt.close(fig)


def main(args):
    manifest = json.loads((args.output/'manifest.json').read_text()); source=Path(manifest['source'])
    reuse=Path(manifest['reuse_clean_root']) if manifest.get('reuse_clean_root') else None
    comparison=Path(manifest['comparison_root']) if manifest.get('comparison_root') else None
    if reuse is None:
        engine, config, contract = lama_engine()
    else:
        from preprocess.EmbodimentCleanRGB import CleanRGBConfig
        engine=None;config=CleanRGBConfig(protected_object_prompt='yellow lemon . yellow ball . blue ring .')
        contract=dict(mode='reuse_verified_clean_background',script_sha256=sha(__file__),new_inpainting=False)
    deadline=time.monotonic()+7200
    completed=[]
    for role in ['head', 'fix']:
        for episode in manifest['episodes']:
            folder=args.output/'data'/role/episode
            wait_for(folder/'report.json', deadline)
            if not (folder/'visual_validation.json').exists():
                render_sequence(args.output, source, episode, role, engine, config, contract,reuse,comparison)
            completed.append(role+'/'+episode)
            write(args.output/'visual_status.json', dict(stage='rendering', completed=completed, total=10))
    scientific_figures(args.output, source, manifest)
    shutil.copyfile(ROOT/'skills/skill-marker/assets/pilot.html', args.output/'index.html')
    write(args.output/'visual_status.json', dict(stage='complete', completed=completed, total=10))
    write(args.output/'status.json', dict(stage='complete', completed_sequences=10, total_sequences=10,
                                        viewer='index.html', robot_commands_sent=False, training_started=False))
    print(str(args.output/'index.html'), flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--output', type=Path, required=True)
    main(p.parse_args())
