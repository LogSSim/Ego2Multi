"""HumanEgo steps 9/10: arm segmentation, LaMa removal and virtual gripper.

Run with the installed humanego Python environment. Default: one complete episode;
--all processes every episode. Inputs are the trimmed outputs of process.py.
"""
import argparse
import hashlib
import html
import json
import os
from pathlib import Path
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
if (HERE/'post_deps').is_dir():
    # Isolated CUDA-12-compatible ORT; do not replace the user's environment.
    sys.path.insert(0, str(HERE/'post_deps'))
sys.dont_write_bytecode = True
os.environ.setdefault('HF_HOME', str(HERE/'post_cache'))
os.environ.setdefault('OMP_NUM_THREADS', '4')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '4')
import cv2
import numpy as np
import yaml


def digest(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def write_json(path, data):
    path = Path(path)
    temp = path.with_suffix('.partial.json')
    temp.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False)+'\n')
    temp.replace(path)


def write_image(path, image):
    temp = path.with_name(path.stem+'.partial'+path.suffix)
    parameters = [cv2.IMWRITE_PNG_COMPRESSION, 3] if path.suffix == '.png' else [cv2.IMWRITE_JPEG_QUALITY, 92]
    if not cv2.imwrite(str(temp), image, parameters):
        raise IOError(path)
    temp.replace(path)


def link_input(source, target):
    if target.is_symlink() and target.resolve() == source.resolve():
        return
    if target.exists() or target.is_symlink():
        raise ValueError(f'Output input link already differs: {target}')
    target.symlink_to(os.path.relpath(source, target.parent))


def mask_geometry(mask, dilation):
    expanded = cv2.dilate(mask, np.ones((dilation, dilation), np.uint8), iterations=2)
    # LaMa blends through a 5x5 Gaussian blur; this is its exact nonzero support.
    support = cv2.GaussianBlur(expanded.astype(np.float32)/255, (5, 5), 0) > 0
    return expanded, support


def prepare_cuda_runtime():
    """Expose this environment's CUDA libraries before the dynamic loader starts."""
    directories = []
    for package in ['cublas','cudnn','cuda_runtime','cufft','curand','cuda_nvrtc','nvjitlink']:
        try:
            module = __import__('nvidia.'+package, fromlist=['lib'])
        except ImportError:
            continue
        path = Path(module.__path__[0])/'lib'
        if path.is_dir():
            directories.append(str(path))
    existing = os.environ.get('LD_LIBRARY_PATH', '').split(':')
    missing = [p for p in directories if p not in existing]
    if missing:
        environment = os.environ.copy()
        environment['LD_LIBRARY_PATH'] = ':'.join(missing+[p for p in existing if p])
        os.execve(sys.executable, [sys.executable, '-u', *sys.argv], environment)


def engine_bundle(cfg_paths, provider, threads):
    import torch
    from preprocess.DINOSAM import DINOSAMEngine
    from preprocess.Lama import LamaEngine
    from preprocess.VisualKpts import VisualKptsEngine
    from utils.utils_io import load_cfg
    import onnxruntime as ort
    from huggingface_hub import hf_hub_download

    torch.set_num_threads(threads)
    segmenter = DINOSAMEngine(load_cfg(str(cfg_paths['DINOSAM'])))
    segmenter.dino_model.eval()
    if provider == 'cuda' and segmenter.device != 'cuda':
        raise RuntimeError('CUDA was requested but DINO/SAM2 are not on GPU')
    # Keep the upstream LaMa preprocessing, inference and blending unchanged;
    # only configure session thread count/provider in this isolated adapter.
    lama = LamaEngine.__new__(LamaEngine)
    lama.cfg_path = str(cfg_paths['Lama'])
    lama.cfg = load_cfg(lama.cfg_path)
    model = hf_hub_download(lama.cfg.lama_repo_id, lama.cfg.lama_filename)
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = threads
    opts.inter_op_num_threads = 1
    opts.enable_profiling = True
    profile_dir = HERE/'post_runtime'
    profile_dir.mkdir(exist_ok=True)
    opts.profile_file_prefix = str(profile_dir/'lama')
    providers = ['CPUExecutionProvider'] if provider == 'cpu' else [
        ('CUDAExecutionProvider', {'device_id': 0, 'cudnn_conv_algo_search': 'HEURISTIC',
                                  'gpu_mem_limit': 6*1024**3, 'use_tf32': 0}),
        'CPUExecutionProvider']
    lama.session = ort.InferenceSession(model, sess_options=opts, providers=providers)
    actual = lama.session.get_providers()
    if provider == 'cuda' and 'CUDAExecutionProvider' not in actual:
        raise RuntimeError('Requested CUDA LaMa but ONNX Runtime fell back to CPU')
    lama.session.disable_fallback()
    # Check actual execution, not just advertised provider availability.
    lama.inpaint(np.zeros((512,512,3), np.uint8), np.full((512,512),255,np.uint8))
    profile = Path(lama.session.end_profiling())
    events = json.loads(profile.read_text())
    kernel_counts = {}
    for event in events:
        execution_provider = event.get('args', {}).get('provider')
        if execution_provider and event.get('name', '').endswith('_kernel_time'):
            kernel_counts[execution_provider] = kernel_counts.get(execution_provider, 0)+1
    if provider == 'cuda' and kernel_counts.get('CUDAExecutionProvider', 0) == 0:
        raise RuntimeError('LaMa profiling did not record CUDA execution')
    provenance = dict(segmentation_device=segmenter.device, lama_providers=actual,
                      lama_model_sha256=digest(model), torch_version=torch.__version__,
                      dino_revision=getattr(segmenter.dino_model.config, '_commit_hash', None),
                      sam2_model_sha256=digest(hf_hub_download(segmenter.cfg.sam2_repo_id,
                                                             segmenter.cfg.sam2_checkpoint_name)),
                      onnxruntime_version=ort.__version__, lama_warmup_kernel_counts=kernel_counts)
    print('Runtime:', provenance, flush=True)
    return segmenter, lama, VisualKptsEngine(str(cfg_paths['VisualKpts'])), provenance


def panel(image, title):
    result = np.zeros((548, 640, 3), np.uint8)
    result[28:] = cv2.resize(image, (640, 520), interpolation=cv2.INTER_AREA)
    cv2.putText(result, title, (10, 20), cv2.FONT_HERSHEY_SIMPLEX, .48,
                (240, 240, 240), 1, cv2.LINE_AA)
    return result


def make_comparison(image, mask, removed, rendered, quality):
    overlay = image.copy()
    selected = mask > 0
    overlay[selected] = (.55*overlay[selected]+.45*np.array([50, 60, 255])).astype(np.uint8)
    state = {-1: 'UNKNOWN', 0: 'OPEN', 1: 'CLOSED'}[quality['grasp_state']]
    top = np.hstack([panel(image, f"Original | source frame {quality['source_frame_index']}"),
                     panel(overlay, f"DINO + SAM2 | {quality['mask_status']}")])
    bottom = np.hstack([panel(removed, '9. LaMa | removed region is synthesized'),
                        panel(rendered, f"10. HumanEgo virtual gripper | {state}"+
                              ('' if quality['gripper_rendered'] else ' | pose unavailable'))])
    return np.vstack([top, bottom])


def check_video(path, expected):
    info = json.loads(subprocess.check_output([str(HERE/'.env/bin/ffprobe'), '-v', 'error',
        '-count_frames', '-select_streams', 'v:0', '-show_entries',
        'stream=codec_name,pix_fmt,width,height,nb_read_frames', '-of', 'json', str(path)], text=True))['streams'][0]
    assert int(info['nb_read_frames']) == expected
    assert info['codec_name'] == 'h264' and info['pix_fmt'] == 'yuv420p'
    subprocess.run([str(HERE/'.env/bin/ffmpeg'), '-v', 'error', '-xerror', '-threads', '1',
                    '-i', str(path), '-f', 'null', '-'], capture_output=True, check=True)
    return dict(info, full_decode_passed=True)


def process_episode(source, output, cfg_paths, engines, args):
    import torch
    segmenter, lama, renderer, runtime = engines
    dest = output/source.name
    dest.mkdir(parents=True, exist_ok=True)
    source_report = json.loads((source/'report.json').read_text())
    assert source_report['status'] == 'passed'
    with np.load(source/'camera.npz') as data:
        camera = dict(data)
    with np.load(source/'hands_processed.npz') as data:
        hands = dict(data)
    count = len(camera['timestamp_us'])
    if args.frame_limit:
        count = min(count, args.frame_limit)
    source_hashes = {name: digest(source/name) for name in
                     ['camera.npz', 'hands_processed.npz', 'actions_processed.npz', 'report.json']}
    signature_data = dict(source_sha256=source_hashes, frames=count, script_sha256=digest(__file__),
                          configs={name: digest(path) for name, path in cfg_paths.items()},
                          upstream_sha256={name: digest(ROOT/'preprocess'/name)
                                           for name in ['DINOSAM.py','Lama.py','VisualKpts.py']},
                          runtime=runtime,
                          max_mask_fraction=args.max_mask_fraction)
    signature = hashlib.sha256(json.dumps(signature_data, sort_keys=True).encode()).hexdigest()
    if (dest/'report.json').exists():
        previous = json.loads((dest/'report.json').read_text())
        if previous.get('signature') != signature:
            raise ValueError(f'{dest} has a different configuration/input. Choose a separate --output.')
    write_json(dest/'report.json', dict(sequence=source.name, status='running', signature=signature,
                                       frames=count, provenance=signature_data))
    image_paths = []
    for i in range(count):
        frame = dest/'preprocess/all_data'/f'{i:05d}'
        frame.mkdir(parents=True, exist_ok=True)
        original = source/'preprocess/all_data'/f'{i:05d}'
        for name in ['rgb.png', 'aria_cam_rgb.json', 'egoforce_hands.json', 'quality.json']:
            link_input(original/name, frame/name)
        link_input(frame/'egoforce_hands.json', frame/'aria_hands.json')
        image_paths.append(str(frame/'rgb.png'))
    # Reuse the actual upstream sequence renderer (its Aria gripper approaches
    # along +Y; the separate robot single-frame helper has a different convention).
    renderer.cotracker_data = None
    renderer._load_global_data(str(dest), str(cfg_paths['VisualKpts']), image_paths)
    for i in range(count):
        if not camera['camera_pose_valid'][i]:
            renderer.preloaded_cams[i] = None
        if not hands['pose_valid'][i]:
            renderer.preloaded_hands[i] = None
    temporary = dest/'comparison.partial.mp4'
    encoder = subprocess.Popen([str(HERE/'.env/bin/ffmpeg'), '-y', '-v', 'error',
        '-f', 'rawvideo', '-pix_fmt', 'bgr24', '-s', '1280x1096', '-r', '30', '-i', '-',
        '-an', '-c:v', 'libx264', '-threads', '2', '-pix_fmt', 'yuv420p', '-crf', '20',
        '-movflags', '+faststart', str(temporary)], stdin=subprocess.PIPE)
    records = []
    selected = sorted({0, count//4, count//2, 3*count//4, count-1})
    started = time.monotonic()
    try:
        for i, path in enumerate(image_paths):
            frame = Path(path).parent
            image = cv2.imread(path)
            assert image is not None and image.shape == (780, 960, 3)
            quality_path = frame/'post_quality.json'
            cached = json.loads(quality_path.read_text()) if quality_path.exists() else {}
            products = ['mask_arm.png', 'mask_arm_dilated.png', 'rgb_WoArm.png',
                        'rgb_WArmObjKpts.png', 'rgb_WoArm_WArmObjKpts.png']
            if cached.get('signature') == signature and all((frame/name).exists() for name in products):
                quality = cached
                mask = cv2.imread(str(frame/'mask_arm.png'), 0)
                removed = cv2.imread(str(frame/'rgb_WoArm.png'))
                rendered = cv2.imread(str(frame/'rgb_WoArm_WArmObjKpts.png'))
            else:
                tick = time.monotonic()
                # SAM2 expects RGB; Grounding DINO's upstream method converts BGR itself.
                with torch.inference_mode():
                    segmenter.predictor.set_image(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
                    mask, confidence, boxes, box_confidences = segmenter.predict_frame_internal(
                        image, segmenter.cfg.dinosam_prompt.arm)
                mask = np.zeros(image.shape[:2], np.uint8) if mask is None else mask
                fraction = float(np.mean(mask > 0))
                status = 'ok' if 0 < fraction <= args.max_mask_fraction else (
                    'no_detection' if fraction == 0 else 'oversized_mask_rejected')
                expanded, support = mask_geometry(mask, int(lama.cfg.lama_mask_dilation))
                removed = lama.inpaint(image, mask) if status == 'ok' else image.copy()
                assert removed.shape == image.shape
                np.testing.assert_array_equal(removed[~support], image[~support])
                write_image(frame/'mask_arm.png', mask)
                write_image(frame/'mask_arm_dilated.png', expanded)
                write_image(frame/'rgb_WoArm.png', removed)
                rendered = renderer.process(path, str(cfg_paths['VisualKpts']), i, image_paths, str(dest))
                assert rendered is not None and rendered.shape == image.shape
                valid_pose = bool(hands['pose_valid'][i] and camera['camera_pose_valid'][i])
                if not valid_pose:
                    np.testing.assert_array_equal(rendered, removed)
                quality = dict(signature=signature, idx=i,
                    source_frame_index=int(camera['source_frame_index'][i]), timestamp_us=int(camera['timestamp_us'][i]),
                    mask_status=status, mask_area_fraction=fraction, mask_detector_confidence=float(confidence),
                    boxes=[] if boxes is None else boxes.tolist(),
                    box_confidences=[] if box_confidences is None else box_confidences.tolist(),
                    inpainting_applied=status == 'ok', gripper_pose_valid=valid_pose,
                    gripper_rendered=bool(valid_pose and np.any(rendered != removed)),
                    pose_source=int(hands['pose_source'][i]), grasp_state=int(hands['grasp_state_heuristic'][i]),
                    grasp_threshold_m=float(hands['grasp_threshold_m']),
                    post_training_candidate=valid_pose and status == 'ok' and bool(np.any(rendered != removed)),
                    visual_reviewed=False,
                    outside_inpainting_support_unchanged=True, elapsed_s=time.monotonic()-tick)
                write_json(quality_path, quality)
            comparison = make_comparison(image, mask, removed, rendered, quality)
            encoder.stdin.write(comparison.tobytes())
            if i in selected:
                write_image(dest/f'preview_{i:05d}.jpg', comparison)
            records.append(quality)
            if i % 10 == 0 or i == count-1:
                print(f'{source.name}: {i+1}/{count}, mask={quality["mask_status"]}, '
                      f'elapsed={time.monotonic()-started:.1f}s', flush=True)
    finally:
        encoder.stdin.close()
        code = encoder.wait()
        if code:
            raise RuntimeError(f'Video encoder failed: {code}')
    assert len(records) == count
    temporary.replace(dest/'comparison.mp4')
    video = check_video(dest/'comparison.mp4', count)
    assert all(digest(source/name) == value for name, value in source_hashes.items())
    report = dict(sequence=source.name, status='passed', signature=signature, provenance=signature_data,
        source=str(source), frames=count, source_start_frame=int(camera['source_frame_index'][0]),
        source_end_frame=int(camera['source_frame_index'][count-1]),
        complete_episode=count == len(camera['timestamp_us']),
        masks_ok=sum(r['mask_status'] == 'ok' for r in records),
        masks_missing=sum(r['mask_status'] == 'no_detection' for r in records),
        masks_rejected=sum(r['mask_status'] == 'oversized_mask_rejected' for r in records),
        gripper_rendered_frames=sum(r['gripper_rendered'] for r in records),
        candidate_frames=sum(r['post_training_candidate'] for r in records),
        grasp_threshold_m=float(hands['grasp_threshold_m']), runtime=runtime, video_validation=video,
        preview_indices=selected, elapsed_s=time.monotonic()-started,
        upstream_sha256={name: digest(ROOT/'preprocess'/name) for name in ['DINOSAM.py','Lama.py','VisualKpts.py']},
        notes=['Original HumanEgo DINOSAMEngine, LamaEngine.inpaint and VisualKptsEngine.process reused.',
               'Arm-only segmentation; SAM2 receives RGB. No object tracking or object pose estimation.',
               'LaMa runtime provider/thread configuration adapted; its image/mask processing is unchanged.',
               'Virtual gripper uses the Aria +Y approach convention and existing processed marker-world poses.',
               'WArmObjKpts filenames follow upstream compatibility; no object keypoints are added.',
               'Mask existence and format validation do not establish visual correctness. Inpainted pixels are synthesized.',
               'Invalid poses remain invalid and no gripper is drawn; actions and source inputs are unchanged.'])
    write_json(dest/'report.json', report)
    write_json(dest/'frames.json', records)
    return report


def build_review(output):
    records = [json.loads(p.read_text()) for p in sorted(output.glob('ego_*/report.json'))]
    records = [r for r in records if r['status'] == 'passed']
    write_json(output/'summary.json', dict(sequences=len(records), frames=sum(r['frames'] for r in records), episodes=records))
    buttons = ''.join(f'<button data-i="{i}">{html.escape(r["sequence"][-6:])} · {r["frames"]} 帧</button>'
                      for i, r in enumerate(records))
    data = json.dumps(records, ensure_ascii=False).replace('</', '<\\/')
    page = '''<!doctype html><html lang="zh"><meta charset="utf-8"><title>HumanEgo 去手与虚拟夹爪</title>
<style>body{background:#131b25;color:#e4eaf0;font:16px system-ui;margin:24px}p{line-height:1.6}main{display:grid;grid-template-columns:180px 1fr;gap:20px}button{display:block;width:100%;padding:12px;background:#213447;color:white;border:1px solid #4a6077;cursor:pointer}button.active{background:#175f79}video{width:100%;max-height:78vh;background:#080c10}img{width:100%;margin:12px 0}a{color:#91dafa}#stats{white-space:pre-wrap}</style>
<h1>第 9、10 步：去手与虚拟夹爪</h1><p>左上：原图；右上：手臂分割；左下：LaMa 去手；右下：去手后绘制虚拟夹爪。开闭标签沿用 55 mm 阈值；暖色为张开，紫白色为闭合。</p>
<p>修复区域由模型生成，请重点检查物体、桌面边缘和 marker 是否被误擦。<a href="../">返回动作检查</a> · <a href="README.md">处理说明</a></p>
<main><aside>BUTTONS</aside><section><h2 id="name"></h2><video id="video" controls preload="metadata"></video><p id="stats"></p><a id="report">本段报告</a><div id="previews"></div></section></main>
<script>const records=DATA;function select(i){const r=records[i];document.querySelectorAll('button').forEach(b=>b.classList.toggle('active',Number(b.dataset.i)===i));document.getElementById('name').textContent=r.sequence;document.getElementById('video').src=r.sequence+'/comparison.mp4?v='+r.signature;document.getElementById('report').href=r.sequence+'/report.json';document.getElementById('stats').textContent=`原视频帧 ${r.source_start_frame}–${r.source_end_frame}；共 ${r.frames} 帧。\n分割有输出 ${r.masks_ok} 帧；未检出 ${r.masks_missing} 帧；大面积掩码拒绝 ${r.masks_rejected} 帧；绘制夹爪 ${r.gripper_rendered_frames} 帧。`;document.getElementById('previews').innerHTML=r.preview_indices.map(j=>`<img loading="lazy" src="${r.sequence}/preview_${String(j).padStart(5,'0')}.jpg?v=${r.signature}">`).join('');}document.querySelectorAll('button').forEach(b=>b.onclick=()=>select(Number(b.dataset.i)));if(records.length)select(0);</script></html>'''
    (output/'index.html').write_text(page.replace('BUTTONS', buttons).replace('DATA', data))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, default=HERE/'process_output')
    parser.add_argument('--output', type=Path, default=HERE/'post_output')
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument('--sequences', nargs='+')
    selection.add_argument('--all', action='store_true')
    parser.add_argument('--frame-limit', type=int, default=0, help='Smoke check only; 0 keeps the entire episode')
    parser.add_argument('--lama-provider', choices=['auto','cpu','cuda'], default='cuda')
    parser.add_argument('--threads', type=int, default=4)
    parser.add_argument('--max-mask-fraction', type=float, default=.5)
    parser.add_argument('--gripper-open-m', type=float, default=.18)
    parser.add_argument('--gripper-closed-m', type=float, default=.05)
    parser.add_argument('--publish-review', action='store_true', help='Link this review under process_output/post/')
    args = parser.parse_args()
    if args.frame_limit < 0 or args.threads < 1 or not 0 < args.max_mask_fraction <= 1:
        parser.error('Invalid frame limit, thread count or mask fraction')
    if not 0 < args.gripper_closed_m <= args.gripper_open_m:
        parser.error('Gripper widths must satisfy 0 < closed <= open')
    args.input, args.output = args.input.resolve(), args.output.resolve()
    if args.input == args.output or args.output == ROOT/'ego_data':
        parser.error('Output must be separate from source data')
    folders = sorted(p for p in args.input.glob('ego_*') if (p/'hands_processed.npz').exists())
    if args.sequences:
        folders = [p for p in folders if any(p.name.endswith(s) for s in args.sequences)]
    elif not args.all:
        folders = folders[:1]
    if not folders:
        parser.error('No matching processed episodes')
    args.output.mkdir(parents=True, exist_ok=True)
    link_input(HERE/'POST_PROCESS.md', args.output/'README.md')
    cfg_dir = args.output/'cfg'
    cfg_dir.mkdir(exist_ok=True)
    paths = {}
    for name in ['DINOSAM','Lama','VisualKpts']:
        data = yaml.safe_load((ROOT/'cfg/preprocess/base'/f'{name}.yaml').read_text())
        if name == 'DINOSAM':
            data['dinosam_prompt'] = {'arm': 'human arms . human hands .'}
        elif name == 'VisualKpts':
            data['visualkpts_gripper_width_max'] = args.gripper_open_m
            data['visualkpts_gripper_width_min'] = args.gripper_closed_m
        path = cfg_dir/f'{name}.yaml'
        content = yaml.safe_dump(data, sort_keys=False)
        if path.exists() and path.read_text() != content:
            raise ValueError('Output configs differ; use a new --output directory')
        path.write_text(content)
        paths[name] = path
    cv2.setNumThreads(1)
    if args.lama_provider != 'cpu':
        prepare_cuda_runtime()
    engines = engine_bundle(paths, args.lama_provider, args.threads)
    try:
        for source in folders:
            process_episode(source, args.output, paths, engines, args)
            build_review(args.output)
    finally:
        engines[0].cleanup()
    if args.publish_review:
        link_input(args.output, args.input/'post')
        index = args.input/'index.html'
        if index.exists() and 'href="post/"' not in index.read_text():
            index.write_text(index.read_text().replace('<main>', '<p><a href="post/">查看第 9、10 步：去手与虚拟夹爪</a></p><main>', 1))
    print('Completed:', args.output, flush=True)


if __name__ == '__main__':
    main()
