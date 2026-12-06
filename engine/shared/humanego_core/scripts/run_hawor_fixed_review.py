#!/usr/bin/env python3
"""Run official HaWoR temporal inference on verified fixed-camera captures.

Keeps every original frame and timestamp, uses the calibrated fixed-camera
extrinsics instead of SLAM, and publishes raw monocular hands beside measured
RGB-D. No depth fitting, trajectory smoothing, or missing-hand infilling.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
UPSTREAM = ROOT / 'benchmarks/HaWoR'
if sys.version_info[:2] == (3, 11):
    sys.path.insert(0, str(ROOT / 'benchmarks/HaWoR_runtime/deps'))
os.environ.setdefault('OMP_NUM_THREADS', '4')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '4')
os.environ.setdefault('YOLO_CONFIG_DIR', str(ROOT / 'benchmarks/HaWoR_runtime/yolo'))
os.environ.setdefault('PYOPENGL_PLATFORM', 'egl')

import cv2
import h5py
import numpy as np


def read(path):
    return json.loads(Path(path).read_text())


def plain(value):
    if isinstance(value, np.ndarray):
        return plain(value.tolist())
    if isinstance(value, (np.integer, np.bool_)):
        return value.item()
    if isinstance(value, (float, np.floating)):
        return float(value) if np.isfinite(value) else None
    if isinstance(value, dict):
        return {str(k): plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [plain(v) for v in value]
    return value


def write(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(plain(data), ensure_ascii=False, allow_nan=False, separators=(',', ':')))
    temporary.replace(path)


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def transform(matrix, points):
    return np.einsum('tij,tnj->tni', matrix[:, :3, :3], points) + matrix[:, None, :3, 3]


def prepare(args):
    names = sorted(p.name for p in args.raw.glob('episode_*') if (p / 'episode.hdf5').is_file())[:args.limit]
    if len(names) != args.limit:
        raise ValueError(f'Expected {args.limit} episodes, got {len(names)}')
    manifest = dict(camera='fix', method='HaWoR official temporal model', episodes=[],
                    upstream='https://github.com/ThunderVVV/HaWoR',
                    upstream_commit=subprocess.check_output(['git', '-C', str(UPSTREAM), 'rev-parse', 'HEAD'], text=True).strip(),
                    conventions='Optical camera: +X right, +Y down, +Z forward; metres. Marker: inverse(T_camera_marker).',
                    camera_motion='Known fixed camera, existing calibrated marker extrinsics; no estimated SLAM.',
                    inference='Official full 32-block ViT-H, space-time and motion modules, 16-frame windows.',
                    missing_frames='No motion infiller. Detector gaps <=5 frames use interpolated boxes and are explicitly flagged; longer gaps stay absent.',
                    depth_use='Measured depth is for visualization and diagnostics only. No fitted scale, translation, or smoothing.')
    for name in names:
        dest = args.output / 'episodes' / name
        inputs = dest / 'input'
        inputs.mkdir(parents=True, exist_ok=True)
        source = args.raw / name / 'episode.hdf5'
        receipt = read(source.parent / '.transfer_verified.json')
        if receipt['status'] != 'verified' or source.stat().st_size != receipt['bytes']:
            raise ValueError('Source does not match verified capture: ' + name)
        prior = read(args.reference / 'pointcloud/fix' / name / 'episode.json')
        if prior['source_hdf5_sha256'] != receipt['sha256']:
            raise ValueError('Point cloud source identity differs: ' + name)
        with h5py.File(source, 'r') as capture:
            meta = json.loads(capture.attrs['metadata_json'])
            records = [json.loads(v) for v in capture['frames']]
            n = len(records)
            if meta['status'] != 'completed' or int(capture.attrs['committed_frames']) != n or prior['frames'] != n:
                raise ValueError('Incomplete or mismatched capture')
            camera = meta['cameras']['fix']
            K = np.array(camera['left']['K'], np.float64)
            np.testing.assert_allclose(K, prior['K'], atol=1e-9, rtol=0)
            ids = np.array([r['index'] for r in records], np.int64)
            timestamps = np.array([r['fix']['image_timestamp_ns'] for r in records], np.int64)
            np.testing.assert_array_equal(ids, [r['index'] for r in prior['frames_data']])
            relative_time = (timestamps - timestamps[0]) / 1e9
            np.testing.assert_allclose(relative_time, [r['time_s'] for r in prior['frames_data']], atol=1e-8)
            for index in range(n):
                path = inputs / f'{index:06d}.png'
                if not path.exists():
                    rgb = capture['data/fix_left_rgb'][index]
                    if not cv2.imwrite(str(path), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_PNG_COMPRESSION, 1]):
                        raise IOError(path)
            np.savez_compressed(dest / 'capture.npz', K=K, frame_index=ids,
                                image_timestamp_ns=timestamps, time_s=relative_time,
                                T_camera_marker=np.array([r['T_head_marker'] for r in prior['frames_data']]),
                                marker_valid=np.array([r['marker_valid'] for r in prior['frames_data']]))
            item = dict(episode=name, frames=n, source=str(source), source_sha256=receipt['sha256'],
                        source_bytes=source.stat().st_size, camera=camera, fps=(n-1)/relative_time[-1],
                        input='Lossless PNG directly from each HDF5 fix_left_rgb frame; no FPS resampling.',
                        input_rgb_sha256=hashlib.sha256(b''.join((inputs / f'{i:06d}.png').read_bytes() for i in range(n))).hexdigest(),
                        pointcloud_source=str(args.reference / 'pointcloud/fix' / name / 'episode.json'))
        write(dest / 'input.json', item)
        manifest['episodes'].append(item)
        print('PREPARED', name, n, flush=True)
    manifest['total_frames'] = sum(item['frames'] for item in manifest['episodes'])
    write(args.output / 'manifest.json', manifest)


def load_model():
    import torch
    sys.path.insert(0, str(UPSTREAM))
    from hawor.configs import get_config
    from lib.models.hawor import HAWOR
    torch.set_num_threads(4)
    torch.set_grad_enabled(False)
    cfg = get_config(str(UPSTREAM / 'weights/hawor/model_config.yaml'), update_cachedir=True)
    cfg.defrost()
    cfg.MANO.MODEL_PATH = str(UPSTREAM / '_DATA/data/mano')
    cfg.MANO.MEAN_PARAMS = str(UPSTREAM / '_DATA/data/mano_mean_params.npz')
    cfg.MODEL.BBOX_SHAPE = [192, 256]
    cfg.freeze()
    checkpoint = UPSTREAM / 'weights/hawor/checkpoints/hawor.ckpt'
    model = HAWOR(cfg)
    saved = torch.load(checkpoint, map_location='cpu', weights_only=False)
    state = saved['state_dict']
    mismatch = model.load_state_dict(state, strict=False)
    missing_parameters = set(mismatch.missing_keys) & set(dict(model.named_parameters()))
    if missing_parameters or mismatch.unexpected_keys:
        raise RuntimeError(f'Checkpoint mismatch: {mismatch}')
    del state, saved
    model = model.float().cuda().eval()
    assert len(model.backbone.blocks) == 32 and model.st_module is not None and model.motion_module is not None
    contract = dict(checkpoint_sha256=sha(checkpoint), config_sha256=sha(UPSTREAM / 'weights/hawor/model_config.yaml'),
                    mano_sha256=sha(UPSTREAM / '_DATA/data/mano/MANO_RIGHT.pkl'),
                    detector_sha256=sha(UPSTREAM / 'weights/external/detector.pt'),
                    parameter_count=sum(p.numel() for p in model.parameters()), precision='float32',
                    torch=str(torch.__version__), gpu=torch.cuda.get_device_name(),
                    missing_buffers=mismatch.missing_keys,
                    calibration='Official inference uses the image centre; full translations are converted to calibrated principal point via t_xy += (c_image-c_calibrated)*t_z/f.',
                    left_hand='Canonical right MANO vertices/joints mirrored across camera X, with official do_flip translation.')
    return model, contract


def get_detections(detector, image_paths, name, destination):
    path = destination / 'detections.json'
    if path.exists():
        return read(path)
    detections = []
    for i, image in enumerate(image_paths):
        result = detector.predict(str(image), conf=.2, device=0, verbose=False)[0]
        row = []
        for box, confidence, side in zip(result.boxes.xyxy.cpu().numpy(), result.boxes.conf.cpu().numpy(), result.boxes.cls.cpu().numpy()):
            row.append(dict(bbox=box.tolist(), confidence=float(confidence), is_right=int(side)))
        detections.append(row)
        if i % 40 == 0:
            print('DETECT', name, i, '/', len(image_paths), flush=True)
    write(path, detections)
    return detections


def detect(args):
    from ultralytics import YOLO
    detector = YOLO(str(UPSTREAM / 'weights/external/detector.pt'))
    for item in read(args.output / 'manifest.json')['episodes']:
        dest = args.output / 'episodes' / item['episode']
        paths = [dest / 'input' / f'{i:06d}.png' for i in range(item['frames'])]
        get_detections(detector, paths, item['episode'], dest)


def infer(args):
    import torch
    from ultralytics import YOLO
    model, contract = load_model()
    write(args.output / 'runtime.json', contract)
    np.save(args.output / 'mano_faces.npy', model.mano.faces.astype('<u4'))
    detector = YOLO(str(UPSTREAM / 'weights/external/detector.pt'))
    manifest = read(args.output / 'manifest.json')
    for item in manifest['episodes']:
        name, n = item['episode'], item['frames']
        dest = args.output / 'episodes' / name
        result_path = dest / 'hawor.npz'
        if result_path.exists():
            print('CACHED', name, flush=True)
            continue
        started = time.time()
        image_paths = np.array([str(dest / 'input' / f'{i:06d}.png') for i in range(n)])
        detections = get_detections(detector, image_paths, name, dest)
        boxes = np.full((2, n, 4), np.nan, np.float32)
        scores = np.zeros((2, n), np.float32)
        detected = np.zeros((2, n), bool)
        for i, row in enumerate(detections):
            for side in [0, 1]:
                candidates = [d for d in row if d['is_right'] == side]
                if candidates:
                    best = max(candidates, key=lambda d: d['confidence'])
                    boxes[side, i] = best['bbox']
                    scores[side, i] = best['confidence']
                    detected[side, i] = True
        valid = detected.copy()
        # Interpolate only bounded short gaps. Preserve exact detector provenance.
        for side in [0, 1]:
            indices = np.flatnonzero(detected[side])
            for a, b in zip(indices[:-1], indices[1:]):
                if 1 < b-a <= 6:
                    for i in range(a+1, b):
                        boxes[side, i] = boxes[side, a] + (boxes[side, b] - boxes[side, a]) * ((i-a)/(b-a))
                        valid[side, i] = True
        data = {k: np.full(shape, np.nan, np.float32) for k, shape in {
            'joints_camera_m': (2,n,21,3), 'vertices_camera_m': (2,n,778,3),
            'rotation_canonical': (2,n,16,3,3), 'betas': (2,n,10), 'translation_camera_m': (2,n,3)
        }.items()}
        K = np.array(item['camera']['left']['K'])
        width, height = item['camera']['left']['image_size']
        np.testing.assert_allclose(K[0,0], K[1,1], atol=1e-8)
        for side in [0,1]:
            indices = np.flatnonzero(valid[side])
            if not len(indices):
                continue
            chunks = np.split(indices, np.flatnonzero(np.diff(indices) != 1)+1)
            for ids in chunks:
                print('HAWOR', name, 'left' if side==0 else 'right', int(ids[0]), int(ids[-1]), flush=True)
                prediction = model.inference(image_paths[ids], boxes[side, ids].copy(), img_focal=float(K[0,0]),
                                             img_center=[width/2, height/2], do_flip=(side==0))
                rot, betas = prediction['pred_rotmat'].cuda(), prediction['pred_shape'].cuda()
                output = model.mano(global_orient=rot[:, :1], hand_pose=rot[:, 1:], betas=betas, pose2rot=False)
                vertices = output.vertices.cpu().numpy()
                joints = output.joints.cpu().numpy()
                if side == 0:
                    vertices[...,0] *= -1
                    joints[...,0] *= -1
                translation = prediction['pred_trans'][:,0].numpy().copy()
                translation[:,0] += (width/2-K[0,2]) * translation[:,2] / K[0,0]
                translation[:,1] += (height/2-K[1,2]) * translation[:,2] / K[1,1]
                data['vertices_camera_m'][side,ids] = vertices + translation[:,None]
                data['joints_camera_m'][side,ids] = joints + translation[:,None]
                data['translation_camera_m'][side,ids] = translation
                data['rotation_canonical'][side,ids] = rot.cpu().numpy()
                data['betas'][side,ids] = betas.cpu().numpy()
        capture = dict(np.load(dest / 'capture.npz', allow_pickle=False))
        data.update(detected=detected, valid=valid, bbox_interpolated=valid & ~detected,
                    boxes_xyxy=boxes, detector_confidence=scores, **capture)
        for field in ['joints', 'vertices']:
            source = data[field+'_camera_m']
            marker = np.stack([transform(np.linalg.inv(capture['T_camera_marker']), source[side]) for side in [0,1]])
            marker[:,~capture['marker_valid']] = np.nan
            data[field+'_marker_m'] = marker.astype(np.float32)
            for side in [0,1]:
                restored = transform(capture['T_camera_marker'], marker[side])
                mask = valid[side] & capture['marker_valid']
                np.testing.assert_allclose(restored[mask], source[side,mask], atol=2e-7, rtol=0)
        for field in ['joints_camera_m', 'vertices_camera_m']:
            if not np.isfinite(data[field][valid]).all():
                raise ValueError('Nonfinite HaWoR result')
        np.savez_compressed(result_path, **data)
        write(dest / 'inference.json', dict(episode=name, seconds=time.time()-started,
              detected_frames=detected.sum(axis=1), reconstructed_frames=valid.sum(axis=1),
              interpolated_box_frames=(valid & ~detected).sum(axis=1), hands=['left','right'],
              result_sha256=sha(result_path), runtime=contract))
        print('INFERRED', name, round(time.time()-started,2), valid.sum(axis=1).tolist(), flush=True)


def export(args):
    manifest = read(args.output / 'manifest.json')
    np.load(args.output / 'mano_faces.npy').astype('<u4').tofile(args.output / 'mano_faces.bin')
    (args.output / 'index.html').write_text((ROOT / 'scripts/hawor_fixed_viewer.html').read_text())
    summary = []
    for item in manifest['episodes']:
        name, n = item['episode'], item['frames']
        dest = args.output / 'episodes' / name
        pred = dict(np.load(dest / 'hawor.npz', allow_pickle=False))
        prior_path = args.reference / 'pointcloud/fix' / name / 'episode.json'
        prior = read(prior_path)
        frames = []
        validation = dict(source_sha256=sha(item['source']), sampled_cloud_frames=[],
                          max_cloud_coordinate_error_m=0., source_rgb_samples_exact=True)
        if validation['source_sha256'] != item['source_sha256']:
            raise ValueError('Source checksum changed: ' + name)
        z_errors = np.full((2,n,21), np.nan, np.float32)
        K = pred['K']
        with h5py.File(item['source'], 'r') as capture:
            for i, old in enumerate(prior['frames_data']):
                depth = capture['data/fix_depth_m'][i]
                if i in {0,n//2,n-1}:
                    pixels = np.load(prior_path.parent / old['cloud'].replace('.cloud.bin','.pixels.npy'))
                    cloud_bytes = (prior_path.parent / old['cloud']).read_bytes()
                    points = np.frombuffer(cloud_bytes, '<f4', count=old['point_count']*3).reshape(-1,3)
                    colors = np.frombuffer(cloud_bytes, 'u1', offset=old['point_count']*12).reshape(-1,3)
                    rows, columns = pixels.astype(np.int64).T
                    camera_points = (np.c_[columns,rows,np.ones(len(rows))] @ np.linalg.inv(K).T) * depth[rows,columns,None]
                    expected = transform(np.linalg.inv(pred['T_camera_marker'][i:i+1]), camera_points[None])[0] if old['marker_valid'] else camera_points
                    np.testing.assert_allclose(points, expected, atol=3e-7, rtol=0)
                    source_rgb = capture['data/fix_left_rgb'][i]
                    np.testing.assert_array_equal(colors,source_rgb[rows,columns])
                    np.testing.assert_array_equal(cv2.imread(str(dest/'input'/f'{i:06d}.png'))[:,:,::-1],source_rgb)
                    validation['sampled_cloud_frames'].append(i)
                    validation['max_cloud_coordinate_error_m'] = max(validation['max_cloud_coordinate_error_m'],float(np.max(np.abs(points-expected))))
                hands = []
                for side in [0,1]:
                    if not pred['valid'][side,i]:
                        continue
                    joints = pred['joints_camera_m'][side,i]
                    q = joints @ K.T
                    uv = q[:,:2] / q[:,2:3]
                    for j, (x,y) in enumerate(uv):
                        col, row = int(round(x)), int(round(y))
                        if not (1 <= row < depth.shape[0]-1 and 1 <= col < depth.shape[1]-1):
                            continue
                        samples = depth[row-1:row+2,col-1:col+2]
                        samples = samples[np.isfinite(samples) & (samples>.1) & (samples<3)]
                        if len(samples):
                            z_errors[side,i,j] = joints[j,2] - np.median(samples)
                    marker = bool(old['marker_valid'])
                    frame = 'marker' if marker else 'camera'
                    vertices = pred[f'vertices_{frame}_m'][side,i]
                    mesh_path = f'{i:06d}.{side}.mesh.bin'
                    vertices.astype('<f4').tofile(dest / mesh_path)
                    hands.append(dict(side='left' if side==0 else 'right', skeleton=pred[f'joints_{frame}_m'][side,i],
                         mesh=mesh_path, vertex_count=778, detected=pred['detected'][side,i],
                         interpolated_box=pred['bbox_interpolated'][side,i], confidence=pred['detector_confidence'][side,i],
                         depth_difference_mm=np.nanmedian(z_errors[side,i])*1000 if np.isfinite(z_errors[side,i]).any() else None))
                frames.append(dict(row=i,index=int(pred['frame_index'][i]),time_s=float(pred['time_s'][i]),
                       timestamp_ns=str(pred['image_timestamp_ns'][i]),marker_valid=old['marker_valid'],
                       T_camera_marker=old['T_head_marker'],point_count=old['point_count'],local_count=old['local_count'],
                       cloud=os.path.relpath(prior_path.parent / old['cloud'],dest),
                       rgb=os.path.relpath(prior_path.parent / old['rgb'],dest),
                       reference_skeleton=old['skeleton'],hands=hands))
        finite = z_errors[np.isfinite(z_errors)]
        stats = dict(episode=name,frames=n,detected_frames=pred['detected'].sum(axis=1),
                     reconstructed_frames=pred['valid'].sum(axis=1),hands=['left','right'],
                     median_signed_depth_difference_mm=float(np.median(finite)*1000) if len(finite) else None,
                     median_absolute_depth_difference_mm=float(np.median(np.abs(finite))*1000) if len(finite) else None,
                     depth_samples=len(finite),
                     diagnostic_note='Joint Z minus measured depth at its projected pixel; skin/joint offset, occlusion and background affect this. Not MPJPE or ground truth hand error.')
        np.savez_compressed(dest / 'depth_diagnostic.npz', joint_depth_difference_m=z_errors, frame_index=pred['frame_index'])
        write(dest / 'validation.json',validation)
        write(dest / 'episode.json', dict(episode=name,camera='fix',frames=n,fps=item['fps'],K=K,
                   image_size=item['camera']['left']['image_size'],frames_data=frames,stats=stats))
        summary.append(stats)
        print('EXPORTED', name, stats, flush=True)
    write(args.output / 'summary.json', dict(episodes=summary,total_frames=manifest['total_frames'],
           model='HaWoR official temporal camera reconstruction with calibrated fixed-camera extrinsics',
           depth_fitting=False, motion_infiller=False, slam=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--raw', type=Path, default=ROOT / 'our_data/1112_50')
    parser.add_argument('--reference', type=Path, default=ROOT / 'our_data/1112_50_marker')
    parser.add_argument('--output', type=Path, default=ROOT / 'our_data/1112_50_hawor_fix5')
    parser.add_argument('--limit', type=int, default=5)
    parser.add_argument('--stage', choices=['prepare','detect','infer','export','all'], default='all')
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    cv2.setNumThreads(1)
    for name, function in [('prepare',prepare),('detect',detect),('infer',infer),('export',export)]:
        if args.stage in [name,'all']:
            function(args)


if __name__ == '__main__':
    main()
