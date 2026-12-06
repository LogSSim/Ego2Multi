"""Portable 1118 recipe on verified captures and immutable baseline components."""
from __future__ import annotations

from dataclasses import asdict, replace
import hashlib
import json
import os
from pathlib import Path
import shutil
import time

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def read(path):
    with np.load(path, allow_pickle=False) as data:
        return {k: data[k].copy() for k in data.files}


def plain(value):
    if isinstance(value, dict): return {str(k): plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)): return [plain(v) for v in value]
    if isinstance(value, np.ndarray): return plain(value.tolist())
    if isinstance(value, np.generic): return plain(value.item())
    if isinstance(value, float) and not np.isfinite(value): return None
    return value


def write(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f'.{os.getpid()}.tmp')
    temporary.write_text(json.dumps(plain(value), ensure_ascii=False, allow_nan=False, separators=(',', ':')) + '\n')
    temporary.replace(path)


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def transform(matrix, points):
    return np.asarray(points) @ matrix[:3, :3].T + matrix[:3, 3]


def combine(normal, geometry, prediction, role):
    from skill_marker_xyz_smoothing import smooth_xyz
    from review_hawor_gripper_orientation import frames_from_joints, replace_rotation
    for data, key in [(geometry, 'head_image_timestamp_ns'), (prediction, 'image_timestamp_ns')]:
        np.testing.assert_array_equal(data['frame_index'], normal['frame_index'])
        np.testing.assert_array_equal(data[key], normal['head_image_timestamp_ns'])
    np.testing.assert_allclose(prediction['T_camera_marker'], geometry['T_head_marker'], atol=1e-10, equal_nan=True)
    smooth, smoothing = smooth_xyz(normal, .02, sigma_s=.10, support_s=.30, max_gap_s=.12)
    joints = prediction['joints_marker_m'][0]
    orientation, orientation_valid, diagnostics = frames_from_joints(
        joints, prediction['valid'][0] & geometry['head_marker_valid'])
    result = replace_rotation(smooth, orientation, orientation_valid, 'hawor_pinch')
    metadata = json.loads(str(result['metadata_json']))
    metadata.update(stage='selected_ours_hawor_pinch', recipe_id='ours_hawor_pinch_v1',
        camera_role=role, orientation_input_camera_role=role, independent_actual_camera_input=True,
        purpose='full-batch 1118 marker actions; offline processing', preview_candidate=False,
        head_orientation_inferred=role == 'head', original_binary_grasp_preserved=True,
        position_source='verified nn_v5 metric stereo thumb/index midpoint, bounded timestamp Gaussian',
        orientation_source='official full temporal HaWoR, same actual camera and capture',
        grasp_source='immutable baseline 0.90 close / 1.0 reopen labels',
        target_distance_monotonic_constraint=False, closure_hold=False, new_orientation_smoothing=False,
        original_grasp_and_rotation_preserved=False, original_rotation_preserved=False,
        ground_truth_pose_evaluation_completed=False)
    result.update(metadata_json=np.asarray(json.dumps(metadata, ensure_ascii=False)),
        orientation_valid=orientation_valid, orientation_tip_gap_m=diagnostics['gap_m'],
        orientation_approach_lever_m=diagnostics['approach_lever_m'],
        position_valid=normal['pose_valid'].copy(), marker_valid=geometry['head_marker_valid'].copy())
    for key in ['frame_index', 'head_image_timestamp_ns', 'time_s', 'grasp_state', 'grasp_valid']:
        np.testing.assert_array_equal(result[key], normal[key])
    displacement = np.linalg.norm(result['position_marker_m'] - normal['position_marker_m'], axis=1)
    assert np.nanmax(displacement, initial=0) <= .02000000001
    anchors = smoothing['endpoint_anchor_rows']
    np.testing.assert_array_equal(result['position_marker_m'][anchors], normal['position_marker_m'][anchors])
    valid = result['action_valid']
    rotation = result['rotation_matrix'][valid]
    if len(rotation):
        np.testing.assert_allclose(rotation.transpose(0, 2, 1) @ rotation,
                                   np.tile(np.eye(3), (len(rotation), 1, 1)), atol=1e-7)
        np.testing.assert_allclose(np.linalg.det(rotation), 1, atol=1e-7)
        np.testing.assert_allclose(result['action'][valid, 3:9].reshape(-1, 3, 2), rotation[:, :, :2], atol=0)
    assert not np.any(valid & (~orientation_valid | ~geometry['head_marker_valid']))
    report = dict(status='passed', frames=len(valid), valid_actions=int(valid.sum()),
        orientation_valid_frames=int(orientation_valid.sum()), marker_valid_frames=int(geometry['head_marker_valid'].sum()),
        baseline_valid_frames=int(normal['action_valid'].sum()), smoothing=smoothing,
        binary_grasp_and_timestamps_exact=True, ground_truth_pose_evaluation_completed=False)
    return result, report


def sample(depth, rgb, matrix, skeleton, local_limit=12000, scene_limit=6000):
    """Same deterministic measured-depth sampler used by the local viewer."""
    height, width = depth.shape
    valid = np.isfinite(depth) & (depth > .15) & (depth < 2.5)
    roi = np.zeros_like(valid)
    joints = skeleton[np.isfinite(skeleton).all(1) & (skeleton[:, 2] > .01)]
    if len(joints):
        uv = joints[:, :2] / joints[:, 2:] * [matrix[0, 0], matrix[1, 1]] + matrix[:2, 2]
        lo = np.maximum([0, 0], np.floor(uv.min(0) - 70)).astype(int)
        hi = np.minimum([width, height], np.ceil(uv.max(0) + 71)).astype(int)
        if (hi > lo).all(): roi[lo[1]:hi[1], lo[0]:hi[0]] = True
    points, colors, pixels = [], [], []; local_count = 0
    for selected, limit in [(valid & roi, local_limit), (valid & ~roi, scene_limit)]:
        rows, columns = np.nonzero(selected)
        if len(rows) > limit:
            keep = np.linspace(0, len(rows) - 1, limit, dtype=int); rows, columns = rows[keep], columns[keep]
        z = depth[rows, columns]
        points.append(np.c_[(columns - matrix[0, 2]) * z / matrix[0, 0],
                            (rows - matrix[1, 2]) * z / matrix[1, 1], z])
        colors.append(rgb[rows, columns]); pixels.append(np.c_[rows, columns])
        if len(points) == 1: local_count = len(z)
    return np.concatenate(points), np.concatenate(colors), np.concatenate(pixels), local_count


def infer(config, episode, role, model, detector, contract):
    import h5py
    import torch
    from run_hawor_fixed_review import get_detections
    cache = Path(config['baseline']) / 'episodes' / episode / role
    geometry = read(cache / 'geometry.npz')
    destination = Path(config['output']) / 'hawor' / role / episode
    destination.mkdir(parents=True, exist_ok=True)
    result_path = destination / 'hawor.npz'
    if result_path.exists():
        receipt = json.loads((destination / 'inference.json').read_text())
        if receipt['result_sha256'] != sha(result_path): raise RuntimeError('Changed saved HaWoR result')
        return read(result_path)
    inputs = destination / 'input'; inputs.mkdir(exist_ok=True)
    source = Path(config['raw']) / episode / 'episode.hdf5'
    with h5py.File(source, 'r') as capture:
        metadata = json.loads(capture.attrs['metadata_json']); records = [json.loads(v) for v in capture['frames']]
        camera = metadata['cameras'][role]; K = np.asarray(camera['left']['K'], float)
        ids = np.array([r['index'] for r in records]); timestamps = np.array([r[role]['image_timestamp_ns'] for r in records], np.int64)
        np.testing.assert_array_equal(ids, geometry['frame_index'])
        np.testing.assert_array_equal(timestamps, geometry['head_image_timestamp_ns'])
        np.testing.assert_allclose(K, geometry['K_head'], atol=1e-8)
        for row in range(len(records)):
            path = inputs / f'{row:06d}.png'
            if not path.exists():
                rgb = capture[f'data/{role}_left_rgb'][row]
                if not cv2.imwrite(str(path), rgb[:, :, ::-1], [cv2.IMWRITE_PNG_COMPRESSION, 1]): raise IOError(path)
    n = len(ids); paths = np.array([str(inputs / f'{i:06d}.png') for i in range(n)])
    detections = get_detections(detector, paths, f'{episode}/{role}', destination)
    boxes = np.full((2, n, 4), np.nan, np.float32); scores = np.zeros((2, n), np.float32); detected = np.zeros((2, n), bool)
    for row, entries in enumerate(detections):
        for side in [0, 1]:
            choices = [d for d in entries if d['is_right'] == side]
            if choices:
                best = max(choices, key=lambda d: d['confidence'])
                boxes[side, row] = best['bbox']; scores[side, row] = best['confidence']; detected[side, row] = True
    valid = detected.copy()
    for side in [0, 1]:
        indices = np.flatnonzero(detected[side])
        for a, b in zip(indices[:-1], indices[1:]):
            if 1 < b - a <= 6:
                for i in range(a + 1, b):
                    boxes[side, i] = boxes[side, a] + (boxes[side, b] - boxes[side, a]) * ((i - a) / (b - a)); valid[side, i] = True
    data = {key: np.full(shape, np.nan, np.float32) for key, shape in dict(
        joints_camera_m=(2, n, 21, 3), vertices_camera_m=(2, n, 778, 3),
        rotation_canonical=(2, n, 16, 3, 3), betas=(2, n, 10), translation_camera_m=(2, n, 3)).items()}
    width, height = camera['left']['image_size']
    for side in [0, 1]:
        indices = np.flatnonzero(valid[side])
        for segment in np.split(indices, np.flatnonzero(np.diff(indices) > 1) + 1):
            if not len(segment): continue
            prediction = model.inference(paths[segment], boxes[side, segment].copy(), img_focal=float(K[0, 0]),
                                         img_center=[width / 2, height / 2], do_flip=side == 0)
            rot, betas = prediction['pred_rotmat'].cuda(), prediction['pred_shape'].cuda()
            output = model.mano(global_orient=rot[:, :1], hand_pose=rot[:, 1:], betas=betas, pose2rot=False)
            vertices, joints = output.vertices.cpu().numpy(), output.joints.cpu().numpy()
            if side == 0: vertices[..., 0] *= -1; joints[..., 0] *= -1
            translation = prediction['pred_trans'][:, 0].numpy().copy()
            translation[:, 0] += (width / 2 - K[0, 2]) * translation[:, 2] / K[0, 0]
            translation[:, 1] += (height / 2 - K[1, 2]) * translation[:, 2] / K[1, 1]
            data['vertices_camera_m'][side, segment] = vertices + translation[:, None]
            data['joints_camera_m'][side, segment] = joints + translation[:, None]
            data['translation_camera_m'][side, segment] = translation
            data['rotation_canonical'][side, segment] = rot.cpu().numpy(); data['betas'][side, segment] = betas.cpu().numpy()
    data.update(detected=detected, valid=valid, bbox_interpolated=valid & ~detected, boxes_xyxy=boxes,
                detector_confidence=scores, K=K, frame_index=ids, image_timestamp_ns=timestamps,
                time_s=(timestamps - timestamps[0]) / 1e9, T_camera_marker=geometry['T_head_marker'], marker_valid=geometry['head_marker_valid'])
    for field in ['joints', 'vertices']:
        source_data = data[field + '_camera_m']; marker = np.full_like(source_data, np.nan)
        for row in np.flatnonzero(geometry['head_marker_valid']):
            marker[:, row] = transform(np.linalg.inv(geometry['T_head_marker'][row]), source_data[:, row])
        data[field + '_marker_m'] = marker
    for side in [0, 1]:
        assert np.isfinite(data['joints_camera_m'][side, valid[side]]).all()
    np.savez_compressed(result_path, **data)
    write(destination / 'inference.json', dict(episode=episode, camera_role=role, actual_image_field=f'data/{role}_left_rgb',
        independent_actual_camera_input=True, result_sha256=sha(result_path), runtime=contract,
        detected_frames=detected.sum(1), reconstructed_frames=valid.sum(1), interpolated_bbox_frames=(valid & ~detected).sum(1)))
    return data


def lama(config):
    import onnxruntime as ort
    from preprocess.EmbodimentCleanRGB import CleanImageEngine, CleanRGBConfig
    options = ort.SessionOptions(); options.intra_op_num_threads = 2; options.inter_op_num_threads = 1
    session = ort.InferenceSession(str(Path(config['models']) / 'lama_fp32.onnx'), sess_options=options,
        providers=[('CUDAExecutionProvider', {'device_id': 0, 'use_tf32': 0, 'gpu_mem_limit': 3 * 1024**3,
                                             'cudnn_conv_algo_search': 'HEURISTIC'}), 'CPUExecutionProvider'])
    if 'CUDAExecutionProvider' not in session.get_providers(): raise RuntimeError('LaMa GPU provider unavailable')
    session.disable_fallback()
    engine = CleanImageEngine.__new__(CleanImageEngine)
    cfg = CleanRGBConfig(protected_object_prompt='yellow lemon . yellow ball . blue ring .')
    engine.config = replace(cfg, mask_dilation_px=1); engine.inpainter = session
    return engine, cfg


def save_image(path, rgb):
    if not cv2.imwrite(str(path), np.asarray(rgb)[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, 91]): raise IOError(path)


def publish_episode(config, episode, role, prediction, engine, gripper_config):
    import h5py
    from preprocess.EmbodimentCleanRGB import render_virtual_gripper
    from build_skill_marker_pilot import gripper_segments
    from stereo_rgbd_utils import stereo_depth_pair
    from review_skill_marker_table_collision import fit_plane, clearance
    cache = Path(config['baseline']) / 'episodes' / episode / role
    normal, raw, geometry, fit, masks = [read(cache / (name + '.npz')) for name in ['normal', 'raw', 'geometry', 'fit', 'masks']]
    ours, report = combine(normal, geometry, prediction, role)
    out = Path(config['output']); destination = out / 'data' / role / 'ours' / episode; destination.mkdir(parents=True, exist_ok=True)
    action_path = destination / 'actions_marker_ours.npz'; np.savez_compressed(action_path, **ours)
    view = out / 'pointcloud' / role / episode; (view / 'frames').mkdir(parents=True, exist_ok=True)
    source = Path(config['raw']) / episode / 'episode.hdf5'; n = len(ours['frame_index']); hw = masks['arm_removal_mask'].shape[-2:]
    frames = []; table_points = []; total_points = 0; maximum_cloud_error = 0.
    rgb = np.empty((n, 2, *hw, 3), np.uint8); clean_rgb = np.empty_like(rgb); depth_pair = np.empty((n, 2, *hw), np.float32)
    provenance = json.loads(str(masks['metadata_json'])); source_sha = provenance['source_hdf5_sha256']
    visual_report = json.loads((cache / 'baseline_visual_report.json').read_text())
    review_rows = set(visual_report.get('review_frame_indices', [])); cfg = asdict(gripper_config)
    with h5py.File(source, 'r') as capture:
        metadata = json.loads(capture.attrs['metadata_json']); camera = metadata['cameras'][role]
        K = np.asarray(camera['left']['K']); right_K = np.asarray(camera['right']['K']); baseline_m = camera['stereo_baseline_m']
        for row in range(n):
            native_rgb = capture[f'data/{role}_left_rgb'][row]; native_z = capture[f'data/{role}_depth_m'][row]
            small_depths = stereo_depth_pair(native_z, K, right_K, baseline_m, output_hw=hw)
            prefix = f'frames/{row:06d}'; pictures = {}
            for eye, suffix in [(0, ''), (1, 'Right')]:
                original = native_rgb if eye == 0 else capture[f'data/{role}_right_rgb'][row]
                small_rgb = cv2.resize(original, (hw[1], hw[0]), interpolation=cv2.INTER_AREA)
                saved_mask = masks['arm_removal_mask'][row, eye].astype(np.uint8) * 255
                cleaned, actual_mask = engine.inpaint(small_rgb, saved_mask)
                np.testing.assert_array_equal(actual_mask, saved_mask)
                np.testing.assert_array_equal(cleaned[saved_mask == 0], small_rgb[saved_mask == 0])
                clean_rgb[row, eye] = cleaned
                depth_pair[row, eye] = small_depths[eye]; depth_pair[row, eye][saved_mask > 0] = 0
                pictures['rgb' + suffix] = prefix + f'.raw{eye}.jpg'; save_image(view / pictures['rgb' + suffix], original)
                for label, data in [('clean', normal), ('gripper', ours)]:
                    action = data['action'][row].copy()
                    if not data['action_valid'][row]: action[:] = np.nan
                    rendered, _ = render_virtual_gripper(cleaned, action, masks['camera_matrix'][eye],
                                                        masks['T_marker_camera'][row, eye], np.eye(4), gripper_config)
                    pictures[label + suffix] = prefix + f'.{label}{eye}.jpg'; save_image(view / pictures[label + suffix], rendered)
                    if label == 'gripper': rgb[row, eye] = rendered
                pictures['mask' + suffix] = prefix + f'.mask{eye}.png'
                if not cv2.imwrite(str(view / pictures['mask' + suffix]), saved_mask): raise IOError('mask image')
            skeleton = fit['keypoints_camera_m_standard21'][row]
            points_camera, colors, pixels, local_count = sample(native_z, native_rgb, K, skeleton)
            marker_valid = bool(geometry['head_marker_valid'][row]); matrix = geometry['T_head_marker'][row]
            points = transform(np.linalg.inv(matrix), points_camera) if marker_valid else points_camera
            points32 = points.astype('<f4'); maximum_cloud_error = max(maximum_cloud_error, float(np.max(abs(points32-points), initial=0)))
            mapped = pixels * np.array(hw) // np.array(native_z.shape)
            hidden = masks['arm_removal_mask'][row, 0, mapped[:, 0], mapped[:, 1]].astype('u1')
            count = len(points); cloud = prefix + '.cloud.bin'; hand_mask = prefix + '.mask.bin'
            with (view / cloud).open('wb') as f: f.write(points32.tobytes()); f.write(colors.astype('u1').tobytes())
            (view / hand_mask).write_bytes(hidden.tobytes()); np.save(view / (prefix + '.pixels.npy'), pixels.astype('<u2'))
            np.testing.assert_array_equal(colors, native_rgb[pixels[:, 0], pixels[:, 1]])
            if row in {0, n//2, n-1}:
                stored = (view / cloud).read_bytes(); restored = np.frombuffer(stored, '<f4', count*3).reshape(-1, 3)
                np.testing.assert_allclose(restored, points, atol=3e-7, rtol=0)
                np.testing.assert_array_equal(np.frombuffer(stored, 'u1', count*3, count*12).reshape(-1, 3), colors)
            if marker_valid and row % 10 == 0:
                c = colors.astype(float); saturation = (c.max(1)-c.min(1))/np.maximum(c.max(1), 1)
                keep = (~hidden.astype(bool)) & (abs(points[:, 2]) < .085) & (saturation < .30) & (c.max(1) > 45)
                table_points.append(points[keep])
            f = dict(row=row, index=int(ours['frame_index'][row]), time_s=float(ours['time_s'][row]), marker_valid=marker_valid,
                T_head_marker=matrix, T_camera_marker=matrix, point_count=count, local_count=local_count, cloud=cloud, hand_mask=hand_mask,
                grasp_state=int(ours['grasp_state'][row]), grasp_valid=bool(ours['grasp_valid'][row]), phase='closed' if ours['grasp_state'][row] else 'open',
                raw_current_state_valid=bool(raw['action_valid'][row]), review_required=row in review_rows or not bool(ours['action_valid'][row]),
                orientation_valid=bool(ours['orientation_valid'][row]), xyz_change_mm=float(np.linalg.norm(ours['xyz_smoothing_delta_m'][row])*1000),
                skeleton=transform(np.linalg.inv(matrix), skeleton) if marker_valid else skeleton, grippers={}, **pictures)
            for label, data in [('raw', raw), ('baseline', normal), ('optimized', ours)]:
                valid = bool(data['action_valid'][row] and marker_valid)
                f[label] = data['T_marker_grasp'][row] if valid else None
                segments = gripper_segments(data['T_marker_grasp'][row], int(data['grasp_state'][row]), valid, gripper_config)
                f['grippers'][label] = segments
                if segments is not None:
                    np.testing.assert_allclose(np.mean(np.asarray(segments)[[2,3], 1], axis=0), data['position_marker_m'][row], atol=1e-12)
            frames.append(f); total_points += count
            if row % 30 == 0: print(f'RENDER {episode}/{role} {row}/{n}', flush=True)
    table = None
    try:
        points = np.concatenate(table_points); _, indices = np.unique(np.floor(points/.005).astype(int), axis=0, return_index=True)
        table = fit_plane(points[indices]); table['purpose'] = 'Measured tabletop with finite support footprint; synthetic gripper envelope only, no contact ground truth'
        for frame in frames:
            segments = frame['grippers']['optimized']
            value = clearance(segments, table) if segments is not None else None
            frame['table_clearance'] = value
            if value is not None: frame['shell_clearance_mm'] = {str(radius): float(value['min_mm']-radius) for radius in [0,5,10,15]}
    except ValueError as exc:
        report['table_review_unavailable'] = str(exc)
    np.savez_compressed(destination / 'cleaned_rgb.npz', rgb=clean_rgb, frame_index=ours['frame_index'],
                        head_image_timestamp_ns=ours['head_image_timestamp_ns'])
    description = json.loads(str(ours['metadata_json']))
    description.update(source_hdf5_sha256=source_sha, source_camera=role,
        mask_source='identical verified local protected per-frame GroundingDINO+SAM2 final masks; no redilation',
        image_source='current HDF5 RGB, same camera and eye', background='LaMa rerun on H20, no old gripper overlay reused',
        depth_definition='measured left optical Z; right derived by calibrated Z-buffer reprojection; body pixels removed, no inpainted depth',
        visual_preprocessing_contract=dict(id='humanego_lama_virtual_gripper_v1', config=cfg,
            lama_sha256=config['lama_sha256'], mask_provenance=provenance['visual_preprocessing_contract']))
    np.savez_compressed(destination / 'rgbd.npz', **dict(ours, rgb=rgb, depth=depth_pair,
        arm_removal_mask=masks['arm_removal_mask'], camera_matrix=masks['camera_matrix'],
        original_camera_matrix=masks['original_camera_matrix'], T_marker_camera=masks['T_marker_camera'],
        camera_pose_encoding18=masks['camera_pose_encoding18'], metadata_json=np.asarray(json.dumps(description))))
    initial = next((f['T_head_marker'] for f in frames if f['marker_valid']), np.eye(4))
    write(view / 'episode.json', dict(episode=episode, camera=role, frames=n, fps=float(1/np.median(np.diff(ours['time_s']))),
        K=K, K_right=right_K, stereo_baseline_m=baseline_m, image_size=camera['left']['image_size'],
        marker_id=int(geometry['reference_marker_id']), marker_size_m=float(geometry['marker_size_m']),
        initial_T_head_marker=initial, clean_ready=True, gripper_ready=True, optimized_ready=True,
        targets={}, frames_data=frames, table=table, recipe_id='ours_hawor_pinch_v1'))
    template = (ROOT / 'skills/skill-marker/assets/pointcloud.html').read_text()
    template = template.replace('<option value="rgb">原图</option>', '<option value="rgb">左目原图</option><option value="rgbRight">右目原图</option>')
    template = template.replace('<option value="gripper">ours 去手＋虚拟夹爪</option>', '<option value="gripper" selected>左目 · 1118 去手＋夹爪</option><option value="gripperRight">右目 · 1118 去手＋夹爪</option>')
    template = template.replace('ours平滑', '1118 双目中点＋HaWoR').replace('<option value="baseline" selected>', '<option value="baseline">').replace('<option value="optimized">', '<option value="optimized" selected>')
    template = template.replace('<button id="headView">', '<label><input id="table" type="checkbox" checked>桌面与间隙</label><button id="headView">')
    template = template.replace("'scene','action']", "'scene','action','table']")
    template = template.replace('function renderCloud(){', "function tableOverlay(c,project){const p=state.data.table?.polygon;if(p?.length)line(c,[...p,p[0]],project,'#f3ca6c',1);const q=state.frame.table_clearance;if(q){line(c,[q.point,q.projection],project,'#ff677b',2);circle(c,q.point,project,'#ff677b',4);circle(c,q.projection,project,'#f3ca6c',4)}}\nfunction renderCloud(){")
    template = template.replace('overlays(canvas,projection);element(\'cloudCaption\')', "if(enabled('table'))tableOverlay(canvas,projection);overlays(canvas,projection);element('cloudCaption')")
    template = template.replace('const matrix=state.data.K,[imageWidth,imageHeight]', "const matrix=rgb&&element('rgbMode').value.endsWith('Right')?state.data.K_right:state.data.K,[imageWidth,imageHeight]")
    template = template.replace("function cameraTransform(rgb=false){if(!state.frame?.marker_valid)return identity;return rgb||!state.stable?state.frame.T_head_marker:state.data.initial_T_head_marker}",
        "function cameraTransform(rgb=false){let M=structuredClone(!state.frame?.marker_valid?identity:rgb||!state.stable?state.frame.T_head_marker:state.data.initial_T_head_marker);if(rgb&&element('rgbMode').value.endsWith('Right'))M[0][3]-=state.data.stereo_baseline_m;return M}")
    template = template.replace(" · 合成夹爪来自所选同帧动作`", " · XYZ改动 ${frame.xyz_change_mm?.toFixed(1)} mm · 朝向 ${frame.orientation_valid?'有效':'无效'} · 外壳10mm间隙 ${frame.shell_clearance_mm?.['10']?.toFixed(1)??'未评估'} mm · 合成夹爪来自所选同帧动作`")
    (view / 'viewer.html').write_text(template)
    report.update(source_hdf5_sha256=source_sha, camera_role=role, recipe_id='ours_hawor_pinch_v1',
        actual_camera_images_independently_inferred=True, source_masks_unchanged=True, no_old_gripper_overlay=True,
        source_depth_points=total_points, max_cloud_coordinate_error_m=maximum_cloud_error,
        gripper_tip_midpoints_equal_action_xyz=True, table=table, preserved_baseline_review_frames=len(review_rows),
        actions_sha256=sha(action_path), hawor_sha256=sha(out / 'hawor' / role / episode / 'hawor.npz'))
    write(destination / 'validation.json', report)
    return report
