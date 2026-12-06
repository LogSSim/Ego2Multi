#!/usr/bin/env python3
"""Summarize completed V6 exports and render one calibrated RGB contact sheet.

Review artifacts only: prediction files, captured frames and trajectories are
never modified. Detection coverage describes model output, not accuracy.
"""
from __future__ import annotations

import argparse
import csv
import datetime
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
AXIS_LENGTH_M = .04


def load(path):
    with np.load(path, allow_pickle=False) as archive:
        return {key: archive[key].copy() for key in archive.files}


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def plain(value):
    if isinstance(value, dict): return {str(key): plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)): return [plain(item) for item in value]
    if isinstance(value, np.ndarray): return plain(value.tolist())
    if isinstance(value, np.generic): return plain(value.item())
    if isinstance(value, float) and not np.isfinite(value): return None
    return value


def write_json(path, value):
    path.write_text(json.dumps(plain(value), ensure_ascii=False, indent=2, allow_nan=False) + '\n')


def finite_metrics(values):
    finite = np.asarray(values, float)
    finite = finite[np.isfinite(finite)]
    return dict(count=int(len(finite)), p95=float(np.percentile(finite, 95)) if len(finite) else None,
        maximum=float(finite.max()) if len(finite) else None)


def project(points, intrinsics):
    points = np.asarray(points, float)
    uv = np.full(points.shape[:-1] + (2,), np.nan)
    good = np.isfinite(points).all(axis=-1) & (points[..., 2] > .01)
    homogeneous = points[good] @ intrinsics.T
    uv[good] = homogeneous[:, :2] / homogeneous[:, 2:]
    return uv


def pixel(point):
    return tuple(np.clip(np.rint(point), -10000, 10000).astype(int))


def letterbox(image, width, height):
    scale = min(width / image.shape[1], height / image.shape[0])
    resized = cv2.resize(image, (max(1, round(image.shape[1] * scale)), max(1, round(image.shape[0] * scale))), interpolation=cv2.INTER_AREA)
    result = np.full((height, width, 3), (28, 31, 37), np.uint8)
    x, y = (width - resized.shape[1]) // 2, (height - resized.shape[0]) // 2
    result[y:y + resized.shape[0], x:x + resized.shape[1]] = resized
    return result


def contact_tile(ep, smooth, fused, official, records, number):
    usable = np.flatnonzero(smooth['action_valid'])
    if not len(usable): usable = np.flatnonzero(smooth['valid'])
    index = int(usable[len(usable) // 2]) if len(usable) else len(records) // 2
    record = records[index]
    assert int(record['index']) == int(smooth['frame_index'][index])
    assert int(record['zed']['image_timestamp_ns']) == int(smooth['zed_image_timestamp_ns'][index])
    with np.load(ep / record['file'], allow_pickle=False) as frame:
        rgb = frame['zed_left_rgb']
    canvas = np.ascontiguousarray(rgb[..., ::-1])
    K = smooth['camera_matrix']
    xyz, rotation = smooth['position_camera_m'][index], smooth['rotation_matrix'][index]
    axis_points = np.full((4, 3), np.nan)
    if smooth['valid'][index]:
        axis_points[0] = xyz
        axis_points[1:] = xyz[None] + AXIS_LENGTH_M * rotation.T
    axes = project(axis_points, K)
    skeleton = project(fused['keypoints_fused_camera_m'][index, [0, 7, 1, 10]], K)
    for first, second, color in ((0, 1, (20, 215, 255)), (2, 3, (255, 195, 30))):
        if np.isfinite(skeleton[[first, second]]).all():
            cv2.line(canvas, pixel(skeleton[first]), pixel(skeleton[second]), color, 3, cv2.LINE_AA)
        for joint in (first, second):
            if np.isfinite(skeleton[joint]).all():
                cv2.circle(canvas, pixel(skeleton[joint]), 6 if joint == first else 4, color, -1, cv2.LINE_AA)
    colors = ((65, 65, 245), (65, 230, 65), (245, 120, 55))
    if np.isfinite(axes[0]).all():
        for j, color in enumerate(colors, 1):
            if np.isfinite(axes[j]).all():
                cv2.arrowedLine(canvas, pixel(axes[0]), pixel(axes[j]), color, 4, cv2.LINE_AA, tipLength=.18)
                cv2.putText(canvas, 'XYZ'[j - 1], pixel(axes[j] + [4, -4]), cv2.FONT_HERSHEY_SIMPLEX, .5, color, 2, cv2.LINE_AA)
        cv2.circle(canvas, pixel(axes[0]), 6, (245, 80, 245), -1, cv2.LINE_AA)
    # Crop for readable geometry, retaining the detector box and all projected
    # source/output points; the calibrated projection itself is not altered.
    box = official['hand_bbox'][index, int(str(smooth['hand']) == 'right')]
    points = np.concatenate((axes, skeleton))
    points = points[np.isfinite(points).all(axis=1)]
    if np.isfinite(box).all() and (box[2:] > box[:2]).all():
        points = np.vstack((points, box[:2], box[2:]))
    h, w = canvas.shape[:2]
    crop_bounds = [0, 0, w, h]
    if len(points):
        low, high = points.min(axis=0), points.max(axis=0)
        padding = max(float((high - low).max()) * .25, 35.)
        low = np.maximum(np.floor(low - padding), [0, 0]).astype(int)
        high = np.minimum(np.ceil(high + padding), [w, h]).astype(int)
        if (high - low > 4).all(): crop_bounds = [*low, *high]
    x0, y0, x1, y1 = crop_bounds
    tile = np.full((340, 512, 3), (20, 24, 30), np.uint8)
    tile[48:] = letterbox(canvas[y0:y1, x0:x1], 512, 292)
    short_id = '_'.join(ep.name.split('_')[2:])
    cv2.putText(tile, f'{number:02d}  {short_id}', (12, 20), cv2.FONT_HERSHEY_SIMPLEX, .47, (240, 240, 240), 1, cv2.LINE_AA)
    valid, grasp = bool(smooth['action_valid'][index]), int(smooth['grasp_state'][index])
    label = f'frame {int(smooth["frame_index"][index])} | grasp {grasp} | valid {int(valid)} | smoothed V6'
    cv2.putText(tile, label, (12, 40), cv2.FONT_HERSHEY_SIMPLEX, .42,
        (130, 240, 150) if valid else (100, 130, 255), 1, cv2.LINE_AA)
    return tile, dict(sample_row_index=index, sample_frame_index=int(smooth['frame_index'][index]),
        sample_action_valid=valid, sample_grasp=grasp, image_crop_xyxy=[int(v) for v in crop_bounds],
        sampled_source_file=record['file'])


def episode_metrics(ep, output_root, number):
    paths = {stage: output_root / 'trajectories' / ep.name / f'wilor_v6_{stage}.npz' for stage in ('raw', 'smoothed')}
    variants = {stage: load(path) for stage, path in paths.items()}
    fused_path, official_path = ep / 'sapiens2_depth_fused_actions.npz', ep / 'hand_pose_wilor_official.npz'
    fused, official = load(fused_path), load(official_path)
    raw, smooth = variants['raw'], variants['smoothed']
    records = [json.loads(line) for line in (ep / 'frames.jsonl').read_text().splitlines() if line.strip()]
    n = len(records)
    assert len(raw['frame_index']) == len(smooth['frame_index']) == n
    for source in (fused, official, smooth):
        np.testing.assert_array_equal(source['frame_index'], raw['frame_index'])
        np.testing.assert_array_equal(source['zed_image_timestamp_ns'], raw['zed_image_timestamp_ns'])
    from hand_selection import operation_hand
    operation, slot = operation_hand(official)
    right_count = int(official['output_present'][:, slot].sum())
    row = dict(number=number, episode=ep.name, frames=n,
        operating_hand_detected_frames=right_count, operating_hand_detection_fraction=right_count / n if n else None,
        depth_fused_frames=int(fused['fused_valid'].sum()),
        tip_depth_frames=int((fused['position_source'] == 'tip_depth').sum()),
        palm_depth_frames=int((fused['position_source'] == 'palm_depth').sum()),
        wilor_fallback_frames=int((fused['position_source'] == 'wilor_fallback').sum()),
        valid_fallback_frames=int(((fused['position_source'] == 'wilor_fallback') & fused['valid']).sum()),
        binary_switches=int(raw['gripper_switch'].sum()), held_switch_frames=int(raw['pose_held_for_gripper_switch'].sum()),
        open_frames=int((raw['grasp_state'] == 0).sum()), closed_frames=int((raw['grasp_state'] == 1).sum()),
        invalid_grasp_frames=int((raw['grasp_state'] == -1).sum()))
    detailed = {}
    for stage, data in variants.items():
        row[f'{stage}_valid_actions'] = int(data['action_valid'].sum())
        held = np.flatnonzero(data['pose_held_for_gripper_switch'])
        rejoin = held + 1
        rejoin = rejoin[rejoin < n]
        rejoin = rejoin[~data['pose_held_for_gripper_switch'][rejoin]]
        metrics = dict(translation_step_mm=finite_metrics(data['translation_step_m'] * 1000),
            rotation_step_deg=finite_metrics(data['rotation_step_deg']),
            rejoin_translation_step_mm=finite_metrics(data['translation_step_m'][rejoin] * 1000),
            rejoin_rotation_step_deg=finite_metrics(data['rotation_step_deg'][rejoin]))
        for key, values in metrics.items():
            row[f'{stage}_{key}_p95'] = values['p95']
            row[f'{stage}_{key}_max'] = values['maximum']
        detailed[stage] = dict(metrics=metrics, rejoin_row_indices=rejoin.tolist(),
            held_row_indices=held.tolist(), invalid_action_frame_indices=data['frame_index'][~data['action_valid']].tolist())
    tile, sample = contact_tile(ep, smooth, fused, official, records, number)
    row.update({key: sample[key] for key in ('sample_frame_index', 'sample_action_valid', 'sample_grasp')})
    return row, dict(**row, detail=detailed, contact_sample=sample,
        source_sha256={str(path.relative_to(ROOT)): sha(path) for path in (*paths.values(), fused_path, official_path, ep / 'frames.jsonl')}), tile


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-root', type=Path, default=ROOT / 'our_data/work_v6/episodes')
    parser.add_argument('--output-root', type=Path, default=ROOT / 'our_data/processed_v6')
    parser.add_argument('--source-manifest', type=Path, default=ROOT / 'our_data/transfer_source_manifest.json')
    parser.add_argument('--review-root', type=Path)
    parser.add_argument('--partial', action='store_true')
    args = parser.parse_args()
    args.data_root, args.output_root = args.data_root.resolve(), args.output_root.resolve()
    review = args.review_root.resolve() if args.review_root else args.output_root / 'review'
    manifest = json.loads(args.source_manifest.read_text())
    names = sorted(row['session_id'] for row in manifest['episodes'])
    complete = [name for name in names if (args.output_root / 'trajectories' / name / 'summary.json').is_file()
        and all((args.output_root / 'trajectories' / name / f'wilor_v6_{stage}.npz').is_file() for stage in ('raw', 'smoothed'))]
    missing = sorted(set(names) - set(complete))
    if missing and not args.partial: parser.error(f'{len(missing)} episodes have not finished exporting; use --partial for an explicitly partial review')
    if not complete: parser.error('No completed V6 trajectories')
    review.mkdir(parents=True, exist_ok=True)
    rows, details, tiles = [], [], []
    for i, name in enumerate(complete, 1):
        row, detail, tile = episode_metrics(args.data_root / name, args.output_root, i)
        rows.append(row); details.append(detail); tiles.append(tile)
    columns = min(6, len(tiles))
    contact = np.full((72 + 340 * ((len(tiles) + columns - 1) // columns), 512 * columns, 3), (16, 19, 24), np.uint8)
    cv2.putText(contact, f'V6 RGB contact sheet | {len(tiles)}/{len(names)} episodes | XYZ axes = 40 mm', (16, 28), cv2.FONT_HERSHEY_SIMPLEX, .7, (245, 245, 245), 2, cv2.LINE_AA)
    cv2.putText(contact, 'Center magenta; X red / Y green / Z blue; thumb yellow / index cyan; 1 closed / 0 open', (16, 54), cv2.FONT_HERSHEY_SIMPLEX, .50, (210, 220, 235), 1, cv2.LINE_AA)
    for i, tile in enumerate(tiles):
        y, x = 72 + (i // columns) * 340, (i % columns) * 512
        contact[y:y + 340, x:x + 512] = tile
    assert cv2.imwrite(str(review / 'rgb_contact_sheet.jpg'), contact, [cv2.IMWRITE_JPEG_QUALITY, 95])
    with (review / 'episode_metrics.csv').open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)
    summary = dict(status='partial' if missing else 'complete', generated_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
        episodes_reviewed=len(rows), expected_episodes=len(names), frames=sum(row['frames'] for row in rows),
        missing_episodes=missing, axis_length_m=AXIS_LENGTH_M,
        detection_note='A detection means the model emitted an operating-hand prediction; coverage is not an accuracy measurement',
        trajectory_note='Camera-frame virtual gripper; no robot-base/TCP calibration inferred',
        source_manifest_sha256=sha(args.source_manifest), episodes=details,
        artifacts={'csv': 'episode_metrics.csv', 'contact_sheet': 'rgb_contact_sheet.jpg'})
    write_json(review / 'episode_metrics.json', summary)
    (review / 'README.md').write_text('''# V6 数据检查

episode_metrics.csv / .json：逐段帧数、有效动作、操作手输出覆盖、depth-fuse分支、二值开合切换和单帧保持数量，以及raw/smoothed逐帧平移与转角的P95/最大值。
rejoin指标只统计保持帧后的下一非保持帧；无切换或无有效步长时CSV留空、JSON为null。

rgb_contact_sheet.jpg：每段选中间有效动作帧，若没有有效动作则尝试有效位姿帧，仍无有效位姿时显示中间原图并标记无效。
背景为当帧ZED左RGB。紫色点和红/绿/蓝三轴来自当帧smoothed V6输出；轴长40 mm；黄色/青色为原始融合拇指/食指末节的IP/DIP及指尖，未对源骨架额外平滑或保持。
投影使用该episode保存的ZED内参，裁剪仅为便于观察。grasp：1闭合、0张开、-1无效；valid为action_valid。

这些是ZED左光学相机系中的未标定虚拟夹爪。没有推断机器人基座或TCP标定；联系表仅供检查模型/处理输出，不代表真实轨迹准确率。
检测覆盖只表示模型有输出。位姿更平滑不证明几何更准确。V6仅保持切换一帧，恢复帧仍可能出现较大的步长。
''', encoding='utf-8')
    print(json.dumps({key: value for key, value in summary.items() if key != 'episodes'}, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
