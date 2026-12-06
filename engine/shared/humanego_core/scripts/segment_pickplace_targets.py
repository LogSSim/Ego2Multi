#!/usr/bin/env python3
"""Ground semantic pick/place instances and reconstruct fixed metric references."""
from __future__ import annotations

import argparse
from contextlib import nullcontext
import hashlib
import json
from pathlib import Path
import time

import cv2
import numpy as np
from PIL import Image


ROOT = Path(__file__).resolve().parents[1]


def digest(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def points_from_mask(depth, mask, matrix):
    valid = (mask > 0) & np.isfinite(depth) & (depth > .15) & (depth < 2.5)
    rows, columns = np.nonzero(valid)
    depths = depth[rows, columns].astype(float)
    if len(depths) < 50:
        raise ValueError('Target mask has insufficient metric depth')
    median = np.median(depths)
    mad = 1.4826 * np.median(np.abs(depths - median))
    inliers = np.abs(depths - median) <= max(.012, 3 * mad)
    rows, columns, depths = rows[inliers], columns[inliers], depths[inliers]
    if len(depths) < 50:
        raise ValueError('Target has insufficient consistent depth')
    points = np.c_[(columns - matrix[0, 2]) * depths / matrix[0, 0],
                   (rows - matrix[1, 2]) * depths / matrix[1, 1], depths]
    return points, dict(valid_depth_pixels=int(len(points)), mask_pixels=int((mask > 0).sum()),
                        valid_depth_fraction=float(valid.sum() / max(1, (mask > 0).sum())), depth_mad_m=float(mad))


def ring_interior(mask):
    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    contours = [contour for contour in contours if len(contour) >= 5]
    if not contours:
        raise ValueError('Segmented ring has no usable boundary')
    contour = max(contours, key=cv2.contourArea)
    ellipse = cv2.fitEllipse(contour)
    center, sizes, angle = ellipse
    if min(sizes) < 20 or max(sizes) > mask.shape[1]:
        raise ValueError('Invalid place ring ellipse')
    interior = np.zeros_like(mask, np.uint8)
    cv2.ellipse(interior, (center, (sizes[0] * .76, sizes[1] * .76), angle), 255, -1)
    return interior, dict(center_px=list(map(float, center)), outer_ellipse_sizes_px=list(map(float, sizes)),
                          angle_deg=float(angle), interior_scale=.76,
                          method='outer segmented ring ellipse; eroded inner disk excludes ring rim')


def plane_center(points, center_pixel, matrix):
    rng = np.random.default_rng(104729)
    best_count, accepted = 0, None
    for _ in range(128):
        sample = points[rng.choice(len(points), 3, replace=False)]
        normal = np.cross(sample[1] - sample[0], sample[2] - sample[0])
        length = np.linalg.norm(normal)
        if length < 1e-9:
            continue
        normal /= length
        candidate = np.abs((points - sample[0]) @ normal) < .005
        if candidate.sum() > best_count:
            best_count, accepted = int(candidate.sum()), candidate
    if accepted is None or best_count < max(50, len(points) * .6):
        raise ValueError('No dominant tabletop plane inside place ring')
    for _ in range(5):
        centroid = points[accepted].mean(axis=0)
        _, _, directions = np.linalg.svd(points[accepted] - centroid, full_matrices=False)
        normal = directions[-1]
        residual = (points - centroid) @ normal
        median = np.median(residual[accepted])
        mad = 1.4826 * np.median(np.abs(residual[accepted] - median))
        accepted = np.abs(residual - median) < max(.003, 3 * mad)
        if accepted.sum() < 50:
            raise ValueError('Insufficient planar support inside place target')
    centroid = points[accepted].mean(axis=0)
    ray = np.linalg.solve(matrix, np.r_[center_pixel, 1.])
    denominator = float(normal @ ray)
    if abs(denominator) < 1e-5:
        raise ValueError('Target center ray parallel to tabletop')
    position = ray * float(normal @ centroid) / denominator
    if position[2] <= .15 or position[2] >= 2.5:
        raise ValueError('Invalid tabletop ray intersection')
    return position, dict(method='robust inner-disk plane fit intersected with ellipse-center camera ray',
                           inlier_pixels=int(accepted.sum()),
                           residual_rms_m=float(np.sqrt(np.mean(((points[accepted] - centroid) @ normal)**2))),
                           normal_camera=normal.tolist())


class SemanticSegmenter:
    def __init__(self, device, cache_dir=None):
        import torch
        from huggingface_hub import hf_hub_download, snapshot_download
        from sam2.build_sam import build_sam2
        from sam2.sam2_image_predictor import SAM2ImagePredictor
        from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor
        torch.set_num_threads(4)
        if device.startswith('cuda') and not torch.cuda.is_available():
            raise RuntimeError('CUDA unavailable in this execution environment')
        cache = Path(cache_dir) if cache_dir is not None else ROOT / 'preours/post_cache/hub'
        dino = snapshot_download('IDEA-Research/grounding-dino-tiny', cache_dir=cache, local_files_only=True)
        checkpoint = hf_hub_download('facebook/sam2-hiera-tiny', 'sam2_hiera_tiny.pt', cache_dir=cache, local_files_only=True)
        self.torch, self.device = torch, device
        self.processor = AutoProcessor.from_pretrained(dino, local_files_only=True)
        self.detector = AutoModelForZeroShotObjectDetection.from_pretrained(dino, local_files_only=True).to(device).eval()
        self.predictor = SAM2ImagePredictor(build_sam2('configs/sam2/sam2_hiera_t.yaml', checkpoint, device=device))
        self.provenance = dict(detector='IDEA-Research/grounding-dino-tiny', detector_snapshot=str(dino),
                               segmenter='facebook/sam2-hiera-tiny', checkpoint_sha256=digest(checkpoint),
                               box_threshold=.18, text_threshold=.18)

    def segment(self, rgb, prompt, *, reuse_image_embedding=False):
        inputs = self.processor(images=Image.fromarray(rgb), text=prompt, return_tensors='pt').to(self.device)
        with self.torch.inference_mode():
            output = self.detector(**inputs)
            result = self.processor.post_process_grounded_object_detection(
                output, inputs.input_ids, threshold=.18, text_threshold=.18, target_sizes=[rgb.shape[:2]])[0]
        boxes = result['boxes'].detach().cpu().numpy()
        scores = result['scores'].detach().cpu().numpy()
        labels = result.get('text_labels', result.get('labels'))
        if not len(boxes):
            raise ValueError('No semantic detection for ' + prompt)
        areas = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1]) / np.prod(rgb.shape[:2])
        accepted = (areas > .0003) & (areas < .18) & (boxes[:, 1] > rgb.shape[0] * .15)
        if not accepted.any():
            raise ValueError('No plausible tabletop semantic instance for ' + prompt)
        selected = np.flatnonzero(accepted)[np.argmax(scores[accepted])]
        autocast = self.torch.autocast('cuda', dtype=self.torch.bfloat16) if self.device.startswith('cuda') else nullcontext()
        with self.torch.inference_mode(), autocast:
            if not reuse_image_embedding:
                self.predictor.set_image(rgb)
            masks, confidence, _ = self.predictor.predict(box=boxes[selected], multimask_output=True)
        best = int(np.argmax(np.asarray(confidence).reshape(-1)))
        mask = np.asarray(masks).reshape(-1, *rgb.shape[:2])[best].astype(np.uint8) * 255
        return mask, dict(prompt=prompt, box_xyxy=boxes[selected].tolist(), detector_confidence=float(scores[selected]),
                          label=str(labels[selected]), sam_confidence=float(np.asarray(confidence).reshape(-1)[best]),
                          all_boxes=boxes.tolist(), all_scores=scores.tolist())


def run(args):
    if args.output.exists():
        raise FileExistsError('Use a new segmentation output directory')
    args.output.mkdir(parents=True)
    records = [json.loads(line) for line in (args.raw_episode / 'frames.jsonl').read_text().splitlines() if line.strip()]
    metadata = json.loads((args.raw_episode / 'metadata.json').read_text())
    with np.load(args.geometry, allow_pickle=False) as archive:
        geometry = {key: archive[key] for key in archive.files}
    geometry_metadata = json.loads(str(geometry.get('metadata_json', '{}')))
    fixed_role = geometry_metadata.get('camera_role_mapping', {'fix': 'fix'}).get('fix')
    if fixed_role != args.camera_role:
        raise ValueError('Target camera role differs from the fixed-camera geometry mapping')
    matrix = np.asarray(metadata['cameras'][args.camera_role]['left']['K'], float)
    if 'K_fix' in geometry:
        np.testing.assert_allclose(matrix, geometry['K_fix'], rtol=0, atol=1e-9,
                                   err_msg='Target camera intrinsics differ from the fixed-camera geometry')
    inverse = np.linalg.inv(geometry['T_fix_marker'])
    cached = json.loads((args.mask_source / 'targets.json').read_text()) if args.mask_source else None
    if cached is not None and cached['source_geometry_sha256'] != digest(args.geometry):
        raise ValueError('Cached segmentation uses another geometry')
    if cached is not None and cached.get('camera_role') != args.camera_role:
        raise ValueError('Cached segmentation uses another camera role')
    segmenter = None if cached is not None else SemanticSegmenter(args.device)
    targets, previews = {}, []
    for kind, prompt, reference_mode in [('pick', args.pick_prompt, args.pick_reference_mode),
                                        ('place', args.place_prompt, args.place_reference_mode)]:
        if cached is not None:
            old_target = cached[kind]
            cached_prompts = [item['segmentation'].get('prompt') for item in old_target['observations']]
            if old_target.get('prompt', prompt) != prompt or any(value != prompt for value in cached_prompts):
                raise ValueError('Cached segmentation uses another ' + kind + ' prompt')
        observations = []
        for index in args.frames:
            path = args.raw_episode / records[index]['file']
            with np.load(path, allow_pickle=False) as archive:
                rgb, depth = archive[f'{args.camera_role}_left_rgb'], archive[f'{args.camera_role}_depth_m']
            if cached is None:
                mask, evidence = segmenter.segment(rgb, prompt)
            else:
                old = next(item for item in cached[kind]['observations']
                           if item['frame_index'] == records[index]['index'])
                if old['source_sha256'] != digest(path):
                    raise ValueError('Raw frame changed since semantic segmentation')
                mask = cv2.imread(str(args.mask_source / old['mask_path']), cv2.IMREAD_GRAYSCALE)
                if mask is None or mask.shape != depth.shape:
                    raise ValueError('Cached mask resolution differs from source frame')
                evidence = dict(old['segmentation'])
                evidence.pop('ring_interior', None)
                evidence.pop('tabletop_plane', None)
            mask_path = args.output / f'{kind}_{index:06d}_mask.png'
            cv2.imwrite(str(mask_path), mask)
            region = cv2.erode(mask, np.ones((3, 3), np.uint8))
            if reference_mode == 'ring-plane':
                region, ellipse = ring_interior(mask)
                evidence['ring_interior'] = ellipse
            cv2.imwrite(str(args.output / f'{kind}_{index:06d}_depth_region.png'), region)
            points, quality = points_from_mask(depth, region, matrix)
            position = np.median(points, axis=0)
            if reference_mode == 'ring-plane':
                position, plane = plane_center(points, ellipse['center_px'], matrix)
                evidence['tabletop_plane'] = plane
            observations.append(dict(frame_index=int(records[index]['index']), source_sha256=digest(path),
                mask_path=mask_path.name, position_fix_m=position.tolist(), quality=quality, segmentation=evidence))
            if not args.skip_previews:
                overlay = rgb.copy()
                color = np.array([255, 95, 55] if kind == 'pick' else [180, 95, 255])
                overlay[mask > 0] = (.45 * overlay[mask > 0] + .55 * color).astype(np.uint8)
                contours, _ = cv2.findContours(region, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                cv2.drawContours(overlay, contours, -1, (0, 255, 150), 2)
                uv = position[:2] / position[2] * [matrix[0, 0], matrix[1, 1]] + matrix[:2, 2]
                cv2.drawMarker(overlay, tuple(np.rint(uv).astype(int)), (255, 30, 30), cv2.MARKER_CROSS, 20, 3)
                cv2.putText(overlay, f'{kind} | frame {index} | DINO + SAM2', (18, 35), cv2.FONT_HERSHEY_SIMPLEX, .8, (255, 255, 255), 2)
                overlay_path = args.output / f'{kind}_{index:06d}_overlay.jpg'
                cv2.imwrite(str(overlay_path), cv2.cvtColor(overlay, cv2.COLOR_RGB2BGR))
                if index == args.frames[0]:
                    previews.append(cv2.resize(overlay, (640, 360)))
            print(kind, index, evidence['label'], quality, flush=True)
        positions = np.asarray([item['position_fix_m'] for item in observations])
        position = np.median(positions, axis=0)
        targets[kind] = dict(position_fix_m=position.tolist(),
            position_marker_m=(position @ inverse[:3, :3].T + inverse[:3, 3]).tolist(),
            mask_path=observations[0]['mask_path'], prompt=prompt, reference_mode=reference_mode,
            position_definition='visible segmented surface median, not hidden object center' if reference_mode == 'surface-median' else 'segmented ring interior plane center, not ring rim',
            fixed_reference=True, observations=observations,
            scatter_max_m=float(np.linalg.norm(positions - position, axis=1).max()))
        if not args.skip_previews:
            targets[kind]['overlay_path'] = f'{kind}_{args.frames[0]:06d}_overlay.jpg'
    if not args.skip_previews:
        cv2.imwrite(str(args.output / 'segmentation_summary.jpg'), cv2.cvtColor(np.concatenate(previews, axis=1), cv2.COLOR_RGB2BGR))
    result = dict(schema_version=1, coordinate_frame='desk_marker', reference_marker_id=int(geometry['reference_marker_id']),
                  camera_role=args.camera_role, camera_matrix=matrix.tolist(), T_fix_marker=geometry['T_fix_marker'].tolist(),
                  provenance=cached['provenance'] if cached is not None else segmenter.provenance,
                  segmentation_code_sha256=digest(Path(__file__)),
                  mask_source=str(args.mask_source.resolve()) if cached is not None else None,
                  source_geometry_sha256=digest(args.geometry),
                  source_episode=str(args.raw_episode.resolve()), targets_are_ground_truth=False,
                  pick=targets['pick'], place=targets['place'],
                  limitations=['Surface references describe visible segmented depth, not a hidden center or grasp contact.',
                               'Ring-plane references assume a planar ring interior; no terminal hand pose is forced onto them.',
                               'Semantic detection and SAM masks require review; depth consistency is not accuracy.'])
    if not args.skip_previews:
        result['summary_image'] = 'segmentation_summary.jpg'
    (args.output / 'targets.json').write_text(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False) + '\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--raw-episode', type=Path, required=True)
    parser.add_argument('--geometry', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--camera-role', default='fix')
    parser.add_argument('--frames', type=int, nargs='+', default=[0, 10, 20])
    parser.add_argument('--pick-prompt', default='yellow lemon.')
    parser.add_argument('--place-prompt', default='blue ring. blue hoop.')
    parser.add_argument('--pick-reference-mode', choices=['surface-median', 'ring-plane'], default='surface-median')
    parser.add_argument('--place-reference-mode', choices=['surface-median', 'ring-plane'], default='ring-plane')
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--mask-source', type=Path, help='Reuse verified semantic masks, recomputing geometry only')
    parser.add_argument('--skip-previews', action='store_true', help='Keep masks and measurements without overlay or summary images')
    run(parser.parse_args())


if __name__ == '__main__':
    main()
