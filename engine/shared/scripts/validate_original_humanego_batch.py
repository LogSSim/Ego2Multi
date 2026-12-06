import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import time

import cv2
import numpy as np
from PIL import Image


def write_json(path, value):
    temporary = path.with_suffix('.partial.json')
    temporary.write_text(json.dumps(value, indent=2) + '\n')
    temporary.replace(path)


def validate_episode(output, count, source_sha):
    report = json.loads((output / 'report.json').read_text())
    metadata = json.loads((output / 'metadata.json').read_text())
    if report['status'] != 'complete' or report['frames_processed'] != count:
        raise ValueError('Incomplete output: ' + str(output))
    if metadata['preprocessing']['source_identity_sha256'] != source_sha:
        raise ValueError('Source checksum mismatch: ' + str(output))
    if metadata['preprocessing']['camera'] != 'head':
        raise ValueError('Unexpected camera: ' + str(output))
    if metadata['source_image_key'] != 'head_left_rgb':
        raise ValueError('Unexpected image key: ' + str(output))
    dimensions = None
    empty_masks = []
    fractions = []
    digest = hashlib.sha256()
    for row in range(count):
        frame_root = output / 'frames' / f'{row:06d}'
        quality_path = frame_root / 'quality.json'
        quality = json.loads(quality_path.read_text())
        if quality['row'] != row or quality['signature'] != report['signature']:
            raise ValueError('Frame signature mismatch: ' + str(frame_root))
        digest.update(quality_path.read_bytes())
        decoded = {}
        for name in ('rgb_original.png', 'mask_arm.png', 'mask_arm_dilated.png',
                     'rgb_WoArm.png', 'comparison.png'):
            path = frame_root / name
            with Image.open(path) as image:
                image.verify()
            image = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
            if image is None or image.dtype != np.uint8:
                raise ValueError('PNG decode failed: ' + str(path))
            decoded[name] = image
            digest.update(path.read_bytes())
        original = decoded['rgb_original.png']
        if original.ndim != 3 or original.shape[2] != 3:
            raise ValueError('Unexpected RGB shape: ' + str(frame_root))
        if dimensions is None:
            dimensions = original.shape
        if original.shape != dimensions or decoded['rgb_WoArm.png'].shape != dimensions:
            raise ValueError('RGB dimensions changed: ' + str(frame_root))
        mask = decoded['mask_arm.png']
        expanded = decoded['mask_arm_dilated.png']
        for image in (mask, expanded):
            if image.shape != dimensions[:2] or not np.isin(image, [0, 255]).all():
                raise ValueError('Invalid mask: ' + str(frame_root))
        if np.any((mask > 0) & (expanded == 0)):
            raise ValueError('Dilated mask loses pixels: ' + str(frame_root))
        fraction = float(np.count_nonzero(mask) / mask.size)
        if abs(fraction - quality['mask_fraction']) > 1e-9:
            raise ValueError('Mask statistics mismatch: ' + str(frame_root))
        if not fraction:
            empty_masks.append(row)
        fractions.append(fraction)
        comparison = decoded['comparison.png']
        if comparison.shape != (report['video']['height'], report['video']['width'], 3):
            raise ValueError('Comparison dimensions mismatch: ' + str(frame_root))
    video = cv2.VideoCapture(str(output / 'comparison.mp4'))
    if not video.isOpened():
        raise ValueError('Cannot open video: ' + str(output))
    video_frames = 0
    try:
        while True:
            available, frame = video.read()
            if not available:
                break
            if frame.shape != (report['video']['height'], report['video']['width'], 3):
                raise ValueError('Video dimensions mismatch: ' + str(output))
            video_frames += 1
    finally:
        video.release()
    if video_frames != count:
        raise ValueError(f'Video count mismatch: {video_frames} != {count}: {output}')
    return dict(status='passed', frames=count, png_files=count * 5,
                video_decoded_frames=video_frames, source_sha256=source_sha,
                output_signature=report['signature'], head_rgb_shape=dimensions,
                output_png_quality_sha256=digest.hexdigest(), empty_mask_rows=empty_masks,
                mask_fraction_min=min(fractions), mask_fraction_mean=float(np.mean(fractions)),
                mask_fraction_max=max(fractions))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--inventory', required=True, type=Path)
    parser.add_argument('--ready-manifest', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--report', required=True, type=Path)
    parser.add_argument('--wait', action='store_true')
    parser.add_argument('--limit', type=int)
    args = parser.parse_args()
    cv2.setNumThreads(2)
    rows = json.loads(args.inventory.read_text())['episodes']
    if args.limit:
        rows = rows[:args.limit]
    receipts = json.loads(args.ready_manifest.read_text())['episodes']
    state = dict(status='running', episodes={})
    if args.report.is_file():
        state['episodes'] = json.loads(args.report.read_text()).get('episodes', {})
    try:
        for row in rows:
            name = row['episode']
            if state['episodes'].get(name, {}).get('status') == 'passed':
                continue
            target = args.output / name / 'head'
            while not (target / 'report.json').is_file():
                if not args.wait:
                    raise FileNotFoundError(target / 'report.json')
                state.update(status='waiting_for_output', current=name)
                write_json(args.report, state)
                time.sleep(20)
            state.update(status='validating', current=name)
            write_json(args.report, state)
            result = validate_episode(target, row['committed_frames'], receipts[name]['sha256'])
            state['episodes'][name] = result
            write_json(args.report, state)
            print(json.dumps(dict(episode=name, **result)), flush=True)
        state.update(status='complete', completed_utc=datetime.now(timezone.utc).isoformat())
        state.pop('current', None)
        write_json(args.report, state)
    except Exception as error:
        state.update(status='failed', error=str(error))
        write_json(args.report, state)
        raise


if __name__ == '__main__':
    main()
