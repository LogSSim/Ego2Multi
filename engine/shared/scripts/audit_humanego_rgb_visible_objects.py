#!/usr/bin/env python3
"""Read-only yellow-pixel proxy QA; this is not semantic object ground truth.

The HSV thresholds only measure removal-mask overlap during valid current
closed-gripper frames. They never enter segmentation, inpainting, or training.
Only current RGB/state/valid and saved removal masks are deserialized, no depth.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np


def run(args):
    rows, episodes = [], []
    for directory in args.inputs:
        report = json.loads((directory/'preparation_report.json').read_text())
        original_root = Path(report['source_root'])
        for item in report['episodes']:
            name = item['episode']
            if name in episodes:
                raise ValueError(f'Duplicate episode {name}')
            episodes.append(name)
            with np.load(original_root/(name+'.npz'), allow_pickle=False) as z:
                rgb, state, valid = z['rgb'], z['state_action10'], z['valid']
            with np.load(directory/'episodes'/(name+'.npz'), allow_pickle=False) as z:
                mask = z['arm_removal_mask']
            assert mask.shape == rgb.shape[:3]
            for frame in np.flatnonzero(valid & (state[:,9] > .5)):
                hsv = cv2.cvtColor(rgb[frame], cv2.COLOR_RGB2HSV)
                yellow = ((hsv[:,:,0]>=20) & (hsv[:,:,0]<=45)
                          & (hsv[:,:,1]>=100) & (hsv[:,:,2]>=75))
                count = int(yellow.sum())
                if count >= 6:
                    removed = int((yellow & (mask[frame] > 0)).sum())
                    rows.append(dict(episode=name, frame=int(frame),
                        visible_yellow_pixels=count, yellow_pixels_in_removal_mask=removed,
                        fraction=removed/count,
                        comparison_video=str((directory/'comparisons'/(name+'.mp4')).resolve())))
    rows.sort(key=lambda row: row['fraction'], reverse=True)
    result = dict(created_utc=datetime.now(timezone.utc).isoformat(),
        method='Original-current-RGB saturated-yellow HSV proxy; not semantic ground truth',
        thresholds=dict(hue_opencv=[20,45], saturation_min=100, value_min=75,
                        minimum_yellow_pixels=6, current_grasp='>0.5', valid_required=True),
        used_for_segmentation_or_training=False, depth_loaded=False,
        episodes_count=len(episodes), closed_frames_with_visible_yellow=len(rows),
        frames_over_10_percent=sum(row['fraction']>.1 for row in rows),
        frames_any_overlap=sum(row['fraction']>0 for row in rows),
        maximum_overlap_fraction=max((row['fraction'] for row in rows), default=None),
        worst_frames=rows[:20], source_inputs=[str(p.resolve()) for p in args.inputs],
        audit_source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False)+'\n')
    print(json.dumps({k:result[k] for k in ('episodes_count', 'closed_frames_with_visible_yellow',
        'frames_over_10_percent', 'maximum_overlap_fraction')}, allow_nan=False))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--inputs', type=Path, nargs='+', required=True)
    parser.add_argument('--output', type=Path, required=True)
    run(parser.parse_args())
