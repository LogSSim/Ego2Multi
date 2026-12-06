"""Visible side RGB-D center in the marker/world frame."""
import cv2
import numpy as np

from replay_dataset import observed_state
from rgb_masks import largest_component, semantic_masks


def estimate_lemon(renderer, rgb, camera, intrinsics, radii):
    yellow = largest_component(semantic_masks(rgb)[0]).astype(bool)
    interior = cv2.erode(yellow.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
    if np.count_nonzero(interior) >= 40:
        yellow = interior
    if np.count_nonzero(yellow) < 23:
        return None

    renderer.enable_depth_rendering()
    try:
        depth = renderer.render()
    finally:
        renderer.disable_depth_rendering()
    yellow &= np.isfinite(depth) & (depth > .12) & (depth < 2.0)
    labels = yellow.astype(np.uint8) * 2
    poses, valid, _ = observed_state([(rgb, depth, labels)], intrinsics, [camera], radii, None)
    return poses[1] if valid[1] else None
