"""Canonical rectified RGB and optical-Z inputs shared by both views and runtimes."""
import cv2
import numpy as np
import torch
from torch.nn import functional as F

from EmbodimentCleanRGB import render_virtual_gripper
from rgb_masks import semantic_masks


SIZE = (320, 180)
RECIPE = "rectified_letterbox_landmark_checked_body_1118_lama_current_gripper_z_v2"


def image_geometry(shape, native_k):
    h, w = shape[:2]
    scale = min(SIZE[0] / w, SIZE[1] / h)
    width, height = round(w * scale), round(h * scale)
    x, y = (SIZE[0] - width) // 2, (SIZE[1] - height) // 2
    sx, sy = width / w, height / h
    affine = np.array([[sx, 0, x + (sx - 1) / 2], [0, sy, y + (sy - 1) / 2], [0, 0, 1]])
    return (width, height, x, y), affine @ native_k


def compact(image, geometry, interpolation):
    w, h, x, y = geometry
    scaled = cv2.resize(image, (w, h), interpolation=interpolation)
    return cv2.copyMakeBorder(scaled, y, SIZE[1]-h-y, x, SIZE[0]-w-x, cv2.BORDER_CONSTANT)


def expanded_body_mask(body_mask, protection):
    expanded = cv2.dilate((body_mask != 0).astype("u1")*255, np.ones((3,3), "u1"))
    expanded[protection != 0] = 0
    return expanded


def depth_millimetres(depth_m, mask):
    if depth_m is None:
        return None
    if depth_m.shape != mask.shape:
        raise ValueError("Depth must be aligned to rectified RGB")
    valid = np.isfinite(depth_m) & (depth_m > .05) & (depth_m < 2.5) & (mask == 0)
    return np.rint(np.where(valid, depth_m, 0.) * 1000).astype("uint16")


def clean_view(rgb, depth_m, body_mask, hand, grasp, camera, intrinsic, inpainter):
    if rgb.dtype != np.uint8 or rgb.shape != (180, 320, 3) or body_mask.shape != rgb.shape[:2]:
        raise ValueError("Expected compact rectified RGB and a co-registered body mask")
    yellow, blue = semantic_masks(rgb)
    protection = yellow | blue
    clean, mask = inpainter.inpaint(rgb, (body_mask != 0).astype("u1")*255, protection)
    np.testing.assert_array_equal(mask, expanded_body_mask(body_mask, protection))
    state = np.r_[hand[:3, 3], hand[:3, :2].ravel(), grasp]
    clean, _ = render_virtual_gripper(clean, state, intrinsic, camera, np.eye(4))
    return clean, depth_millimetres(depth_m, mask), mask


def model_images(rgb, depth_mm, size, training=False):
    """B x V x H x W x RGB and optional millimetres -> image encoder channels."""
    b, v, h, w, c = rgb.shape
    color = rgb.flatten(0, 1).permute(0, 3, 1, 2).float().mul_(1/255)
    color = F.interpolate(color, size=tuple(size), mode="bilinear", align_corners=False)
    if training:
        gain = torch.empty((b*v, 1, 1, 1), device=color.device).uniform_(.9, 1.1)
        color = (color * gain + torch.empty_like(gain).uniform_(-.035, .035)).clamp_(0., 1.)
    if depth_mm is not None:
        z = depth_mm.reshape(b*v, 1, h, w).float().mul_(1/2500)
        z = F.interpolate(z, size=tuple(size), mode="nearest")
        color = torch.cat([color, z], dim=1)
    return color.reshape(b, v, color.shape[1], *size)
