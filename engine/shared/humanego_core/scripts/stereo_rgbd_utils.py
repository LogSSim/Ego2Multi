"""Small, dependency-light helpers for a two-camera ZED RGB-D ACT input.

The recorder stores one ``zed_depth_m`` image.  That image is rectified and
aligned to the left optical image, so it must not be copied into the right
camera slot.  :func:`project_left_depth_to_right` reprojects the left Z image
through the calibrated rectified stereo baseline and z-buffers collisions to
produce a right-eye Z image.  The function operates at policy resolution; it
is therefore cheap enough to run while preparing an ACT dataset and keeps the
same nearest-neighbour semantics as the existing single-view depth path.

The right image and right depth use the same ``H x W`` policy grid.  Invalid
pixels are zero.  ``mask_depth`` is used after HumanEgo hand/arm removal so
that a removed hand is not still visible in the depth branch.
"""
from __future__ import annotations

import cv2
import numpy as np


def scale_intrinsics(K: np.ndarray, source_hw: tuple[int, int], output_hw: tuple[int, int]) -> np.ndarray:
    """Scale a rectified intrinsic matrix from ``(H, W)`` to ``(H, W)``."""
    source_h, source_w = map(float, source_hw)
    out_h, out_w = map(float, output_hw)
    value = np.asarray(K, dtype=np.float64).copy()
    if value.shape != (3, 3) or not np.isfinite(value).all():
        raise ValueError("K must be a finite 3x3 matrix")
    value[0] *= out_w / source_w
    value[1] *= out_h / source_h
    return value


def _z_buffer(flat_index: np.ndarray, values: np.ndarray, size: int) -> np.ndarray:
    """Write the nearest value for every projected pixel (zero when empty)."""
    result = np.zeros(size, dtype=np.float32)
    if not len(flat_index):
        return result
    order = np.argsort(values, kind="stable")
    flat = np.asarray(flat_index, dtype=np.int64)[order]
    depth = np.asarray(values, dtype=np.float32)[order]
    pixels, first = np.unique(flat, return_index=True)
    result[pixels] = depth[first]
    return result


def project_left_depth_to_right(
    depth_left: np.ndarray,
    K_left: np.ndarray,
    K_right: np.ndarray,
    baseline_m: float,
    *,
    output_hw: tuple[int, int] | None = None,
    min_depth_m: float = 0.05,
    max_depth_m: float = 5.0,
) -> np.ndarray:
    """Reproject a rectified left optical-Z image into right optical-Z.

    ``K_left`` and ``K_right`` are for the *source* image if ``output_hw`` is
    supplied.  The right camera centre is ``[baseline_m, 0, 0]`` in the left
    camera frame, hence ``u_right`` uses ``X - baseline_m``.  This is the ZED
    rectified convention used in the stored metadata.  The result contains
    optical Z (metres), not Euclidean range.

    Sparse forward projection leaves holes at occlusion boundaries.  ACT gets
    an explicit validity mask and therefore holes remain zero; no temporal or
    spatial completion is silently applied.
    """
    source = np.asarray(depth_left)
    if source.ndim != 2 or source.dtype.kind not in "fc":
        raise ValueError("depth_left must be a floating HxW array")
    if not np.isfinite(baseline_m) or baseline_m <= 0:
        raise ValueError("baseline_m must be positive")
    source_hw = tuple(map(int, source.shape))
    target_hw = source_hw if output_hw is None else tuple(map(int, output_hw))
    if target_hw[0] <= 0 or target_hw[1] <= 0:
        raise ValueError("output_hw must be positive")
    depth = source if source_hw == target_hw else cv2.resize(
        source.astype(np.float32), (target_hw[1], target_hw[0]),
        interpolation=cv2.INTER_NEAREST)
    # K is calibrated at the source frame.  Rescaling a depth image changes
    # its pixel coordinates, so use matrices on that same target grid.
    kl = scale_intrinsics(K_left, source_hw, target_hw)
    kr = scale_intrinsics(K_right, source_hw, target_hw)
    h, w = target_hw
    yy, xx = np.indices((h, w), dtype=np.float32)
    z = depth.astype(np.float32, copy=False)
    valid = np.isfinite(z) & (z > min_depth_m) & (z < max_depth_m)
    x = (xx - kl[0, 2]) * z / kl[0, 0]
    y = (yy - kl[1, 2]) * z / kl[1, 1]
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        ur = kr[0, 0] * ((x - float(baseline_m)) / z) + kr[0, 2]
        vr = kr[1, 1] * (y / z) + kr[1, 2]
    # Avoid casting NaN/Inf to an arbitrary integer before applying valid.
    valid &= np.isfinite(ur) & np.isfinite(vr)
    ui = np.rint(np.where(valid, ur, 0)).astype(np.int64)
    vi = np.rint(np.where(valid, vr, 0)).astype(np.int64)
    valid &= (ui >= 0) & (ui < w) & (vi >= 0) & (vi < h)
    flat = vi[valid] * w + ui[valid]
    result = _z_buffer(flat, z[valid], h * w).reshape(h, w)
    return result


def mask_depth(depth: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Zero depth at a resized HumanEgo removal mask.

    Masking depth is necessary when RGB hand pixels are inpainted.  Otherwise
    the ACT depth branch receives the original hand silhouette and the visual
    gap has not actually been removed.
    """
    value = np.asarray(depth, dtype=np.float32).copy()
    remove = np.asarray(mask) > 0
    if value.ndim != 2 or remove.shape != value.shape:
        raise ValueError("depth and mask must have matching HxW shapes")
    value[remove] = 0.0
    invalid = ~np.isfinite(value) | (value <= 0)
    value[invalid] = 0.0
    return value


def stereo_depth_pair(
    depth_left: np.ndarray,
    K_left: np.ndarray,
    K_right: np.ndarray,
    baseline_m: float,
    *,
    output_hw: tuple[int, int] = (180, 320),
    left_mask: np.ndarray | None = None,
    right_mask: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Return left/right policy-resolution depth after optional mask removal."""
    min_depth_m, max_depth_m = 0.05, 5.0
    source_hw = tuple(map(int, np.asarray(depth_left).shape))
    h, w = map(int, output_hw)
    # Reproject at the recorder's native grid first.  A forward projection at
    # 180x320 can quantize two neighbouring source pixels into the same target
    # pixel and amplify holes near object boundaries; only resize after the
    # calibrated z-buffer has selected the nearest source sample.
    left = cv2.resize(np.asarray(depth_left, np.float32), (w, h), interpolation=cv2.INTER_NEAREST)
    right_native = project_left_depth_to_right(depth_left, K_left, K_right, baseline_m)
    right = cv2.resize(right_native, (w, h), interpolation=cv2.INTER_NEAREST)
    # Reapply the same strict validity interval after the final resize.  A
    # nearest-neighbour resize can otherwise carry a native pixel outside the
    # interval into the policy grid even though projection filtered it.
    left = np.where(np.isfinite(left) & (left > min_depth_m) & (left < max_depth_m), left, 0.0).astype(np.float32)
    right = np.where(np.isfinite(right) & (right > min_depth_m) & (right < max_depth_m), right, 0.0).astype(np.float32)
    if left_mask is not None:
        left = mask_depth(left, left_mask)
    if right_mask is not None:
        right = mask_depth(right, right_mask)
    return left, right

