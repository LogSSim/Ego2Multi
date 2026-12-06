"""Estimate a visible object surface reference from rectified left RGB-D."""
from dataclasses import dataclass

import cv2
import numpy as np


@dataclass(frozen=True)
class ObjectConfig:
    hsv_lower: tuple = (18, 80, 70)
    hsv_upper: tuple = (43, 255, 255)
    min_pixels: int = 50
    max_area_fraction: float = 0.08
    min_depth_fraction: float = 0.35
    min_depth_m: float = 0.15
    max_depth_m: float = 2.0
    depth_cluster_gap_m: float = 0.03
    min_cluster_fraction: float = 0.6
    max_depth_mad_m: float = 0.02
    max_radius_m: float = 0.12
    ambiguity_ratio: float = 0.6
    roi_xyxy: tuple = (0., 0., 1., 1.)

    def validate(self):
        for name in ('max_area_fraction', 'min_depth_fraction', 'min_cluster_fraction', 'ambiguity_ratio'):
            if not 0 < getattr(self, name) <= 1:
                raise ValueError(f'{name} must be in (0, 1]')
        for name in ('depth_cluster_gap_m', 'max_depth_mad_m', 'max_radius_m'):
            if not np.isfinite(getattr(self, name)) or getattr(self, name) <= 0:
                raise ValueError(f'{name} must be positive')
        if self.min_pixels < 3 or not 0 < self.min_depth_m < self.max_depth_m < np.inf:
            raise ValueError('Invalid depth limits or minimum pixel count')
        if len(self.roi_xyxy) != 4:
            raise ValueError('roi_xyxy must contain four normalized coordinates')
        left, top, right, bottom = self.roi_xyxy
        if not (0 <= left < right <= 1 and 0 <= top < bottom <= 1):
            raise ValueError('ROI must be a nonempty normalized box')
        if (len(self.hsv_lower) != 3 or len(self.hsv_upper) != 3
                or any(not 0 <= low <= high <= limit for low, high, limit in
                       zip(self.hsv_lower, self.hsv_upper, (179, 255, 255)))):
            raise ValueError('Invalid OpenCV HSV limits')


def estimate_object(rgb, depth, camera_matrix, config=None, supplied_mask=None):
    config = config or ObjectConfig()
    config.validate()
    camera_matrix = np.asarray(camera_matrix, float)
    if rgb.dtype != np.uint8 or rgb.ndim != 3 or rgb.shape[2] != 3 or depth.shape != rgb.shape[:2]:
        raise ValueError('Expected uint8 RGB and aligned optical-Z depth')
    if (camera_matrix.shape != (3, 3) or not np.isfinite(camera_matrix).all()
            or min(camera_matrix[0, 0], camera_matrix[1, 1]) <= 0
            or not np.allclose(camera_matrix[2], [0, 0, 1])):
        raise ValueError('Expected calibrated rectified pinhole intrinsics')
    height, width = depth.shape
    if supplied_mask is None:
        hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
        mask = cv2.inRange(hsv, np.array(config.hsv_lower), np.array(config.hsv_upper))
    else:
        if supplied_mask.shape != depth.shape:
            raise ValueError('Object mask must match the original image grid')
        mask = (supplied_mask > 0).astype(np.uint8) * 255
    left, top, right, bottom = config.roi_xyxy
    region = np.zeros_like(mask)
    region[int(top * height):int(np.ceil(bottom * height)), int(left * width):int(np.ceil(right * width))] = 255
    mask &= region
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    component_count, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
    candidates = [index for index in range(1, component_count)
                  if stats[index, cv2.CC_STAT_AREA] >= config.min_pixels]
    candidates.sort(key=lambda index: stats[index, cv2.CC_STAT_AREA], reverse=True)
    result = dict(position_camera_m=np.full(3, np.nan), valid=False, radius_m=np.nan,
                  principal_axes=np.full((3, 3), np.nan), eigenvalues=np.full(3, np.nan),
                  orientation_valid=False, pixel_count=0, depth_fraction=0., depth_mad_m=np.nan,
                  status='no_object_mask', candidate_count=len(candidates))
    empty = np.zeros_like(mask)
    if not candidates:
        return result, empty
    if stats[candidates[0], cv2.CC_STAT_AREA] / mask.size > config.max_area_fraction:
        result['status'] = 'oversized_mask'
        return result, empty
    if (len(candidates) > 1 and stats[candidates[1], cv2.CC_STAT_AREA]
            >= config.ambiguity_ratio * stats[candidates[0], cv2.CC_STAT_AREA]):
        result['status'] = 'ambiguous_instances'
        return result, empty
    mask = (labels == candidates[0]).astype(np.uint8)
    mask = cv2.erode(mask, np.ones((3, 3), np.uint8))
    result['pixel_count'] = int(mask.sum())
    selected = (mask > 0) & np.isfinite(depth) & (depth > config.min_depth_m) & (depth < config.max_depth_m)
    result['depth_fraction'] = float(selected.sum() / max(1, mask.sum()))
    if selected.sum() < config.min_pixels or result['depth_fraction'] < config.min_depth_fraction:
        result['status'] = 'insufficient_depth'
        return result, mask
    rows, columns = np.nonzero(selected)
    depths = depth[selected].astype(float)
    order = np.argsort(depths)
    clusters = np.split(order, np.flatnonzero(np.diff(depths[order]) > config.depth_cluster_gap_m) + 1)
    cluster = max(clusters, key=len)
    if len(cluster) / len(depths) < config.min_cluster_fraction:
        result['status'] = 'ambiguous_depth_layers'
        return result, mask
    median_depth = np.median(depths[cluster])
    depth_mad = float(1.4826 * np.median(np.abs(depths[cluster] - median_depth)))
    result['depth_mad_m'] = depth_mad
    if depth_mad > config.max_depth_mad_m:
        result['status'] = 'unstable_depth'
        return result, mask
    cluster = cluster[np.abs(depths[cluster] - median_depth) <= max(0.005, 3 * depth_mad)]
    if len(cluster) < config.min_pixels:
        result['status'] = 'insufficient_inliers'
        return result, mask
    rays = np.column_stack([columns[cluster], rows[cluster], np.ones(len(cluster))]) @ np.linalg.inv(camera_matrix).T
    points = rays * depths[cluster, None]
    center = np.median(points, axis=0)
    radius = float(np.percentile(np.linalg.norm(points - center, axis=1), 90))
    if radius > config.max_radius_m:
        result['status'] = 'implausible_extent'
        return result, mask
    eigenvalues, axes = np.linalg.eigh(np.cov(points.T))
    axes = axes[:, ::-1]
    if np.linalg.det(axes) < 0:
        axes[:, -1] *= -1
    result.update(position_camera_m=center, valid=True, radius_m=radius,
                  principal_axes=axes, eigenvalues=eigenvalues[::-1], status='visible_surface_estimate')
    return result, mask


def validate_object_track(time_s, frame_index, position, valid, max_speed_m_s=1.0, max_gap_s=0.12):
    """Reject both ends of implausible object jumps; never invent occluded observations."""
    accepted = np.asarray(valid, bool).copy()
    if len(accepted) < 2:
        return accepted
    time_delta = np.diff(time_s)
    speed = np.linalg.norm(np.diff(position, axis=0), axis=1) / time_delta
    pairs = (accepted[1:] & accepted[:-1] & (np.diff(frame_index) == 1)
             & (time_delta <= max_gap_s) & (speed > max_speed_m_s))
    indices = np.flatnonzero(pairs)
    accepted[indices] = False
    accepted[indices + 1] = False
    return accepted
