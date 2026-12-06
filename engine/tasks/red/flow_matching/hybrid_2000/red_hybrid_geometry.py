"""Red block and bowl RGB-D ICT geometry shared by H20 and capture_host."""
import cv2
import numpy as np

from rgb_masks import largest_component


GROW = np.ones((3,3),np.uint8)


def unproject(pixels, depths, camera, intrinsic):
    rays = np.column_stack([pixels, np.ones(len(pixels))]) @ np.linalg.inv(intrinsic).T
    return (rays * depths[:, None]) @ camera[:3, :3].T + camera[:3, 3]


def ray_on_plane(pixels, height, camera, intrinsic):
    origin = camera[:3, 3]
    rays = unproject(pixels, np.ones(len(pixels)), camera, intrinsic) - origin
    return origin + rays * ((height - origin[2]) / rays[:, 2, None])


def pixels_of(mask, count):
    y, x = np.nonzero(mask)
    return np.column_stack([x, y]) if len(x) >= count else None


def span_center(points):
    low, high = np.quantile(points, [.03, .97], axis=0)
    return (low + high) / 2


def segment(rgb):
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    red = (cv2.inRange(hsv, (0, 140, 65), (13, 255, 255))
           | cv2.inRange(hsv, (165, 140, 65), (179, 255, 255)))
    bowl = cv2.inRange(hsv, (70, 45, 50), (105, 220, 255))
    green = cv2.inRange(hsv, (36, 140, 65), (72, 255, 255))
    return tuple(largest_component(mask) for mask in (red, bowl, green))


def colors_rgb(rgb, camera, intrinsic, hand, grasp, edge, height):
    red, bowl, green = segment(rgb)
    red_pixels = pixels_of(red, 14)
    green_pixels = pixels_of(green, 18)
    bowl_pixels = pixels_of(bowl, 26)
    block_center, bowl_center = None, None
    if red_pixels is not None:
        center = span_center(red_pixels)
        plane = edge * .77
        if green_pixels is not None:
            span = float(np.ptp(red_pixels, axis=0).max())
            if np.linalg.norm(center - span_center(green_pixels)) < max(span * .80, 3):
                plane += edge
        if grasp:
            plane = max(plane, hand[2, 3] - .018)
        block_center = ray_on_plane(center[None], plane, camera, intrinsic)[0]
        block_center[2] = max(edge / 2, plane - .27 * edge)
    if bowl_pixels is not None:
        bowl_center = ray_on_plane(span_center(bowl_pixels)[None], .65 * height, camera, intrinsic)[0]
        bowl_center[2] = height
    return bowl_center, block_center


def aligned_depth_center(rgb, depth, camera, intrinsic, edge):
    red = segment(rgb)[0]
    inner = cv2.erode(red, GROW) > 0
    if inner.sum() < 60:
        inner = red > 0
    good = inner & np.isfinite(depth) & (depth > .12) & (depth < 2.)
    pixels = pixels_of(good, 30)
    if pixels is None:
        return None
    points = unproject(pixels, depth[good], camera, intrinsic)
    top_z = np.quantile(points[:, 2], .86)
    top = points[np.abs(points[:, 2] - top_z) < .0024]
    if len(top) >= max(28, .22 * len(points)) and np.ptp(top[:, :2], axis=0).min() > .42 * edge:
        center = span_center(top)
        center[2] -= edge / 2
        return center
    # The visible sides are closer than the center, including when the cube tilts.
    center = span_center(points)
    towards_cube = center - camera[:3, 3]
    return center + .27 * edge * towards_cube / np.linalg.norm(towards_cube)


def new_poses(bowl, red):
    poses = np.broadcast_to(np.eye(4), (2, 4, 4)).copy()
    flags = np.array([bowl is not None, red is not None])
    for i, p in enumerate((bowl, red)):
        if p is not None:
            poses[i, :3, 3] = p
    return poses, flags


def protected(rgb):
    red, bowl, _ = segment(rgb)
    return red | bowl
