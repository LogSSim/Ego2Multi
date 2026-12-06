"""Locate the turquoise moving bowl and the pale receiving bowl in calibrated views."""
import cv2
import numpy as np
from scipy.optimize import least_squares

from geometry import optical_points

UPPER = 1
LOWER = 0
NAMES = ('lower_bowl', 'upper_bowl')
COLOR_BOUNDS = (([18, 7, 117], [74, 115, 255]), ([78, 36, 68], [93, 180, 255]))
WORKSPACE = np.array([[-.56, -.03], [-.16, .56], [-.022, .31]])
OBJECT_TRACK_VERSION = 2


def contours(rgb, role):
    h, w = rgb.shape[:2]
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    lower, upper = COLOR_BOUNDS[role]
    mask = cv2.inRange(hsv, np.array(lower), np.array(upper))
    if role == LOWER:
        # The cream bowl is warmer than the gray table, including in shadow.
        red,green,blue = rgb.transpose(2,0,1).astype(np.int16)
        mask[(red<blue+6)|(green<blue+4)] = 0
    kernel = np.ones((max(3, int(w / (240 if role==LOWER else 180)) | 1),) * 2, 'u1')
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    components, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    min_area = h * w * (.00055 if role==LOWER else .00024)
    max_area = h * w * .045
    usable = [obj for obj in components if len(obj) >= 12 and min_area < cv2.contourArea(obj) < max_area]
    if role==LOWER:
        elliptical=[]
        for obj in usable:
            _,axes,_=cv2.fitEllipse(obj)
            minor,major=sorted(axes)
            if minor>0 and minor/major>=.36:
                filling=4*cv2.contourArea(obj)/(np.pi*minor*major)
                if .65<=filling<=1.30:
                    elliptical.append(obj)
        usable=elliptical
    return sorted(usable, key=cv2.contourArea, reverse=True)[:8]


def frame_from_normal(center, normal):
    normal = np.asarray(normal, float)
    normal /= np.linalg.norm(normal)
    if normal[2] < 0:
        normal *= -1
    x = np.array([1., 0., 0.]) - normal[0] * normal
    x /= np.linalg.norm(x)
    out = np.eye(4)
    out[:3, :3] = np.column_stack((x, np.cross(normal, x), normal))
    out[:3, 3] = center
    return out


def xy_circle(points, radius=None):
    xy = points[:, :2]
    initial = np.median(xy, axis=0)
    if radius is not None:
        fit = least_squares(lambda p: np.linalg.norm(xy-p[:2], axis=1)-p[2],
                            [*initial, radius], loss='soft_l1', f_scale=.006,
                            bounds=([-.65,-.25,.83*radius],[.12,.7,1.15*radius]), max_nfev=24)
    else:
        fit = least_squares(lambda p: np.linalg.norm(xy-p[:2], axis=1)-p[2],
                            [*initial, .064], loss='soft_l1', f_scale=.006,
                            bounds=([-.65,-.25,.041],[.12,.7,.096]), max_nfev=24)
    return fit.x[:2], fit.x[2]


def estimate_depth(rgb, depth, intrinsic, camera, role, prior=None, radius=None):
    """Estimate metric rim center and normal from the current HEAD RGB-D."""
    options = []
    for contour in contours(rgb, role):
        full = np.zeros(depth.shape, 'u1')
        cv2.drawContours(full, [contour], 0, 1, thickness=-1)
        rr, cc = np.where((full > 0) & np.isfinite(depth) & (depth > .1) & (depth < 2.0))
        if len(rr) < 100:
            continue
        step = max(1, len(rr) // 2500)
        rr, cc = rr[::step], cc[::step]
        pts = optical_points(depth, rr, cc, intrinsic, camera)
        allowed = ((pts >= WORKSPACE[:, 0]) & (pts <= WORKSPACE[:, 1])).all(axis=1)
        pts = pts[allowed]
        if len(pts) < .6 * len(rr):
            continue
        median = np.median(pts, axis=0)
        if median[2] < .007 or (role == LOWER and median[2] > .065):
            continue
        if prior is not None and np.linalg.norm(median[:2]-prior[:2]) > (.10 if role == LOWER else .32):
            continue
        xy_contour = contour.reshape(-1, 2)
        # The contour can end at a depth hole or include distant background.
        outer = np.zeros(depth.shape, 'u1')
        cv2.drawContours(outer, [contour], 0, 1, thickness=max(3, rgb.shape[1]//185))
        edge = outer[rr[allowed], cc[allowed]].astype(bool)
        if edge.sum() < 30:
            continue
        edge_xyz = pts[edge]
        edge_xyz = edge_xyz[np.linalg.norm(edge_xyz[:,:2]-median[:2], axis=1) < .105]
        if len(edge_xyz) < 25:
            continue
        center_xy, rim = xy_circle(edge_xyz, radius)
        radial = np.linalg.norm(edge_xyz[:, :2]-center_xy, axis=1)
        good = abs(radial-rim) < .020
        if good.sum() < 24:
            continue
        outer_pts = edge_xyz[good]
        # Exclude table pixels spilling over a silhouette.
        outer_pts = outer_pts[outer_pts[:,2] > np.quantile(pts[:,2], .37)]
        if len(outer_pts) < 16:
            continue
        xy = outer_pts[:,:2] - center_xy
        design = np.c_[xy, np.ones(len(xy))]
        beta = np.linalg.lstsq(design, outer_pts[:,2], rcond=None)[0]
        if role == LOWER or np.linalg.norm(beta[:2]) > .7:
            beta = [0.,0.,np.quantile(outer_pts[:,2],.62)]
        z = float(np.clip(beta[2], np.quantile(pts[:,2], .52), np.quantile(pts[:,2], .96)))
        center = np.r_[center_xy,z]
        if role==LOWER and prior is not None and np.linalg.norm(center[:2]-prior[:2])>.035:
            continue
        penalty = abs(rim - (radius or .065)) * 1.5
        penalty += np.median(abs(radial-rim))
        if prior is not None:
            penalty += .18*np.linalg.norm(center[:2]-prior[:2])
        elif role == UPPER:
            penalty += .16*abs(center[2]-.046)
        if role == LOWER:
            penalty += .85*max(0., .038-center[2], center[2]-.057)
        normal = [-beta[0], -beta[1], 1.]
        quality = dict(radius_m=float(rim), contour_px=int(len(xy_contour)),
                       radial_error_m=float(np.median(abs(radial-rim))),
                       observed_points=int(len(pts)), color_rgb=np.median(rgb[rr[allowed],cc[allowed]],axis=0).astype(int))
        options.append((penalty, frame_from_normal(center, normal), quality))
    if not options:
        return None, None
    _, pose, quality = min(options, key=lambda item:item[0])
    return pose, quality


def observe_capture(images, poses, intrinsics, radii=None):
    """Use visible measurements only. A prior ranks detections and is never returned as one."""
    results = np.broadcast_to(np.eye(4), (len(poses), 2, 4, 4)).copy()
    valid = np.zeros((len(poses),2), bool)
    prior = [None, None]
    diagnostics = []
    for index, (rgb, depth) in enumerate(images):
        frame = [None,None]
        for role in (LOWER, UPPER):
            if not np.isfinite(poses[index]).all():
                continue
            pose, quality = estimate_depth(rgb, depth, intrinsics, poses[index], role, prior[role],
                                           radii[role] if radii is not None else None)
            if pose is not None:
                prior[role] = pose[:3,3]
                results[index,role] = pose
                valid[index,role] = True
                frame[role] = quality
        diagnostics.append(frame)
    return results, valid, diagnostics


def initial_bowls(poses, valid):
    initial = np.broadcast_to(np.eye(4),(2,4,4)).copy()
    for k in (LOWER,UPPER):
        rows = np.flatnonzero(valid[:25,k])
        if len(rows)<3:
            raise ValueError(f'Sparse initial HEAD detection for bowl {k}')
        initial[k,:3,3] = np.median(poses[rows[:8],k,:3,3],axis=0)
    return initial


