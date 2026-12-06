"""Calibrated RGB and RGB-D observations for the drawer policies."""

import cv2
import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from drawer_sim import KNOB_RADIUS, transform
from EmbodimentCleanRGB import render_virtual_gripper
from measure import on_plane, project, rays
from rgb_geometry import build_ict


SIZE = (320, 180)
LAYOUTS = ("fix", "fix_right", "fix_right_masked", "fix_right_front_dropout")
FREE_GRIPPER = "free_gripper_one_hot_v1"
DUAL_RGBD_POSE = "front_head_rgbd_marker_equal_weight_v1"
FRONT_FIRST_RGBD = "front_first_visible_rgbd_drawer_v1"


def camera_intrinsics(native):
    return np.array([[.25, 0, -.375], [0, .25, -.375], [0, 0, 1]]) @ native


def paint(rgb, patch, value=0):
    image = rgb.copy()
    x0, y0, x1, y1 = patch
    image[y0:y1, x0:x1] = value
    return image


def grip_pose(data):
    pose = np.eye(4)
    if mujoco.mj_name2id(data.model, mujoco.mjtObj.mjOBJ_BODY, "gripper") >= 0:
        tcp = data.body("gripper")
    else:
        from embodiment_scene import TCP_SITE
        tcp = data.site(TCP_SITE)
    pose[:3, :3] = tcp.xmat.reshape(3, 3)
    pose[:3, 3] = tcp.xpos
    return pose


def find_cabinet(rgb, depth, camera, intrinsic, dimensions, near):
    """Fit the visible blue top to its training dimensions."""
    red, green, blue = rgb.astype("i2").transpose(2, 0, 1)
    mask = (green-red > 27) & (blue-red > 35) & (blue-green > 5) & (blue-green < 45)
    v, u = np.nonzero(mask)
    if len(u) < 50:
        return None
    pixels = np.c_[u,v].astype("f8")
    height = dimensions[2]
    if depth is not None:
        z = depth[v,u]
        points = camera[:3,3] + rays(pixels, intrinsic, camera) * z[:,None]
        within = np.isfinite(points).all(axis=1) & (abs(points[:,2]-height)<.040)
        points, pixels = points[within], pixels[within]
    else:
        points = on_plane(pixels, intrinsic, camera, (0.,0.,1.), height)
    near_support = (np.linalg.norm(points[:,:2]-near,axis=1)<.213)
    pixels, points = pixels[near_support], points[near_support]
    if len(pixels)<45:
        return None
    count, labels, stats, _ = cv2.connectedComponentsWithStats(connected_mask(rgb, pixels))
    candidates = []
    columns, rows = pixels.T.astype(int)
    for label in range(1,count):
        if stats[label,4]<45:
            continue
        area = points[labels[rows,columns]==label]
        center, spans, angle = cv2.minAreaRect(area[:,:2].astype("f4"))
        axis = np.array([np.cos(np.deg2rad(angle)), np.sin(np.deg2rad(angle))])
        if abs(axis[0]) < abs(axis[1]):
            spans, axis = spans[::-1], np.array([axis[1], -axis[0]])
        axis *= np.sign(axis[0])
        if min(spans) < .047 or max(spans) > .255:
            continue
        pose = np.eye(4)
        pose[:2,:2] = np.column_stack([axis,[-axis[1], axis[0]]])
        pose[:2,3] = center
        pose[2,3] = np.median(area[:,2]) if depth is not None else height
        candidates.append((np.linalg.norm(np.array(spans)-dimensions[:2]), pose))
    return min(candidates, key=lambda row: row[0])[1] if candidates else None


def connected_mask(rgb, pixels):
    mask = np.zeros(rgb.shape[:2], "u1")
    x, y = pixels.astype(int).T
    mask[y, x] = 1
    return cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((3,3),"u1"))


def find_knob(rgb, depth, camera, intrinsic, cabinet, dimensions):
    """Find the blue upper knob along the cabinet's calibrated rail."""
    if cabinet is None:
        return None
    red, green, blue = rgb.astype("i2").transpose(2,0,1)
    mask = (blue-green>21) & (blue-red>34) & (red>35)
    v, u = np.nonzero(mask)
    if not len(u):
        return None
    y = dimensions[4]
    z = dimensions[3]
    xyz = on_plane(np.c_[u,v], intrinsic, camera, (0.,0.,1.), z)
    if depth is not None:
        depth_points = camera[:3,3] + rays(np.c_[u,v], intrinsic, camera)*depth[v,u,None]
        sane = (abs(depth_points[:,2]-z) < .026)
        xyz, v, u = depth_points[sane], v[sane], u[sane]
    local = (xyz - cabinet[:3,3]) @ cabinet[:3,:3]
    front = -dimensions[0]/2-.015
    allowed = (abs(local[:,1]-y)<.027) & (local[:,0] < front+.025) & (local[:,0]>front-.133)
    if allowed.sum()<3:
        return None
    x = local[allowed,0]
    # The nearest blue component ahead of the upper front is the active knob.
    # Laterally aligned lower knobs are rejected by the known upper height
    # and, when available, by their independently measured optical depth.
    cluster = np.sort(x)
    breaks = np.flatnonzero(np.diff(cluster)>.015)+1
    pieces = [p for p in np.split(cluster, breaks) if len(p)>=3]
    if not pieces:
        return None
    picked = min(pieces, key=lambda p: np.median(p)) if depth is not None else max(pieces,key=len)
    out = cabinet.copy()
    surface_offset = .007 if depth is not None else 0
    out[:3,3] = transform(cabinet, [float(np.median(picked))+surface_offset, y, z-cabinet[2,3]])
    return out


def visible_drawer_objects(rgb, depth, camera, intrinsic, dimensions, near):
    """Estimate the visible upper knob and resolve the cabinet's 180-degree ambiguity in one view."""
    cabinet = find_cabinet(rgb, depth, camera, intrinsic, dimensions, near)
    if cabinet is None:
        return None, None
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    valid = np.isfinite(depth) & (depth > 0)

    def points(mask):
        v, u = np.nonzero(mask & valid)
        return camera[:3, 3] + rays(np.c_[u, v], intrinsic, camera) * depth[v, u, None]

    # The knob hue is distinct from the blue cabinet top in the training RGB.
    # Connected support and valid optical depth keep masked pixels ineligible.
    blue = cv2.inRange(hsv, (105, 90, 40), (115, 255, 255))
    count, labels, stats, _ = cv2.connectedComponentsWithStats(blue)
    half_depth = dimensions[0] / 2
    active_z = cabinet[2, 3] - (dimensions[2] - dimensions[3])
    knobs = []
    for i in range(1, count):
        if stats[i, cv2.CC_STAT_AREA] < 3:
            continue
        cloud = points(labels == i)
        if len(cloud) < 3 or np.max(np.ptp(cloud, axis=0)) > 2.5 * KNOB_RADIUS:
            continue
        surface = np.median(cloud, axis=0)
        ray = surface - camera[:3, 3]
        center = surface + .75 * KNOB_RADIUS * ray / np.linalg.norm(ray)
        local = (center - cabinet[:3, 3]) @ cabinet[:3, :3]
        if half_depth - .012 < abs(local[0]) < half_depth + .16 and abs(local[1]) < .035:
            knobs.append((center, np.sign(local[0])))
    upper = [item for item in knobs if abs(item[0][2] - active_z) < .023]
    knob = min(upper, key=lambda item: abs(item[0][2] - active_z)) if upper else None
    if knob is not None:
        face_sign = knob[1]
    elif knobs:
        face_sign = np.sign(sum(item[1] for item in knobs))
    else:
        # A visible beige drawer face can disambiguate the cabinet even if the knob is hidden.
        beige = cv2.inRange(hsv, (27, 28, 45), (43, 78, 255)) > 0
        local = (points(beige) - cabinet[:3, 3]) @ cabinet[:3, :3]
        candidates = local[(abs(local[:, 1]) < dimensions[1] / 2)
                           & (abs(local[:, 0]) >= half_depth - .008)
                           & (abs(local[:, 0]) < half_depth + .15), 0]
        side = np.sign(candidates).mean() if len(candidates) >= 8 else 0.
        face_sign = np.sign(side) if abs(side) > .65 else 0.
    if face_sign == 0:
        return None, None
    if face_sign > 0:
        cabinet[:3, :2] *= -1
    if knob is None:
        return cabinet, None
    pose = cabinet.copy()
    pose[:3, 3] = knob[0]
    return cabinet, pose


class Sensors:
    def __init__(self, scene, model, dimensions):
        self.model = model
        self.dimensions = np.asarray(dimensions)
        self.cameras = np.stack([scene["T_marker_fix"], scene["T_marker_head"]])
        self.k = np.stack([camera_intrinsics(np.array(scene[f"{key}_intrinsic"]))
                           for key in ("fix", "head")])
        self.midpoint = np.array(scene["T_primary_backup"])[:2,3]/2
        self.camera_names = ("fix", "head")
        self.renderer = mujoco.Renderer(model, height=SIZE[1], width=SIZE[0])
        self.options = mujoco.MjvOption()
        self.options.geomgroup[5] = 0
        if mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "gripper") >= 0:
            hand = [model.geom(key).id for key in ("palm", "wrist", "left_finger", "right_finger")]
        else:
            hand = [i for i, body in enumerate(model.geom_bodyid) if model.body(body).name.startswith("robot_")]
        model.geom_group[hand] = 5

    def capture(self, data, view, depth=False):
        self.renderer.update_scene(data, camera=self.camera_names[view], scene_option=self.options)
        rgb = self.renderer.render().copy()
        optical = None
        if depth:
            self.renderer.enable_depth_rendering()
            optical = self.renderer.render().copy()
            self.renderer.disable_depth_rendering()
        return rgb, optical

    def objects(self, rgb, depth, view):
        k, camera = self.k[view], self.cameras[view]
        cabinet = find_cabinet(rgb, depth, camera, k, self.dimensions, self.midpoint)
        drawer = find_knob(rgb, depth, camera, k, cabinet, self.dimensions)
        return cabinet, drawer

    def visible_rgbd(self, rgb, depth, view):
        return visible_drawer_objects(rgb, depth, self.cameras[view], self.k[view], self.dimensions, self.midpoint)

    def clean(self, rgb, view, hand, grasp):
        state = np.r_[hand[:3,3], hand[:3,:2].ravel(), grasp]
        return render_virtual_gripper(rgb, state, self.k[view], self.cameras[view], np.eye(4))[0]

    def tokens(self, hand, grasp, objects, stats, views, world_to_board=None):
        valid = np.array([p is not None for p in objects], bool)
        poses = np.array([p if p is not None else np.eye(4) for p in objects])
        cameras = self.cameras[list(views)]
        if world_to_board is not None:
            hand, poses, cameras = world_to_board @ hand, world_to_board @ poses, world_to_board @ cameras
        ict, mask, uv = build_ict(hand, grasp, poses, valid, cameras, self.k[list(views)], *stats)
        ict[6,[0,1,19]] = [5.,1.,-1.]
        mask[6] = True
        return ict, mask, uv, valid

    def close(self):
        self.renderer.close()


def front_patch(sensors, rng):
    location = np.r_[sensors.midpoint, sensors.dimensions[2]*.6]
    x, y = project(location, sensors.k[0], sensors.cameras[0])
    x += rng.integers(-9,10)
    y += rng.integers(-6,7)
    return (int(max(0,x-57)), int(max(0,y-39)), int(min(SIZE[0],x+57)), int(min(SIZE[1],y+39)))


def combine(first, second):
    return tuple(b if b is not None else a for a,b in zip(first,second,strict=True))


def fuse_rgbd_objects(front, secondary):
    """Fuse each object's two estimates in the common desk-marker frame."""
    fused = []
    for a, b in zip(front, secondary, strict=True):
        if a is None or b is None:
            fused.append(b if a is None else a)
            continue
        pose = np.eye(4)
        pose[:3, 3] = (a[:3, 3] + b[:3, 3]) / 2
        pose[:3, :3] = Rotation.from_matrix([a[:3, :3], b[:3, :3]]).mean().as_matrix()
        fused.append(pose)
    return tuple(fused)
