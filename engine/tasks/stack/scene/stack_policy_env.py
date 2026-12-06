"""Lemon's simulated observation stack with the red and green block as task objects."""
import json
from pathlib import Path
from types import SimpleNamespace

import cv2
import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from camera_rig import MarkerTable
from model import quat
from preprocess.EmbodimentCleanRGB import render_virtual_gripper
from red_observations import (
    GROW, RedRig, camera_setup, pixels_of, ray_on_plane, resized_intrinsics, set_camera, span_center, unproject,
)
from rgb_geometry import SIZE
from rgb_masks import largest_component
from stack_physics import StackScene


def segment(rgb):
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    red = cv2.inRange(hsv, (0, 140, 65), (13, 255, 255)) | cv2.inRange(hsv, (165, 140, 65), (179, 255, 255))
    green = cv2.inRange(hsv, (36, 140, 65), (85, 255, 255))
    return largest_component(red), largest_component(green)


def color_centers(rgb, camera, intrinsic, hand, grasp, edge):
    red, green = segment(rgb)
    rp, gp = pixels_of(red, 14), pixels_of(green, 14)
    red_xyz, green_xyz = None, None
    if gp is not None:
        uv = span_center(gp)
        green_xyz = ray_on_plane(uv[None], .77 * edge, camera, intrinsic)[0]
        green_xyz[2] = .5 * edge
    if rp is not None:
        uv = span_center(rp)
        height = .77 * edge
        if gp is not None and np.linalg.norm(uv - span_center(gp)) < max(3, .85 * np.ptp(rp, axis=0).max()):
            height += edge
        if grasp:
            height = max(height, hand[2, 3] - .018)
        red_xyz = ray_on_plane(uv[None], height, camera, intrinsic)[0]
        red_xyz[2] = height - .27 * edge
    return red_xyz, green_xyz


def depth_center(mask, depth, camera, intrinsic, edge):
    inner = cv2.erode(mask, GROW) > 0
    if inner.sum() < 40:
        inner = mask > 0
    valid = inner & np.isfinite(depth) & (depth > .12) & (depth < 2.)
    pixels = pixels_of(valid, 25)
    if pixels is None:
        return None
    world = unproject(pixels, depth[valid], camera, intrinsic)
    top_z = np.quantile(world[:, 2], .86)
    top = world[np.abs(world[:, 2] - top_z) < .0024]
    if len(top) >= max(25, .22 * len(world)) and np.ptp(top[:, :2], axis=0).min() > .42 * edge:
        center = span_center(top)
        center[2] -= edge / 2
        return center
    center = span_center(world)
    ray = center - camera[:3, 3]
    return center + .27 * edge * ray / np.linalg.norm(ray)


def aligned_depth_center(rgb, depth, camera, intrinsic, edge):
    return depth_center(segment(rgb)[0], depth, camera, intrinsic, edge)


def scene_cameras(directory, calibration, reference):
    setup = camera_setup(calibration, reference)
    description = json.loads((Path(directory) / "reconstruction.json").read_text())
    fix = description["cameras"]["fix"]
    setup["cameras"][0] = fix["T_marker_camera"]
    setup["native_k"][0] = fix["K"]
    return setup


def spawn(env, red_xy, green_xy, angle_offsets=(0., 0.)):
    for color, xy, offset in zip(("red", "green"), (red_xy, green_xy), angle_offsets):
        address = env.model.jnt_qposadr[env.model.joint(color + "_free").id]
        pose = env.model.qpos0[address:address + 7]
        pose[:2] = xy
        yaw = env.meta["yaw_rad"][color] + offset
        pose[3:] = quat(Rotation.from_euler("z", yaw).as_matrix())
        env.meta[color + "_xyz_m"] = pose[:3].tolist()
    env.ring = np.asarray(green_xy).copy()


class StackRig(StackScene, RedRig):
    def __init__(self, directory, setup):
        StackScene.__init__(self, directory)
        self.data = mujoco.MjData(self.model)
        self.cameras, self.native_k = setup["cameras"], setup["native_k"]
        self.k = np.stack([resized_intrinsics(self.native_k[0], .25),
                           resized_intrinsics(self.native_k[1], .375, 40)])
        set_camera(self.model, "head", self.cameras[0], self.native_k[0], 1280, 720)
        set_camera(self.model, "side", self.cameras[1], self.native_k[1], 640, 480)
        self.front = mujoco.Renderer(self.model, width=SIZE[0], height=SIZE[1])
        self.right = mujoco.Renderer(self.model, width=640, height=480)
        self.reset_renderer = mujoco.Renderer(self.model, width=1280, height=720)
        self.tabletop = MarkerTable(SimpleNamespace(renderer=self.front, model=self.model,
                                                   meta=setup["table_meta"]), directory)
        self.texture = None
        self.jaw_ids = np.asarray(sorted(self.hand_geoms))
        self.edge = 2 * self.half_edge

    close = RedRig.close

    def clean(self, rgb, mask, view, state):
        removal = cv2.dilate(mask, GROW)
        red, green = segment(rgb)
        removal[(red > 0) | (green > 0)] = 0
        rgb = cv2.inpaint(rgb, removal, 3, cv2.INPAINT_TELEA)
        if view == 1:
            rgb = cv2.resize(rgb, (240, 180), interpolation=cv2.INTER_AREA)
            rgb = cv2.copyMakeBorder(rgb, 0, 0, 40, 40, cv2.BORDER_CONSTANT)
        encoded, _ = render_virtual_gripper(rgb, state, self.k[view], self.cameras[view], np.eye(4))
        return encoded

    def objects(self, front, other, depth, hand, grasp, reset_goal=None):
        red = green = None
        side_red = side_green = None
        red_depth = green_depth = None
        if front is not None:
            red, green = color_centers(front, self.cameras[0], self.k[0], hand, grasp, self.edge)
        if other is not None:
            side_red, side_green = color_centers(other, self.cameras[1], self.native_k[1], hand, grasp, self.edge)
            if depth is not None:
                observed = segment(other)
                red_depth, green_depth = [depth_center(mask, depth, self.cameras[1], self.native_k[1], self.edge)
                                          for mask in observed]
        locations = (next((p for p in (green_depth, green, side_green, reset_goal) if p is not None), None),
                     next((p for p in (red_depth, red, side_red) if p is not None), None))
        poses = np.broadcast_to(np.eye(4), (2, 4, 4)).copy()
        for i, p in enumerate(locations):
            if p is not None:
                poses[i, :3, 3] = p
        valid = np.array([p is not None for p in locations])
        return poses, valid, (red is not None, red_depth is not None)
