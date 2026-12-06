"""Calibrated FIX and right RGB-D observations in the red-block replay scene."""
import json
from pathlib import Path
from types import SimpleNamespace

import cv2
import mujoco
import numpy as np

from camera_rig import MarkerTable, SCREEN_PATCHES
from model import camera_gl, look_at
from preprocess.EmbodimentCleanRGB import render_virtual_gripper
from replay_block import BlockScene
from rgb_geometry import SIZE, build_ict, calibrate_board
from rgb_masks import largest_component


FREE_GRIPPER = "free_gripper_one_hot_v1"
EMBODIMENT = "free_gripper"
WORKSPACE_CENTER = np.array([-.327, .209, .025])
GROW = np.ones((3, 3), np.uint8)


def resized_intrinsics(intrinsic, scale, xpad=0):
    scale = float(scale)
    return np.array([[scale, 0, (scale - 1) / 2 + xpad],
                     [0, scale, (scale - 1) / 2], [0, 0, 1]]) @ intrinsic


def set_camera(model, name, transform, intrinsic, width, height):
    camera = model.camera(name)
    camera.pos[:], camera.quat[:] = camera_gl(transform)
    model.cam_resolution[camera.id] = [width, height]
    model.cam_sensorsize[camera.id] = np.array([width, height]) * .001
    model.cam_intrinsic[camera.id] = np.array([
        intrinsic[0, 0], intrinsic[1, 1],
        (width - 1) / 2 - intrinsic[0, 2], (height - 1) / 2 - intrinsic[1, 2],
    ]) * .001


def camera_setup(calibration, reference_scene, retarget=False):
    fixed = json.loads(Path(calibration).read_text())
    experiment = json.loads(Path(reference_scene).read_text())
    right = experiment["right_realsense"]
    front_pose = np.asarray(fixed["T_marker_base"]) @ np.asarray(fixed["T_base_zed_left"])
    right_pose = np.asarray(right["T_marker_camera"])
    if retarget:
        front_pose = look_at(front_pose[:3, 3], WORKSPACE_CENTER)
        right_pose = look_at(right_pose[:3, 3], WORKSPACE_CENTER)
    return dict(cameras=np.stack([front_pose, right_pose]),
                native_k=np.stack([fixed["camera"]["K"], right["native_K"]]),
                table_meta={key: experiment[key] for key in ("tags", "table")},
                retargeted=retarget)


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


class RedRig(BlockScene):
    """Use actual rendered sensor pixels and current gripper proprioception."""
    def __init__(self, directory, setup):
        super().__init__(directory)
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
        self.jaw_ids = np.array(sorted(self.hand_geoms))
        self.edge = 2 * self.half_edge
        self.height = self.meta["dimensions"]["height_m"]

    def close(self):
        for renderer in (self.reset_renderer, self.right, self.front):
            renderer.close()

    def set_qpos(self, qpos):
        self.data.qpos[:] = qpos
        mujoco.mj_forward(self.model, self.data)

    def set_board(self, actual):
        self.texture = self.tabletop.texture_for(actual)
        self.tabletop.display(self.texture)
        for renderer in (self.right, self.reset_renderer):
            renderer._gl_context.make_current()
            mujoco.mjr_uploadTexture(self.model, renderer._mjr_context, self.tabletop.texture)

    def calibrate(self):
        self.reset_renderer.update_scene(self.data, camera="head")
        rgb = self.reset_renderer.render()
        return calibrate_board(rgb, self.cameras[0], self.native_k[0], self.tabletop)

    def view(self, renderer, name, depth=False):
        renderer.update_scene(self.data, camera=name)
        rgb = renderer.render().copy()
        z = None
        if depth:
            renderer.enable_depth_rendering()
            try:
                z = renderer.render().copy()
            finally:
                renderer.disable_depth_rendering()
        renderer.enable_segmentation_rendering()
        try:
            geom = renderer.render().copy()
        finally:
            renderer.disable_segmentation_rendering()
        hand = ((geom[..., 1] == int(mujoco.mjtObj.mjOBJ_GEOM))
                & np.isin(geom[..., 0], self.jaw_ids))
        return rgb, z, hand.astype(np.uint8)

    def capture(self, *, right=True, depth=True):
        front, _, hand = self.view(self.front, "head")
        if not right:
            return front, hand, None, None, None
        other, z, other_hand = self.view(self.right, "side", depth)
        return front, hand, other, z, other_hand

    def patch(self, condition):
        width_height, color = SCREEN_PATCHES[condition]
        camera = self.cameras[0]
        projected = self.k[0] @ (camera[:3, :3].T @ (WORKSPACE_CENTER - camera[:3, 3]))
        x, y = np.rint(projected[:2] / projected[2]).astype(int)
        w, h = np.asarray(width_height) // 2
        return (int(max(0, x-w)), int(max(0, y-h)),
                int(min(SIZE[0], x+w)), int(min(SIZE[1], y+h))), color

    def clean(self, rgb, mask, view, state):
        removal = cv2.dilate(mask, GROW)
        red, bowl, _ = segment(rgb)
        removal[(red > 0) | (bowl > 0)] = 0
        rgb = cv2.inpaint(rgb, removal, 3, cv2.INPAINT_TELEA)
        if view == 1:
            small = cv2.resize(rgb, (240, 180), interpolation=cv2.INTER_AREA)
            rgb = cv2.copyMakeBorder(small, 0, 0, 40, 40, cv2.BORDER_CONSTANT)
        rendered, _ = render_virtual_gripper(rgb, state, self.k[view], self.cameras[view], np.eye(4))
        return rendered

    def objects(self, front, other, depth, hand, grasp, reset_bowl=None):
        bowl, red = None, None
        other_bowl, other_red = None, None
        measured_depth = None
        if front is not None:
            bowl, red = colors_rgb(front, self.cameras[0], self.k[0], hand, grasp, self.edge, self.height)
        front_visible = red is not None
        if other is not None:
            other_bowl, other_red = colors_rgb(other, self.cameras[1], self.native_k[1],
                                              hand, grasp, self.edge, self.height)
            if depth is not None:
                measured_depth = aligned_depth_center(other, depth, self.cameras[1], self.native_k[1], self.edge)
        bowl = next((p for p in (bowl, other_bowl, reset_bowl) if p is not None), None)
        red = next((p for p in (measured_depth, red, other_red) if p is not None), None)
        poses, valid = new_poses(bowl, red)
        return poses, valid, (front_visible, measured_depth is not None)

    def tokens(self, hand, grasp, objects, valid, world_to_board, stats, views):
        indices = list(views)
        ict, mask, uv = build_ict(world_to_board @ hand, grasp, world_to_board @ objects, valid,
                                  world_to_board @ self.cameras[indices], self.k[indices], *stats)
        # Slot and type match the original trainer's embodiment token.
        ict[6, [0, 1, 19]] = [5., 1., -1.]
        mask[6] = True
        return ict, mask, uv


def paint_patch(rgb, box, color):
    result = rgb.copy()
    x0, y0, x1, y1 = box
    result[y0:y1, x0:x1] = color
    return result


def hand_state(hand, grasp):
    return np.r_[hand[:3, 3], hand[:3, :2].ravel(), grasp]
