"""RGB sensors, rigid wrist mount and reset-time tabletop marker calibration."""
from pathlib import Path

import cv2
import mujoco
import numpy as np

from eval_rollout import XY_BOUNDS, Runtime, build_ict
from preprocess.EmbodimentCleanRGB import render_virtual_gripper
from reconstruct import semantic_masks
from replay_dataset import SIZE, pose
from rgb_only_pose import RGBPose
from rgb_geometry import DICTIONARY, calibrate_board
from right_rgbd import estimate_lemon

VIEWS = ("fix", "right", "wrist")
LAYOUTS = {"fix": (0,), "right": (1,), "wrist": (2,), "fix_right": (0, 1), "fix_wrist": (0, 2)}
MARKER_XY_M = .04
MARKER_YAW_DEG = 12.
REPLAN = 8
SCREEN_SIZE_PX = (34, 24)
SCREEN_PATCHES = {
    "fixed_screen": (SCREEN_SIZE_PX, (71, 73, 75)),
    "fixed_black": ((68, 48), (0, 0, 0)),
}


def screen_patch(condition, camera, intrinsic, shape):
    """Return the FIX image rectangle (end-exclusive) and RGB for this condition."""
    center = np.r_[XY_BOUNDS.mean(axis=0), .025]
    uvw = intrinsic @ (camera[:3,:3].T @ (center-camera[:3,3]))
    u,v = np.rint(uvw[:2]/uvw[2]).astype(int)
    (w,h), color = SCREEN_PATCHES[condition]
    box = (max(0,u-w//2), max(0,v-h//2), min(shape[1],u+w//2), min(shape[0],v+h//2))
    return tuple(int(value) for value in box), color


def fixed_screen(rgb, camera, intrinsic, condition="fixed_screen"):
    """Fixed image-plane obstruction centered on the middle of the reset workspace."""
    (x0,y0,x1,y1), color = screen_patch(condition, camera, intrinsic, rgb.shape)
    output = rgb.copy()
    output[y0:y1,x0:x1] = color
    return output


def moved_board(seed, index):
    rng = np.random.default_rng([seed, index])
    xy = rng.uniform(-MARKER_XY_M, MARKER_XY_M, 2)
    return pose([*xy, 0.], np.deg2rad(rng.uniform(-MARKER_YAW_DEG, MARKER_YAW_DEG)))


def wrist_mount():
    mount = np.eye(4)
    mount[:3, 3] = [.026, -.135, -.055]
    forward = np.array([0., .035, 0.]) - mount[:3, 3]
    forward /= np.linalg.norm(forward)
    right = np.array([1., 0., 0.]) - forward[0] * forward
    right /= np.linalg.norm(right)
    mount[:3, :3] = np.column_stack([right, np.cross(forward, right), forward])
    return mount


def table_pixels(corners, shape, bounds):
    xmin, xmax, ymin, ymax = bounds
    h, w = shape[:2]
    return np.column_stack([(ymax-corners[:, 1])*w/(ymax-ymin)-.5,
                            (xmax-corners[:, 0])*h/(xmax-xmin)-.5]).astype("f4")


class MarkerTable:
    """Move both prints on the reconstructed texture without changing any collision geometry."""
    def __init__(self, scene, folder):
        self.scene = scene
        self.corners = np.asarray(scene.meta["tags"]["corners_marker_m"])
        self.bounds = scene.meta["table"]["bounds_xy_m"]
        self.ids = scene.meta["tags"]["ids"]
        atlas = cv2.cvtColor(cv2.imread(str(Path(folder)/"assets/desk.png")), cv2.COLOR_BGR2RGB)
        model = scene.model
        self.texture = model.texture("observed_table").id
        idx = self.texture
        h, w = model.tex_height[idx], model.tex_width[idx]
        start = model.tex_adr[idx]
        self.buffer = model.tex_data[start:start+h*w*3].reshape(h, w, 3)
        if atlas.shape != self.buffer.shape:
            raise ValueError((atlas.shape, self.buffer.shape))
        if np.array_equal(atlas, self.buffer):
            self.flip = False
        elif np.array_equal(atlas[::-1], self.buffer):
            self.flip = True
        else:
            raise ValueError("Cannot establish orientation of original MuJoCo texture")
        removal = np.zeros(atlas.shape[:2], np.uint8)
        for c in self.corners:
            larger = c.mean(0) + 1.28*(c-c.mean(0))
            cv2.fillConvexPoly(removal, table_pixels(larger, atlas.shape, self.bounds).round().astype("i4"), 255)
        self.desk = cv2.inpaint(atlas, removal, 8, cv2.INPAINT_TELEA)
        self.prints = []
        for tag_id in self.ids:
            tag = cv2.aruco.generateImageMarker(DICTIONARY, tag_id, 160)
            tag = np.where(tag, 226, 28).astype("u1")
            self.prints.append(cv2.copyMakeBorder(tag, 16, 16, 16, 16, cv2.BORDER_CONSTANT, value=233))
        self.active = None

    def texture_for(self, board):
        atlas = self.desk.copy()
        for corners, tag in zip(self.corners, self.prints):
            transformed = corners @ board[:3, :3].T + board[:3, 3]
            px = table_pixels(transformed, atlas.shape, self.bounds)
            source = np.float32([[15.5,15.5],[175.5,15.5],[175.5,175.5],[15.5,175.5]])
            warp = cv2.getPerspectiveTransform(source, px)
            patch = cv2.warpPerspective(tag, warp, atlas.shape[1::-1])
            area = cv2.warpPerspective(np.full_like(tag, 255), warp, atlas.shape[1::-1]) > 127
            atlas[area] = patch[area, None]
        return np.ascontiguousarray(atlas[::-1] if self.flip else atlas)

    def display(self, texture):
        if texture is self.active:
            return
        self.buffer[:] = texture
        renderer = self.scene.renderer
        renderer._gl_context.make_current()
        mujoco.mjr_uploadTexture(self.scene.model, renderer._mjr_context, self.texture)
        self.active = texture


class Rig(Runtime):
    def __init__(self, scene, folder, calibration):
        super().__init__(scene, calibration)
        self.table = MarkerTable(scene, folder)
        self.mount = wrist_mount()
        self.all_k = self.k[[0,1,1]]
        self.measured_right = scene.meta.get("right_realsense")
        self.right_renderer = None
        self.right_texture = None
        self.right_depth_intrinsics = None
        self.right_depth_lemon = None
        if self.measured_right:
            native = np.asarray(self.measured_right["native_K"])
            self.all_k[1] = np.array([[.375,0,40+(.375-1)/2],[0,.375,(.375-1)/2],[0,0,1]]) @ native
        self.reset_pose = self.cameras[0].copy()
        self.reset_native_k = self.k[0].copy()
        self.reset_native_k[:2,2] += .375
        self.reset_native_k[:2] *= 4
        self.front_cache = {}
        self.ring_consensus = False
        self.reset_renderer = None

    def enable_right_rgbd(self):
        if not self.measured_right or self.measured_right["native_size"] != [640, 480]:
            raise ValueError("Right RGB-D needs the calibrated 640x480 camera")
        self.right_depth_intrinsics = np.asarray(self.measured_right["native_K"])

    def camera_poses(self, hand):
        return np.stack([*self.cameras, hand @ self.mount])

    def calibrate(self, texture):
        self.table.display(texture)
        if not np.array_equal(self.cameras[0], self.reset_pose):
            self.scene.camera("head", self.reset_pose, self.reset_native_k)
        # The fixed, calibrated sensor supplies a single reset frame to every camera layout.
        if self.reset_renderer is None:
            self.reset_renderer = mujoco.Renderer(self.model, height=720, width=1280)
        renderer = self.reset_renderer
        renderer._gl_context.make_current()
        mujoco.mjr_uploadTexture(self.model, renderer._mjr_context, self.table.texture)
        renderer.update_scene(self.scene.data, camera="head")
        raw = renderer.render()
        return calibrate_board(raw, self.reset_pose, self.reset_native_k, self.table)

    def set_moving_head(self, camera, native_k, policy_k):
        self.cameras[0] = camera
        self.all_k[0] = policy_k
        self.scene.camera("head", camera, native_k)

    def close(self):
        if self.reset_renderer is not None:
            self.reset_renderer.close()
        if self.right_renderer is not None:
            self.right_renderer.close()
        self.scene.close()

    def right_rgb(self, texture, native=False):
        """Rectified RGB in the measured optical frame, with its full 4:3 field of view."""
        if self.right_renderer is None:
            self.right_renderer = mujoco.Renderer(self.model, height=480, width=640)
        render = self.right_renderer
        if self.right_texture is not texture:
            render._gl_context.make_current()
            mujoco.mjr_uploadTexture(self.model, render._mjr_context, self.table.texture)
            self.right_texture = texture
        render.update_scene(self.scene.data, camera="side")
        rgb = render.render().copy()
        if native:
            return rgb
        if self.right_depth_intrinsics is not None:
            self.right_depth_lemon = estimate_lemon(render, rgb, self.cameras[1],
                                                    self.right_depth_intrinsics, self.radii)
        render.enable_segmentation_rendering()
        ids = render.render()
        render.disable_segmentation_rendering()
        geom = (ids[:,:,1] == int(mujoco.mjtObj.mjOBJ_GEOM)) & (ids[:,:,0] >= 0)
        classes = np.zeros(geom.shape,np.uint8)
        classes[geom] = self.scene.class_by_geom[ids[:,:,0][geom]]
        rgb = cv2.copyMakeBorder(cv2.resize(rgb,(240,180),interpolation=cv2.INTER_AREA),0,0,40,40,cv2.BORDER_CONSTANT)
        classes = cv2.copyMakeBorder(cv2.resize(classes,(240,180),interpolation=cv2.INTER_NEAREST),0,0,40,40,cv2.BORDER_CONSTANT)
        return rgb, classes

    def capture(self, hand, grasp, requested, texture, screen=False, *, pose_screen="match"):
        self.table.display(texture)
        transforms = self.camera_poses(hand)
        state = np.r_[hand[:3,3], hand[:3,:2].ravel(), grasp]
        raw, clean = [], []
        for i in requested:
            if i == 1 and self.measured_right:
                rgb, classes = self.right_rgb(texture)
            else:
                slot = "head" if i == 0 else ("wrist_cam" if self.measured_right else "side")
                if i != 0:
                    self.scene.camera(slot, transforms[i])
                rgb = self.scene.rgb(slot)
                classes, _ = self.scene.class_mask()
            pose_rgb = rgb
            if i == 0 and screen:
                rgb = fixed_screen(rgb, transforms[i], self.all_k[i],
                                   "fixed_screen" if screen is True else screen)
            if i == 0:
                if pose_screen == "match" or pose_screen == screen:
                    pose_rgb = rgb
                elif pose_screen != "clear":
                    pose_rgb = fixed_screen(pose_rgb, transforms[i], self.all_k[i], pose_screen)
            removal = cv2.dilate(np.uint8(classes == 4), np.ones((3,3), np.uint8))
            lemon, ring = semantic_masks(rgb)
            removal[(lemon > 0) | (ring > 0)] = 0
            erased = cv2.inpaint(rgb, removal, 3, cv2.INPAINT_TELEA)
            rendered, _ = render_virtual_gripper(erased, state, self.all_k[i], transforms[i], np.eye(4))
            if i == 0 and screen == "fixed_black":
                rendered = fixed_screen(rendered, transforms[i], self.all_k[i], screen)
            raw.append(pose_rgb)
            clean.append(rendered)
        return raw, np.stack(clean)

    def detect(self, raw, layout, cameras, prior, grasp):
        # Reuse the known shape; only extrinsics depend on the current robot feedback.
        ids = list(LAYOUTS[layout])
        if layout not in self.front_cache:
            self.front_cache[layout] = RGBPose(cameras[ids], self.all_k[ids], self.scene.meta,
                                               ring_consensus=self.ring_consensus)
        front = self.front_cache[layout]
        front.transforms = cameras[ids]
        front.world_to_camera = np.linalg.inv(front.transforms)
        poses, valid, prior = front.fit(raw, prior, supported=not grasp)
        if 1 in ids and self.right_depth_lemon is not None:
            if not valid[1]:
                poses[1] = self.right_depth_lemon
            poses[1, :3, 3] = self.right_depth_lemon[:3, 3]
            valid[1] = True
        return poses, valid, prior

    def tokens(self, board_from_world, hand, grasp, objects, valid, cameras, layout, mean, std):
        ids = list(LAYOUTS[layout])
        return build_ict(board_from_world @ hand, grasp, board_from_world @ objects, valid,
                         board_from_world @ cameras[ids], self.all_k[ids], mean, std)
