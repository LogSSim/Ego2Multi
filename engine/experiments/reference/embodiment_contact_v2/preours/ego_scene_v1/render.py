"""Render a paired RGB-D observation from an exported scene, without raw data."""
import argparse
import json
from pathlib import Path

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from model import camera_gl, look_at, quat


LABELS = ["background", "table", "lemon", "ring", "gripper"]


class Scene:
    def __init__(self, folder, width=640, *, model=None):
        self.meta = json.loads((folder/"reconstruction.json").read_text())
        with np.load(folder/"trajectory.npz") as data:
            self.path = {key: data[key] for key in data.files}
        self.model = mujoco.MjModel.from_xml_path(str(folder/"scene.xml")) if model is None else model
        self.data = mujoco.MjData(self.model)
        w, h = self.meta["camera"]["size"]
        self.width, self.height = width, round(width*h/w)
        self.renderer = mujoco.Renderer(self.model, height=self.height, width=self.width)
        self.intrinsic = np.array(self.meta["camera"]["K"])
        self.side_pose = np.array(self.meta["side"]["T_marker_camera"])
        self.class_by_geom = np.zeros(self.model.ngeom, np.uint8)
        for i in range(self.model.ngeom):
            name = self.model.geom(i).name
            if name in ("support", "desk_color"):
                self.class_by_geom[i] = 1
            elif name == "fruit":
                self.class_by_geom[i] = 2
            elif name == "blue_ring" or name.startswith("rim_"):
                self.class_by_geom[i] = 3
            elif name in ("palm", "wrist", "left_finger", "right_finger"):
                self.class_by_geom[i] = 4
        if model is None:
            self.frame(0)

    def camera(self, name, t_world_cv, k=None):
        cam = self.model.camera(name)
        cam.pos[:], cam.quat[:] = camera_gl(t_world_cv)
        if k is not None:
            w, h = self.model.cam_resolution[cam.id]
            sx, sy = self.model.cam_sensorsize[cam.id] / [w, h]
            self.model.cam_intrinsic[cam.id] = [k[0, 0]*sx, k[1, 1]*sy, ((w-1)/2-k[0, 2])*sx, ((h-1)/2-k[1, 2])*sy]
        mujoco.mj_forward(self.model, self.data)

    def frame(self, row, gripper=True):
        if not 0 <= row < len(self.path["frame_index"]):
            raise IndexError(f"Frame outside recording: {row}")
        d, p = self.data, self.path
        self.camera("head", p["T_marker_head"][row])
        d.joint("lemon_free").qpos[:] = np.r_[p["lemon_xyz"][row],
            quat(Rotation.from_euler("z", p["lemon_yaw"][row]).as_matrix())]
        if gripper and p["grasp_valid"][row]:
            pose = p["T_marker_grasp"][row]
            d.mocap_pos[0], d.mocap_quat[0] = pose[:3, 3], quat(pose[:3, :3])
        else:
            d.mocap_pos[0], d.mocap_quat[0] = [0, 0, 1.6], [1, 0, 0, 0]
        d.joint("gripper_free").qpos[:] = np.r_[d.mocap_pos[0], d.mocap_quat[0]]
        # The source label is binary. Show a nominal object-sized aperture
        # after closure; it is not a measured jaw displacement or contact.
        aperture = min(self.meta["lemon"]["full_size_m"][:2]) if p["grasp_state"][row] else .085
        slide = np.clip((aperture-.085)/2, -.040, 0.)
        for side in ("left", "right"):
            d.joint(side+"_slide").qpos[0] = slide
            d.actuator(side+"_drive").ctrl[0] = slide
        d.time = p["time_s"][row]
        mujoco.mj_forward(self.model, d)

    def rgb(self, camera):
        self.renderer.update_scene(self.data, camera=camera)
        return self.renderer.render().copy()

    def observation(self, camera):
        rgb = self.rgb(camera)
        self.renderer.enable_depth_rendering()
        depth = self.renderer.render().copy()
        self.renderer.disable_depth_rendering()
        classes, is_geom = self.class_mask()
        depth[~is_geom] = np.nan
        return rgb, depth, classes

    def class_mask(self):
        """Get the classes for the camera most recently passed to rgb()."""
        self.renderer.enable_segmentation_rendering()
        ids = self.renderer.render()
        self.renderer.disable_segmentation_rendering()
        is_geom = (ids[:, :, 1] == int(mujoco.mjtObj.mjOBJ_GEOM)) & (ids[:, :, 0] >= 0)
        classes = np.zeros(ids.shape[:2], np.uint8)
        classes[is_geom] = self.class_by_geom[ids[:, :, 0][is_geom]]
        return classes, is_geom

    def close(self):
        self.renderer.close()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--scene", required=True, type=Path)
    p.add_argument("--frame", type=int, default=70)
    p.add_argument("--width", type=int, default=640)
    p.add_argument("--side-eye", type=float, nargs=3, metavar=("X", "Y", "Z"))
    p.add_argument("--side-target", type=float, nargs=3, metavar=("X", "Y", "Z"))
    p.add_argument("--without-gripper", action="store_true")
    p.add_argument("--out", required=True, type=Path)
    args = p.parse_args()
    scene = Scene(args.scene, args.width)
    try:
        scene.frame(args.frame, not args.without_gripper)
        side = scene.side_pose
        if args.side_eye is not None or args.side_target is not None:
            eye = side[:3, 3] if args.side_eye is None else args.side_eye
            target = args.side_target or scene.meta["side"]["look_at_marker_m"]
            side = look_at(np.asarray(eye, float), np.asarray(target, float))
            scene.camera("side", side)
        arrays = {}
        for name in ["head", "side"]:
            rgb, depth, mask = scene.observation(name)
            arrays[name+"_rgb"], arrays[name+"_depth_m"], arrays[name+"_mask"] = rgb, depth, mask
        k = scene.intrinsic.copy()
        sx, sy = np.array([scene.width, scene.height]) / scene.meta["camera"]["size"]
        k[:2] *= np.array([[sx], [sy]])
        k[0, 2] += (sx-1)/2
        k[1, 2] += (sy-1)/2
        args.out.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(args.out, **arrays, K=k, T_marker_head=scene.path["T_marker_head"][args.frame],
            T_marker_side=side, frame_index=scene.path["frame_index"][args.frame],
            image_timestamp_ns=scene.path["head_image_timestamp_ns"][args.frame], class_names=LABELS)
        print(args.out)
    finally:
        scene.close()


if __name__ == "__main__":
    main()
