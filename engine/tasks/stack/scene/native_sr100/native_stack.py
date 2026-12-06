"""Run the original stack observations and scoring on Lemon's native arms."""

import json
from pathlib import Path
import sys
from types import SimpleNamespace
from xml.etree import ElementTree as ET

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

LEMON_CONTROLLER = Path("/opt/ego2multi/workspace/code/HumanEgo/lemon_right_rgbd_benchmark_20261130/preours/two_head_marker_ict")
sys.path.insert(0, str(LEMON_CONTROLLER))

from embodiment_scene import (
    CONTACT_SOLIMP, CONTACT_SOLREF, GRASP_JAW_KEY, LEMON_OFFSET_TCP_M, MOUNT_YAW_DEG,
    OPEN_JAW_KEY, PREFIX, ROBOTS, TABLE_MOUNT, TCP_SITE, XARM_GRIP_TORQUE_LIMIT_NM,
    calibrate_tcp, jaw_geoms,
)
from eval_embodiment import EmbodiedRig
from camera_rig import MarkerTable
from model import quat
from red_observations import resized_intrinsics, set_camera
from rgb_geometry import SIZE
from stack_physics import StackTrial
from stack_policy_env import StackRig, spawn


def load(path):
    return json.loads(path.read_text())


def native_model(folder, robot_name, menagerie, tcp_offset, mount=TABLE_MOUNT):
    robot = ROBOTS[robot_name]
    root = ET.parse(folder / "scene.xml").getroot()
    options = root.find("option")
    options.set("timestep", ".001")
    options.set("integrator", "discrete")
    options.set("impratio", str(robot.impratio))
    root.find("visual/quality").set("offsamples", "0")
    compiler = root.find("compiler")
    for key in ("meshdir", "texturedir"):
        compiler.set(key, str((folder / "assets").resolve()))
    world = root.find("worldbody")
    world.remove(world.find("body[@name='gripper']"))
    for key in ("contact", "equality", "actuator"):
        root.remove(root.find(key))
    environment = mujoco.MjSpec.from_string(ET.tostring(root, encoding="unicode"))
    arm = mujoco.MjSpec.from_file(str(menagerie / robot.xml))
    if robot.grip == "grip_fingers_actuator":
        gripper = mujoco.MjSpec.from_file(str(menagerie / "robotiq_2f85/2f85.xml"))
        arm.attach(gripper, prefix="grip_", site=arm.site("attachment_site"))
    if robot_name == "xarm7":
        for joint in arm.joints:
            if joint.name.startswith(("left_", "right_")):
                joint.frictionloss = 0.
    edge = load(folder / "reconstruction.json")["dimensions"]["edge_m"]
    position, rotation, jaw_open, jaw_grasp = calibrate_tcp(arm, robot, edge)
    position += rotation @ (np.asarray(LEMON_OFFSET_TCP_M) - tcp_offset)
    arm.add_key(name=OPEN_JAW_KEY, qpos=jaw_open)
    arm.add_key(name=GRASP_JAW_KEY, qpos=jaw_grasp)
    if robot_name == "xarm7":
        limit = XARM_GRIP_TORQUE_LIMIT_NM
        arm.actuator(robot.grip).forcerange = [-limit, limit]
    base = Rotation.from_euler("z", MOUNT_YAW_DEG, degrees=True)
    actual_mount = mount - base.apply(arm.body(robot.base).pos)
    frame = environment.worldbody.add_frame(pos=actual_mount, quat=quat(base.as_matrix()))
    environment.attach(arm, prefix=PREFIX, frame=frame)
    environment.body(PREFIX + robot.wrist).add_site(
        name=TCP_SITE, pos=position, quat=quat(rotation), size=[.003, .003, .003],
        group=5, rgba=[0, 0, 0, 0])
    model = environment.compile()
    surfaces = [model.geom("support").id]
    for jaw in robot.jaws:
        surfaces.extend(jaw_geoms(model, model.body(PREFIX + jaw).id))
    model.geom_solref[surfaces] = CONTACT_SOLREF
    model.geom_solimp[surfaces] = CONTACT_SOLIMP
    model.geom_solmix[[model.geom("red_cube").id, model.geom("green_cube").id]] = 0.
    return model


class NativeStackRig(StackRig):
    configure_hand = EmbodiedRig.configure_hand
    hand_pose = EmbodiedRig.hand_pose
    reset_hand = EmbodiedRig.reset_hand
    begin_hand_motion = EmbodiedRig.begin_hand_motion
    contact = EmbodiedRig.contact

    def __init__(self, folder, robot_name, model, setup=None):
        self.meta = load(folder / "reconstruction.json")
        self.model = model
        self.robot = ROBOTS[robot_name]
        self.soft = None
        self.dt = model.opt.timestep
        self.support = model.geom("support").id
        self.fruit = model.geom("red_cube").id
        self.green = model.geom("green_cube").id
        self.ring = np.array(self.meta["green_xyz_m"][:2])
        self.edge = self.meta["dimensions"]["edge_m"]
        self.half_edge = self.edge / 2
        self.configure_hand()
        self.data = mujoco.MjData(model)
        self.front = None
        if setup is not None:
            self.cameras, self.native_k = setup["cameras"], setup["native_k"]
            self.k = np.stack([resized_intrinsics(self.native_k[0], .25),
                               resized_intrinsics(self.native_k[1], .375, 40)])
            set_camera(model, "head", self.cameras[0], self.native_k[0], 1280, 720)
            set_camera(model, "side", self.cameras[1], self.native_k[1], 640, 480)
            self.front = mujoco.Renderer(model, width=SIZE[0], height=SIZE[1])
            self.right = mujoco.Renderer(model, width=640, height=480)
            self.reset_renderer = mujoco.Renderer(model, width=1280, height=720)
            self.tabletop = MarkerTable(SimpleNamespace(renderer=self.front, model=model,
                                                        meta=setup["table_meta"]), folder)
            self.jaw_ids = np.asarray(sorted(self.hand_geoms))
            self.fixed_texture = self.tabletop.texture_for(np.eye(4))

    def set_hand_target(self, data, position, quaternion, fraction, motion):
        data.mocap_pos[0] = position
        data.mocap_quat[0] = quaternion
        self.controller.apply(data, fraction, motion)

    def set_texture(self, texture):
        if self.tabletop.active is texture:
            return
        self.tabletop.display(texture)
        for renderer in (self.right, self.reset_renderer):
            renderer._gl_context.make_current()
            mujoco.mjr_uploadTexture(self.model, renderer._mjr_context, self.tabletop.texture)

    def close(self):
        if self.front is not None:
            super().close()


def initial_pose(folder):
    with np.load(folder / "trace.npz", allow_pickle=False) as f:
        q = f["qpos"][0, :7]
    pose = np.eye(4)
    pose[:3, 3] = q[:3]
    pose[:3, :3] = Rotation.from_quat(q[3:][[1, 2, 3, 0]]).as_matrix()
    return pose


def training_reference(source, initial):
    names = load(source / "data_selection.json")["split"]["train"]
    candidates = []
    for name in names:
        with np.load(source / "actions" / name / "actions_marker_ours.npz", allow_pickle=False) as saved:
            poses = saved["T_marker_grasp"][saved["action_valid"]]
        relative = initial[:3, :3].T @ poses[0, :3, :3]
        distance = np.linalg.norm(poses[0, :3, 3] - initial[:3, 3])
        cost = float(distance + .035 * Rotation.from_matrix(relative).magnitude())
        candidates.append((cost, name, poses))
    _, name, poses = min(candidates, key=lambda item: item[0])
    return name, poses[8::8]


def create_trial(rig, layout, initial):
    spawn(rig, layout["red_spawn_xy_m"], layout["green_spawn_xy_m"])
    trial = StackTrial(rig, layout["index"], initial)
    return trial


def known_pose_trial(rig, layout, initial, tcp_offset):
    """Check reach and physical support with observed block positions."""
    trial = create_trial(rig, layout, initial)

    def move(position, rotation, grasp, frames):
        start = trial.data.mocap_pos[0].copy()
        last = Rotation.from_quat(trial.data.mocap_quat[0][[1, 2, 3, 0]])
        relative = (last.inv() * Rotation.from_matrix(rotation)).as_rotvec()
        for fraction in np.linspace(1 / frames, 1., frames):
            axis = (last * Rotation.from_rotvec(fraction * relative)).as_matrix()
            trial.advance(rig, (1 - fraction) * start + fraction * position, axis, grasp)

    yaw = rig.meta["yaw_rad"]["red"]
    axis = np.array([np.cos(yaw), np.sin(yaw), 0.])
    direction = np.array([0., 0., -1.])
    rotation = np.column_stack((axis, direction, np.cross(axis, direction)))
    center = trial.settled.copy()
    grasp_z = .10 * rig.edge
    target = center + [0., 0., grasp_z] - rotation @ tcp_offset
    above = target + [0., 0., .10]
    move(above, rotation, 0, 32)
    move(target, rotation, 0, 23)
    move(target, rotation, 1, 18)
    move(above, rotation, 1, 25)
    green = trial.data.body("green_body").xpos.copy()
    actual_offset = rig.hand_pose(trial.data)[:3, 3] - trial.fruit.qpos[:3]
    drop = green + [0., 0., rig.edge + .004] + actual_offset
    move(np.r_[drop[:2], above[2]], rotation, 1, 33)
    move(drop, rotation, 1, 23)
    move(drop, rotation, 0, 18)
    move(drop + [0., 0., .085], rotation, 0, 15)
    return trial
