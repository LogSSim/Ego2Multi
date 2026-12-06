"""Lemon's native Menagerie arms in the red-block and bowl MuJoCo fixture."""
from functools import lru_cache
import json
from pathlib import Path
from types import SimpleNamespace
from xml.etree import ElementTree as ET

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from camera_rig import MarkerTable
from embodiment_scene import (CONTACT_SOLIMP, CONTACT_SOLREF, GRASP_JAW_KEY, LEMON_OFFSET_TCP_M, MOUNT_YAW_DEG,
                              OPEN_JAW_KEY, PREFIX, ROBOTS, TABLE_MOUNT, TCP_SITE, XARM_GRIP_TORQUE_LIMIT_NM,
                              calibrate_tcp, jaw_geoms)
from embodiment_tokens import ARM_SLOT, add_arm_token
from eval_embodiment import EmbodiedRig
from model import quat
from red_observations import RedRig, SIZE, resized_intrinsics, set_camera
from replay_block import BlockTrial, FPS, WALL_M
from rgb_geometry import build_ict
from arx_r5_asset import R5_NAME, calibrate_r5_tcp, register_r5

register_r5(ROBOTS)


HOME = np.eye(4)
HOME[:3,:3] = [[1.,0.,0.],[0.,0.,1.],[0.,-1.,0.]]
HOME[:3,3] = [-.335,.315,.190]


@lru_cache(maxsize=16)
def jaw_calibration(menagerie, name, edge_m):
    robot = ROBOTS[name]
    arm = mujoco.MjSpec.from_file(str(menagerie/robot.xml))
    if robot.grip == "grip_fingers_actuator":
        arm.attach(mujoco.MjSpec.from_file(str(menagerie/"robotiq_2f85/2f85.xml")),
                   prefix="grip_",site=arm.site("attachment_site"))
    if name=="xarm7":
        for joint in arm.joints:
            if joint.name.startswith(("left_","right_")):
                joint.frictionloss = 0.
    if name == R5_NAME:
        return calibrate_r5_tcp(arm, edge_m)
    pos,orientation,open_jaw,close_jaw = calibrate_tcp(arm,robot,edge_m)
    return pos+orientation@LEMON_OFFSET_TCP_M,orientation,open_jaw,close_jaw


def build_native(folder, meta, menagerie, name, offset):
    robot = ROBOTS[name]
    root = ET.parse(folder/"scene.xml").getroot()
    options = root.find("option")
    options.set("timestep",".001")
    options.set("integrator","discrete")
    options.set("impratio",str(robot.impratio))
    root.find("visual/quality").set("offsamples","0")
    for attribute in ("meshdir","texturedir"):
        root.find("compiler").set(attribute,str((folder/"assets").resolve()))
    world = root.find("worldbody")
    world.remove(world.find("body[@name='gripper']"))
    for key in ("contact","equality","actuator"):
        existing = root.find(key)
        if existing is not None:
            root.remove(existing)
    env = mujoco.MjSpec.from_string(ET.tostring(root,encoding="unicode"))
    arm = mujoco.MjSpec.from_file(str(menagerie/robot.xml))
    if robot.grip == "grip_fingers_actuator":
        arm.attach(mujoco.MjSpec.from_file(str(menagerie/"robotiq_2f85/2f85.xml")),
                   prefix="grip_",site=arm.site("attachment_site"))
    if name=="xarm7":
        for joint in arm.joints:
            if joint.name.startswith(("left_","right_")):
                joint.frictionloss = 0.
        arm.actuator(robot.grip).forcerange = [-XARM_GRIP_TORQUE_LIMIT_NM,XARM_GRIP_TORQUE_LIMIT_NM]
    pinch,orientation,open_jaw,close_jaw = jaw_calibration(menagerie,name,meta["dimensions"]["edge_m"])
    arm.add_key(name=OPEN_JAW_KEY,qpos=open_jaw)
    arm.add_key(name=GRASP_JAW_KEY,qpos=close_jaw)
    mount = Rotation.from_euler("z",MOUNT_YAW_DEG,degrees=True)
    base = TABLE_MOUNT-mount.apply(arm.body(robot.base).pos)
    env.attach(arm,prefix=PREFIX,frame=env.worldbody.add_frame(pos=base,quat=quat(mount.as_matrix())))
    env.body(PREFIX+robot.wrist).add_site(name=TCP_SITE,pos=pinch-orientation@offset,quat=quat(orientation),
                                        size=[.003]*3,group=5,rgba=[0.]*4)
    model = env.compile()
    surfaces = [model.geom("support").id]
    for jaw in robot.jaws:
        surfaces.extend(jaw_geoms(model,model.body(PREFIX+jaw).id))
    model.geom_solref[surfaces] = CONTACT_SOLREF
    model.geom_solimp[surfaces] = CONTACT_SOLIMP
    model.geom_solmix[model.geom("red_cube").id] = 0.
    return model


class NativeRedRig(RedRig):
    configure_hand = EmbodiedRig.configure_hand
    hand_pose = EmbodiedRig.hand_pose
    reset_hand = EmbodiedRig.reset_hand
    begin_hand_motion = EmbodiedRig.begin_hand_motion
    contact = EmbodiedRig.contact

    def __init__(self, folder, name, menagerie, offset, setup=None, *, model_path=None, reset_q=None):
        self.meta = json.loads((folder/"reconstruction.json").read_text())
        self.robot_name,self.robot,self.soft = name,ROBOTS[name],None
        self.offset = np.asarray(offset)
        self.model = (build_native(folder,self.meta,menagerie,name,self.offset) if model_path is None
                      else mujoco.MjModel.from_binary_path(str(model_path)))
        self.dt = self.model.opt.timestep
        self.support = self.table = self.model.geom("support").id
        self.green,self.fruit = self.model.geom("green_cube").id,self.model.geom("red_cube").id
        self.ring = np.asarray(self.meta["bowl_xyz_m"][:2])
        self.bowl_geoms = set(np.flatnonzero(self.model.geom_bodyid==self.model.body("bowl_body").id))
        self.edge = self.meta["dimensions"]["edge_m"]
        self.height = self.meta["dimensions"]["height_m"]
        self.half_edge = self.edge/2
        self.inner_rim = self.meta["dimensions"]["radius_m"]-WALL_M
        self.floor = -self.height+.010
        self.configure_hand()
        self.controller.reset_q = reset_q
        self.data = mujoco.MjData(self.model)
        self.renderers = ()
        if setup is not None:
            self.cameras,self.native_k = setup["cameras"],setup["native_k"]
            self.k = np.stack([resized_intrinsics(self.native_k[0],.25),
                               resized_intrinsics(self.native_k[1],.375,40)])
            set_camera(self.model,"head",self.cameras[0],self.native_k[0],1280,720)
            set_camera(self.model,"side",self.cameras[1],self.native_k[1],640,480)
            self.front = mujoco.Renderer(self.model,width=SIZE[0],height=SIZE[1])
            self.right = mujoco.Renderer(self.model,width=640,height=480)
            self.reset_renderer = mujoco.Renderer(self.model,width=1280,height=720)
            self.renderers = (self.reset_renderer,self.right,self.front)
            self.tabletop = MarkerTable(SimpleNamespace(renderer=self.front,model=self.model,meta=setup["table_meta"]),folder)
            self.texture = None
            self.jaw_ids = np.array(sorted(self.hand_geoms))

    def set_hand_target(self, data, position, rotation, fraction, motion):
        super().set_hand_target(data,position,rotation,fraction,motion)
        self.controller.apply(data,fraction,motion)

    def close(self):
        for renderer in self.renderers:
            renderer.close()

    def tokens(self, hand, grasp, objects, valid, world_to_board, stats, views):
        indices = list(views)
        ict,mask,uv = build_ict(world_to_board@hand,grasp,world_to_board@objects,valid,
                              world_to_board@self.cameras[indices],self.k[indices],*stats)
        if self.robot_name == R5_NAME:
            if mask[ARM_SLOT] or np.any(ict[ARM_SLOT]):
                raise ValueError("R5 requires an empty embodiment token slot")
        else:
            ict,mask = add_arm_token(ict,mask,self.robot_name)
        return ict,mask,uv

    def set_scene(self, red_xy, bowl_xy, *, stacked=False):
        for name,xy in (("red",red_xy),("bowl",bowl_xy)):
            idx = self.model.jnt_qposadr[self.model.joint(name+"_free").id]
            self.model.qpos0[idx:idx+2] = xy
            self.meta[name+"_xyz_m"][:2] = xy
        if stacked != self.meta["stacked"]:
            raise ValueError("This scene has a different reset support")
        self.ring = np.asarray(bowl_xy,dtype=float)
        mujoco.mj_resetData(self.model,self.controller.ik_data)


def red_plan(env,index):
    """Physically replay a position-conditioned grasp trajectory on the native arm."""
    trial = BlockTrial(env,index,HOME)
    block = trial.fruit.qpos[:3].copy()
    yaw = env.meta["red_yaw_rad"]
    rotation = Rotation.from_euler("z",yaw).as_matrix()@HOME[:3,:3]
    pick = block-rotation@env.offset
    above = pick+[0,0,.110]

    def leg(point, grasp, seconds, orientation=rotation):
        n = round(seconds*FPS)
        start = trial.data.mocap_pos[0].copy()
        initial = Rotation.from_quat(trial.data.mocap_quat[0][[1,2,3,0]])
        final = Rotation.from_matrix(orientation)
        change = (initial.inv()*final).as_rotvec()
        for u in np.arange(1,n+1)/n:
            f = float(u*u*(3-2*u))
            rot = (initial*Rotation.from_rotvec(f*change)).as_matrix()
            trial.advance(env,start+f*(point-start),rot,grasp)

    leg(above,False,1.3)
    leg(pick,False,1.3)
    leg(pick,True,.9)
    leg(above,True,1.2)
    t = env.hand_pose(trial.data)[:3,3]-trial.fruit.qpos[:3]
    goal = np.r_[env.ring,t[2]+env.height+.038]
    goal[:2] += t[:2]
    leg(goal+[0,0,.035],True,2.1)
    leg(goal,True,.8)
    leg(goal,False,.8)
    leg(goal+[0,0,.075],False,1.)
    leg(goal+[0,0,.075],False,.8)
    return trial
