"""Build articulated lemon scenes from the recorded table and Menagerie models."""

from dataclasses import dataclass
import xml.etree.ElementTree as ET

import mujoco
import numpy as np
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation

from model import lemon_vertices, numbers, quat


@dataclass(frozen=True)
class Robot:
    xml: str
    base: str
    wrist: str
    forward: tuple
    jaws: tuple
    arm: tuple
    grip: str
    opening: tuple
    home: str = "home"


ROBOTS = {
    "xarm7": Robot(
        "ufactory_xarm7/xarm7.xml", "link_base", "xarm_gripper_base_link",
        (0, 0, 1), ("left_finger", "right_finger"),
        tuple(f"act{i}" for i in range(1, 8)), "gripper", (0, 255),
    ),
    "aloha2": Robot(
        "aloha/aloha.xml", "left/base_link", "left/gripper_link",
        (1, 0, 0), ("left/left_finger_link", "left/right_finger_link"),
        tuple(f"left/{name}" for name in ("waist", "shoulder", "elbow", "forearm_roll",
                                          "wrist_angle", "wrist_rotate")),
        "left/gripper", (.037, .002), "neutral_pose",
    ),
    "panda": Robot(
        "franka_emika_panda/panda.xml", "link0", "hand",
        (0, 0, 1), ("left_finger", "right_finger"),
        tuple(f"actuator{i}" for i in range(1, 8)), "actuator8", (255, 0),
    ),
    "ur5e": Robot(
        "universal_robots_ur5e/ur5e.xml", "base", "grip_base",
        (0, 0, 1), ("grip_left_pad", "grip_right_pad"),
        ("shoulder_pan", "shoulder_lift", "elbow", "wrist_1", "wrist_2", "wrist_3"),
        "grip_fingers_actuator", (0, 255),
    ),
}
PREFIX = "robot_"
TABLE_MOUNT = np.array([-.60, .39, .00])
MOUNT_YAW_DEG = -38
TCP_SITE = "transfer_tcp"
LEMON_FLEX = "soft_lemon"
SOFT_RADIUS = .001
SOFT_MASS_KG = .055
SOFT_POISSON = .25
SOFT_DAMPING_S = .002
SOFT_CELLS = (2, 2, 2)


def descendants(model, root):
    bodies = {root}
    for child in range(root + 1, model.nbody):
        if model.body_parentid[child] in bodies:
            bodies.add(child)
    return bodies


def robot_geoms(model, body):
    return np.flatnonzero(np.isin(model.geom_bodyid, list(descendants(model, body))))


def jaw_geoms(model, body):
    geoms = robot_geoms(model, body)
    collision = (model.geom_contype[geoms] != 0) | (model.geom_conaffinity[geoms] != 0)
    return geoms[collision]


def calibrate_tcp(arm, robot, grasp_width):
    """Align the policy TCP to the native contact pads near the lemon's width."""
    model = arm.compile()
    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, model.key(robot.home).id)
    model.opt.gravity[:] = 0
    pads = []
    for name in robot.jaws:
        geoms = jaw_geoms(model, model.body(name).id)
        if not len(geoms):
            raise ValueError(f"Missing collision geometry for {robot.xml} jaws")
        selected = geoms[model.geom_type[geoms] != int(mujoco.mjtGeom.mjGEOM_MESH)]
        pads.append(selected if len(selected) else geoms)
    actuator = model.actuator(robot.grip).id
    data.ctrl[actuator] = robot.opening[0]
    for _ in range(round(.5 / model.opt.timestep)):
        mujoco.mj_step(model, data)
    data.ctrl[actuator] = robot.opening[-1]
    forward = np.asarray(robot.forward, dtype=float)
    best = None
    for _ in range(round(.65 / model.opt.timestep)):
        mujoco.mj_step(model, data)
        wrist = data.body(robot.wrist)
        rotation = wrist.xmat.reshape(3, 3)
        left, right = [(data.geom_xpos[ids].mean(axis=0) - wrist.xpos) @ rotation for ids in pads]
        lateral = right - left
        lateral -= forward * (lateral @ forward)
        width = np.linalg.norm(lateral)
        if width < .001:
            continue
        thickness = sum(np.median(model.geom_size[ids, :2].min(axis=1)) for ids in pads)
        error = abs(width - thickness - grasp_width)
        if best is None or error < best[0]:
            best = error, (left + right) / 2, lateral / width
    if best is None:
        raise ValueError(f"Could not calibrate the native jaws for {robot.xml}")
    _, pinch, lateral = best
    rotation = np.column_stack((lateral, forward, np.cross(lateral, forward)))
    return pinch - rotation @ [0, 0, .013], rotation


def add_soft_lemon(world, lemon, scene, young):
    radii = np.asarray(scene["lemon"]["radii_m"])
    profiles = lemon_vertices(6, 12, scene["lemon"]["profile_power"])
    points = np.vstack((profiles * (radii - SOFT_RADIUS), [0, 0, 0]))
    triangles = ConvexHull(points[:-1]).simplices
    tetrahedra = np.column_stack((np.full(len(triangles), len(points)-1), triangles))
    volumes = np.linalg.det(points[tetrahedra[:, 1:]] - points[tetrahedra[:, :1]])
    reverse = volumes < 0
    tetrahedra[reverse, 2:] = tetrahedra[reverse, 2:][:, ::-1]
    if np.any(np.abs(volumes) < 1e-10):
        raise ValueError("Invalid tetrahedral lemon mesh")
    uv = np.column_stack((
        np.mod(np.arctan2(profiles[:, 2], profiles[:, 1]), 2*np.pi) / (2*np.pi),
        .5 + np.arcsin(profiles[:, 0]) / np.pi,
    ))
    flex = ET.SubElement(
        world, "flexcomp", name=LEMON_FLEX, type="direct", dim="3",
        dof="trilinear", cellcount=" ".join(map(str, SOFT_CELLS)),
        point=numbers(points.ravel()), element=" ".join(map(str, tetrahedra.ravel())),
        radius=str(SOFT_RADIUS), mass=str(SOFT_MASS_KG),
        pos=lemon.get("pos"), quat=lemon.get("quat"),
        material="fruit_surface", texcoord=numbers(np.vstack((uv, [.5, .5])).ravel()),
        rgba=".86 .72 .15 1", group="2",
    )
    ET.SubElement(flex, "contact", condim="6", friction=".8 .007 .0012",
                  selfcollide="none", solref=".01 1")
    ET.SubElement(flex, "elasticity", young=str(young), poisson=str(SOFT_POISSON),
                  damping=str(SOFT_DAMPING_S))


def build_model(folder, scene, menagerie, name, young):
    robot = ROBOTS[name]
    scene_xml = ET.parse(folder / "scene.xml")
    options = scene_xml.find("option")
    options.set("timestep", ".001")
    options.set("integrator", "discrete")
    scene_xml.find("visual/quality").set("offsamples", "0")
    compiler = scene_xml.find("compiler")
    for attribute in ("meshdir", "texturedir"):
        compiler.set(attribute, str((folder / "assets").resolve()))
    world = scene_xml.find("worldbody")
    world.remove(world.find("body[@name='gripper']"))
    for tag in ("contact", "equality", "actuator"):
        scene_xml.getroot().remove(scene_xml.find(tag))
    if young is not None:
        lemon = world.find("body[@name='lemon_body']")
        world.remove(lemon)
        add_soft_lemon(world, lemon, scene, young)

    environment = mujoco.MjSpec.from_string(ET.tostring(scene_xml.getroot(), encoding="unicode"))
    arm = mujoco.MjSpec.from_file(str(menagerie / robot.xml))
    if robot.grip == "grip_fingers_actuator":
        gripper = mujoco.MjSpec.from_file(str(menagerie / "robotiq_2f85/2f85.xml"))
        arm.attach(gripper, prefix="grip_", site=arm.site("attachment_site"))
    tcp_position, tcp_rotation = calibrate_tcp(arm, robot, scene["lemon"]["full_size_m"][1])
    base_rotation = Rotation.from_euler("z", MOUNT_YAW_DEG, degrees=True)
    mount_position = TABLE_MOUNT - base_rotation.apply(arm.body(robot.base).pos)
    frame = environment.worldbody.add_frame(pos=mount_position, quat=quat(base_rotation.as_matrix()))
    environment.attach(arm, prefix=PREFIX, frame=frame)

    environment.body(PREFIX + robot.wrist).add_site(
        name=TCP_SITE, pos=tcp_position, quat=quat(tcp_rotation),
        size=[.003, .003, .003], group=5, rgba=[0, 0, 0, 0],
    )
    return environment.compile()
