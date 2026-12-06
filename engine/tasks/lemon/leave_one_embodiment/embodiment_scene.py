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
    impratio: float = 1.
    pinch_frames: tuple = ()
    mount_xyz: tuple | None = None
    mount_yaw_deg: float | None = None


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
        "left/gripper", (.037, .002), "neutral_pose", impratio=10.,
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
        "grip_fingers_actuator", (0, 255), impratio=10.,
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
CONTACT_SOLREF = (.004, 1.)
CONTACT_SOLIMP = (.96, .99, .001, .5, 2.)
TABLE_CLEARANCE_M = .003
# Median of the 49 training recordings, in the policy TCP coordinates.
LEMON_OFFSET_TCP_M = (-.002073, .000832, .012970)
XARM_GRIP_TORQUE_LIMIT_NM = 2.5
OPEN_JAW_KEY = "transfer_jaws_open"
GRASP_JAW_KEY = "transfer_jaws_at_nominal_width"


def mount_pose(robot):
    position = TABLE_MOUNT if robot.mount_xyz is None else np.asarray(robot.mount_xyz)
    yaw = MOUNT_YAW_DEG if robot.mount_yaw_deg is None else robot.mount_yaw_deg
    return position, yaw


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


def inward_surfaces(model, data, geom_ids, wrist, direction):
    centers = (data.geom_xpos[geom_ids] - wrist.xpos) @ wrist.xmat.reshape(3, 3)
    sizes = model.geom_size[geom_ids]
    primitive = model.geom_type[geom_ids]
    inward_world = wrist.xmat.reshape(3, 3) @ direction
    local_direction = np.abs(data.geom_xmat[geom_ids].reshape(-1, 3, 3).transpose(0, 2, 1) @ inward_world)
    extents = np.where(primitive == mujoco.mjtGeom.mjGEOM_SPHERE, sizes[:, 0],
                       (sizes * local_direction).sum(axis=1))
    return np.median(centers + extents[:, None] * direction, axis=0)


def calibrate_tcp(arm, robot, grasp_width):
    """Align the policy TCP to the native contact pads near the lemon's width."""
    model = arm.compile()
    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, model.key(robot.home).id)
    model.opt.gravity[:] = 0
    pinch_ids = [model.body(name).id for name in robot.pinch_frames]
    pads = []
    if not pinch_ids:
        for name in robot.jaws:
            geoms = jaw_geoms(model, model.body(name).id)
            selected = geoms[np.isin(model.geom_type[geoms], (mujoco.mjtGeom.mjGEOM_BOX, mujoco.mjtGeom.mjGEOM_SPHERE))]
            if not len(selected):
                raise ValueError(f"Missing collision pad primitives for {robot.xml} jaws")
            pads.append(selected)
    actuator = model.actuator(robot.grip).id
    data.ctrl[actuator] = robot.opening[0]
    for _ in range(round(.5 / model.opt.timestep)):
        mujoco.mj_step(model, data)
    open_state = data.qpos.copy()
    data.ctrl[actuator] = robot.opening[-1]
    forward = np.asarray(robot.forward, dtype=float)
    best = None
    for _ in range(round(.65 / model.opt.timestep)):
        mujoco.mj_step(model, data)
        wrist = data.body(robot.wrist)
        rotation = wrist.xmat.reshape(3, 3)
        if pinch_ids:
            left, right = (data.xpos[pinch_ids] - wrist.xpos) @ rotation
        else:
            left, right = [(data.geom_xpos[ids].mean(axis=0) - wrist.xpos) @ rotation for ids in pads]
        lateral = right - left
        lateral -= forward * (lateral @ forward)
        width = np.linalg.norm(lateral)
        if width < .001:
            continue
        lateral /= width
        if pinch_ids:
            left_surface, right_surface = left, right
        else:
            left_surface = inward_surfaces(model, data, pads[0], wrist, lateral)
            right_surface = inward_surfaces(model, data, pads[1], wrist, -lateral)
        gap = (right_surface - left_surface) @ lateral
        error = abs(gap - grasp_width)
        if best is None or error < best[0]:
            best = error, (left_surface + right_surface) / 2, lateral, data.qpos.copy()
    if best is None:
        raise ValueError(f"Could not calibrate the native jaws for {robot.xml}")
    _, pinch, lateral, grasp_state = best
    rotation = np.column_stack((lateral, forward, np.cross(lateral, forward)))
    return pinch - rotation @ LEMON_OFFSET_TCP_M, rotation, open_state, grasp_state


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
    # Let the contacted surface specify normal compliance. Friction retains
    # MuJoCo's usual priority and per-component mixing rules.
    ET.SubElement(flex, "contact", condim="6", friction=".8 .007 .0012",
                  selfcollide="none", solref=".01 1", solmix="0")
    ET.SubElement(flex, "elasticity", young=str(young), poisson=str(SOFT_POISSON),
                  damping=str(SOFT_DAMPING_S))


def build_model(folder, scene, menagerie, name, young):
    robot = ROBOTS[name]
    scene_xml = ET.parse(folder / "scene.xml")
    options = scene_xml.find("option")
    options.set("timestep", ".001")
    options.set("integrator", "discrete")
    options.set("impratio", str(robot.impratio))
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
    if name == "xarm7":
        # The inherited arm-joint Coulomb loss prevents a realistic motor limit
        # from moving this six-joint linkage. Keep its specified springs and damping.
        for joint in arm.joints:
            if joint.name.startswith(("left_", "right_")):
                joint.frictionloss = 0.
    if robot.grip == "grip_fingers_actuator":
        gripper = mujoco.MjSpec.from_file(str(menagerie / "robotiq_2f85/2f85.xml"))
        arm.attach(gripper, prefix="grip_", site=arm.site("attachment_site"))
    tcp_position, tcp_rotation, jaw_open, jaw_grasp = calibrate_tcp(arm, robot, scene["lemon"]["full_size_m"][1])
    arm.add_key(name=OPEN_JAW_KEY, qpos=jaw_open)
    arm.add_key(name=GRASP_JAW_KEY, qpos=jaw_grasp)
    if name == "xarm7":
        arm.actuator(robot.grip).forcerange = [-XARM_GRIP_TORQUE_LIMIT_NM, XARM_GRIP_TORQUE_LIMIT_NM]
    base_position, yaw = mount_pose(robot)
    base_rotation = Rotation.from_euler("z", yaw, degrees=True)
    mount_position = base_position - base_rotation.apply(arm.body(robot.base).pos)
    frame = environment.worldbody.add_frame(pos=mount_position, quat=quat(base_rotation.as_matrix()))
    environment.attach(arm, prefix=PREFIX, frame=frame)

    environment.body(PREFIX + robot.wrist).add_site(
        name=TCP_SITE, pos=tcp_position, quat=quat(tcp_rotation),
        size=[.003, .003, .003], group=5, rgba=[0, 0, 0, 0],
    )
    model = environment.compile()
    physical_surfaces = [model.geom("support").id]
    for name in robot.jaws:
        physical_surfaces.extend(jaw_geoms(model, model.body(PREFIX + name).id))
    model.geom_solref[physical_surfaces] = CONTACT_SOLREF
    model.geom_solimp[physical_surfaces] = CONTACT_SOLIMP
    if young is None:
        model.geom_solmix[model.geom("fruit").id] = 0.
    else:
        # Preserve the original 10/20 ms mixed flex–rim contact at the shared starts.
        rims = [i for i in range(model.ngeom) if model.geom(i).name.startswith("rim_")]
        model.geom_solref[rims] = (.015, 1.)
    return model
