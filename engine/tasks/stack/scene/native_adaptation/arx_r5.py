"""Build MuJoCo actuation and finger contacts around ARX's published R5a model."""

import argparse
from pathlib import Path
from xml.etree import ElementTree as ET

import mujoco
import numpy as np

from transport import digest, json_write


ARM_JOINTS = tuple(f"joint{i}" for i in range(1, 7))
PAD_NAMES = ("link7", "link8")
URDF_COMMIT = "a45e8dbb4b1844ae7aef62d16182e5f1724da6d3"
URDF_REPOSITORY = "https://github.com/ARXroboticsX/ARX_Model"
SERVO_GAINS = (300, 430, 380, 230, 160, 100)
SERVO_DAMPING = (24, 32, 28, 18, 13, 10)
# Primitives follow the structural cores of the CAD links. The rotating interfaces
# overlap in the CAD hulls and need clearance from adjacent collision geometries.
COLLISION_SPANS = {
    "link1": ((.004, 0, .016), (.011, 0, .043), .026),
    "link2": ((-.028, 0, 0), (-.238, 0, 0), .025),
    "link3": ((.030, 0, -.003), (.218, 0, -.052), .025),
    "link4": ((.018, 0, -.015), (.061, 0, -.066), .022),
    "link5": ((0, 0, .017), (.018, 0, .065), .023),
    "link6": ((.016, 0, 0), (.063, 0, 0), .025),
}


def register(assets):
    from embodiment_scene import ROBOTS, Robot

    if not (assets / "arx_r5.xml").is_file():
        raise FileNotFoundError(assets / "arx_r5.xml")
    ROBOTS["arx_r5"] = Robot("arx_r5.xml", "base_link", "link6", (1, 0, 0),
                            PAD_NAMES, ARM_JOINTS, "gripper", (.044, 0.), impratio=10.)


def numbers(values):
    return " ".join(str(float(value)) for value in values)


def fingertip_box(path):
    triangle = np.dtype([("normal", "<f4", (3,)), ("points", "<f4", (3, 3)), ("flags", "<u2")])
    points = np.fromfile(path, dtype=triangle, offset=84)["points"].reshape(-1, 3)
    thin_finger = points[points[:, 0] > .025]
    assert len(thin_finger) and thin_finger[:, 0].min() > .032
    lo, hi = (getattr(thin_finger, op)(axis=0).astype(float) for op in ("min", "max"))
    return (lo + hi) / 2, (hi - lo) / 2


def make_robot(path):
    source = path / "R5a"
    urdf = source / "urdf/R5a.urdf"
    links = ET.parse(urdf).getroot()
    assert links.get("name", "").lower() == "r5a"
    model = ET.Element("mujoco", model="arx_r5a")
    ET.SubElement(model, "compiler", angle="radian", meshdir="R5a/meshes", balanceinertia="true")
    ET.SubElement(model, "option", timestep=".001", integrator="implicit", impratio="10")
    assets = ET.SubElement(model, "asset")
    defaults = ET.SubElement(model, "default")
    ET.SubElement(defaults, "geom", rgba=".16 .18 .21 1", friction="1.25 .008 .0002")
    ET.SubElement(defaults, "joint", limited="true", damping="1.3", armature=".025")
    world = ET.SubElement(model, "worldbody")
    contact = ET.SubElement(model, "contact")
    bodies = {}
    bounds = {}
    for joint in links.findall("joint"):
        name = joint.get("name")
        origin = joint.find("origin")
        raw_limit = joint.find("limit")
        parent, child = (joint.find(role).get("link") for role in ("parent", "child"))
        if parent not in bodies:
            assert parent == "base_link"
            bodies[parent] = ET.SubElement(world, "body", name=parent)
        segment = ET.SubElement(bodies[parent], "body", name=child, pos=origin.get("xyz"), euler=origin.get("rpy"))
        joint_type = "hinge" if name in ARM_JOINTS else "slide"
        # The CAD uses ±10 rad for all rotary axes. Use one revolution around zero in simulation.
        limits = (-np.pi, np.pi) if joint_type == "hinge" else tuple(float(raw_limit.get(k)) for k in ("lower", "upper"))
        bounds[name] = limits
        ET.SubElement(segment, "joint", name=name, type=joint_type, axis=joint.find("axis").get("xyz"),
                      range=numbers(limits), damping="1.3" if joint_type == "hinge" else "1.8",
                      armature=".025" if joint_type == "hinge" else ".004")
        ET.SubElement(contact, "exclude", body1=parent, body2=child)
        bodies[child] = segment

    for link in links.findall("link"):
        name = link.get("name")
        body = bodies[name]
        inertial = link.find("inertial")
        loc = inertial.find("origin")
        assert all(float(v) == 0 for v in loc.get("rpy").split())
        inertia = inertial.find("inertia")
        ET.SubElement(body, "inertial", pos=loc.get("xyz"), mass=inertial.find("mass").get("value"),
                      fullinertia=" ".join(inertia.get(k) for k in ("ixx", "iyy", "izz", "ixy", "ixz", "iyz")))
        mesh = Path(link.find("visual/geometry/mesh").get("filename")).name
        assert mesh == name + ".STL"
        ET.SubElement(assets, "mesh", name=name, file=mesh)
        rgba = ".27 .30 .33 1" if name in ("link2", "link3", "link6") else ".16 .18 .21 1"
        ET.SubElement(body, "geom", name=f"{name}_visual", type="mesh", mesh=name,
                      contype="0", conaffinity="0", rgba=rgba)
        if name in PAD_NAMES:
            center, half = fingertip_box(source / "meshes" / mesh)
            ET.SubElement(body, "geom", name=f"{name}_pad", type="box", pos=numbers(center),
                          size=numbers(half), rgba="0 0 0 0", friction="1.35 .008 .0002")
        elif name == "base_link":
            ET.SubElement(body, "geom", name="base_collider", type="cylinder", pos="0 0 .031",
                          size=".030 .031", rgba="0 0 0 0")
        else:
            start, end, radius = COLLISION_SPANS[name]
            ET.SubElement(body, "geom", name=f"{name}_collider", type="capsule",
                          fromto=numbers(start + end), size=numbers([radius]), rgba="0 0 0 0")
            if name == "link6":
                ET.SubElement(body, "geom", name="gripper_rail", type="box", pos=".066 0 0",
                              size=".012 .077 .017", rgba="0 0 0 0")
    ET.SubElement(contact, "exclude", body1="link7", body2="link8")

    equality = ET.SubElement(model, "equality")
    ET.SubElement(equality, "joint", joint1="joint8", joint2="joint7", polycoef="0 1 0 0 0",
                  solref=".006 1")
    actuators = ET.SubElement(model, "actuator")
    for name, gain, damping in zip(ARM_JOINTS, SERVO_GAINS, SERVO_DAMPING, strict=True):
        ET.SubElement(actuators, "position", name=name, joint=name, kp=str(gain), kv=str(damping),
                      ctrlrange=numbers(bounds[name]), forcerange="-100 100")
    ET.SubElement(actuators, "position", name="gripper", joint="joint7", kp="1000", kv="12",
                  ctrlrange="0 .044", forcerange="-45 45")
    keyframe = ET.SubElement(model, "keyframe")
    home = [0, -.65, 1.05, -.50, 0, 0, .044]
    ET.SubElement(keyframe, "key", name="home", qpos=numbers(home + [.044]), ctrl=numbers(home))
    ET.indent(model)
    binary_input = path / "arx_r5.xml"
    ET.ElementTree(model).write(binary_input, encoding="unicode")
    compiled = mujoco.MjModel.from_xml_path(str(binary_input))
    assert (compiled.nq, compiled.nu, compiled.neq) == (8, 7, 1)
    receipt = dict(
        source=URDF_REPOSITORY + "/tree/" + URDF_COMMIT + "/R5/R5a",
        commit=URDF_COMMIT, urdf_sha256=digest(urdf),
        mesh_sha256={f.name: digest(f) for f in sorted((source / "meshes").glob("*.STL"))},
        simulation_mjcf_sha256=digest(binary_input),
        native_kinematic_links=9, rotary_axes=6, fingers=2,
        simulation_position_controller=True, symmetric_prismatic_fingers=True,
        collision_geometry="CAD-aligned capsules for the links, a cylinder for the base, and boxes for the gripper",
        fingertip_boxes="Axis-aligned contact rectangles fitted to the forward portion of the official finger meshes",
        simulated_joint_bounds_rad=numbers((-np.pi, np.pi)),
    )
    json_write(path / "model_provenance.json", receipt)
    print(receipt, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("assets", type=Path)
    make_robot(parser.parse_args().assets)
