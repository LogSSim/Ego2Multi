"""MuJoCo assets and calibrated cameras for the 1112 tabletop recording."""
from xml.etree import ElementTree as ET

import numpy as np
from scipy.spatial.transform import Rotation


def numbers(values):
    return " ".join(f"{x:.10g}" for x in np.asarray(values).ravel())


def element(parent, tag, **attrs):
    return ET.SubElement(parent, tag, {
        k: v if isinstance(v, str) else numbers(v) for k, v in attrs.items()
    })


def quat(rotation):
    return Rotation.from_matrix(rotation).as_quat()[[3, 0, 1, 2]]


def yaw_rotation(yaw):
    c, s = np.cos(yaw), np.sin(yaw)
    return np.array([[c,-s,0.], [s,c,0.], [0.,0.,1.]])


def pose(xyz, yaw=0.):
    t = np.eye(4)
    t[:3, :3], t[:3, 3] = yaw_rotation(yaw), xyz
    return t


def camera_gl(t_world_cv):
    return t_world_cv[:3, 3], quat(t_world_cv[:3, :3] @ np.diag([1, -1, -1]))


def look_at(eye, target):
    forward = np.subtract(target, eye)
    forward /= np.linalg.norm(forward)
    right = np.cross(forward, [0., 0., 1.])
    right /= np.linalg.norm(right)
    transform = np.eye(4)
    transform[:3, :3] = np.column_stack((right, np.cross(forward, right), forward))
    transform[:3, 3] = eye
    return transform


def camera_xml(parent, name, t_world_cv, k, size):
    pos, orientation = camera_gl(t_world_cv)
    width, height = size
    element(parent, "camera", name=name, pos=pos, quat=orientation, resolution=size,
            sensorsize=[width * .001, height * .001], focalpixel=[k[0, 0], k[1, 1]],
            principalpixel=[(width - 1) / 2 - k[0, 2], (height - 1) / 2 - k[1, 2]])


def lemon_vertices(nlat, nlon, power):
    # Axial profiles of a solid of revolution; the poles are single vertices.
    t = np.linspace(-np.pi / 2, np.pi / 2, nlat + 1)[1:-1]
    alpha = np.arange(nlon) * 2 * np.pi / nlon
    radius = np.cos(t) ** (2 * power)
    rings = np.stack(np.broadcast_arrays(np.sin(t)[:, None], radius[:, None] * np.cos(alpha),
                                         radius[:, None] * np.sin(alpha)), axis=-1)
    return np.vstack(([-1, 0, 0], rings.reshape(-1, 3), [1, 0, 0]))


def save_obj(path, vertices, faces, uvs=None):
    with path.open("w") as out:
        out.writelines(f"v {numbers(v)}\n" for v in vertices)
        if uvs is not None:
            out.writelines(f"vt {numbers(uv)}\n" for uv in uvs)
        for face in faces:
            indices = [f"{i+1}/{i+1}" if uvs is not None else str(i+1) for i in face]
            out.write("f " + " ".join(indices) + "\n")


def fruit_mesh(path, radii, power, nlat=36, nlon=72):
    vertices = lemon_vertices(nlat, nlon, power) * radii
    faces = []
    for i in range(nlon):
        j = (i + 1) % nlon
        faces.append([0, j + 1, i + 1])
        for k in range(nlat - 2):
            a = 1 + k * nlon
            faces.extend([[a+i, a+j, a+nlon+j], [a+i, a+nlon+j, a+nlon+i]])
        a = 1 + (nlat - 2) * nlon
        faces.append([a+i, a+j, len(vertices)-1])
    # Separate UV indices let the cylindrical seam wrap without stretching
    # the photograph across the entire lemon on the last strip.
    with path.open("w") as out:
        out.writelines(f"v {numbers(v)}\n" for v in vertices)
        for lat in range(nlat+1):
            for lon in range(nlon+1):
                out.write(f"vt {lon/nlon:.8f} {lat/nlat:.8f}\n")
        for face in faces:
            coords = []
            for vertex in face:
                if vertex == 0:
                    coords.append([0, None])
                elif vertex == len(vertices)-1:
                    coords.append([nlat, None])
                else:
                    row, col = divmod(vertex-1, nlon)
                    coords.append([row+1, col])
            cols = [col for _, col in coords if col is not None]
            seam = max(cols)-min(cols) > 1
            indices = []
            for vertex, (row, col) in zip(face, coords):
                if col is None:
                    col = max(cols)
                elif seam and col == 0:
                    col = nlon
                indices.append(f"{vertex+1}/{row*(nlon+1)+col+1}")
            out.write("f " + " ".join(indices) + "\n")


def hoop_mesh(path, centerline, radius):
    tangents = np.roll(centerline, -1, axis=0) - np.roll(centerline, 1, axis=0)
    outward = np.column_stack((tangents[:, 1], -tangents[:, 0], np.zeros(len(centerline))))
    outward /= np.linalg.norm(outward, axis=1, keepdims=True)
    angles = np.arange(12) * 2*np.pi/12
    vertices = (centerline[:, None, :] + radius * (outward[:, None, :] * np.cos(angles)[None, :, None]
                + np.array([0., 0., 1.]) * np.sin(angles)[None, :, None])).reshape(-1, 3)
    faces = []
    for i in range(len(centerline)):
        j = (i+1) % len(centerline)
        for k in range(12):
            l = (k+1) % 12
            faces.extend([[i*12+k, j*12+k, j*12+l], [i*12+k, j*12+l, i*12+l]])
    save_obj(path, vertices, faces)


def desk_mesh(path, bounds):
    xmin, xmax, ymin, ymax = bounds
    xy = np.array([[xmin, ymin], [xmax, ymin], [xmax, ymax], [xmin, ymax]])
    vertices = np.vstack([np.column_stack((xy, [z]*4)) for z in (0., -.0008)])
    faces = [[0, 1, 2], [0, 2, 3], [6, 5, 4], [7, 6, 4]]
    for i in range(4):
        j = (i+1) % 4
        faces.extend([[i, i+4, j+4], [i, j+4, j]])
    uv = np.tile([[1, 0], [1, 1], [0, 1], [0, 0]], (2, 1))
    save_obj(path, vertices, faces, uv)


def create_scene(out, scene, replay):
    assets = out / "assets"
    ring = np.asarray(scene["ring"]["centerline_m"])
    tube = scene["ring"]["tube_radius_m"]
    radii = np.asarray(scene["lemon"]["radii_m"])
    bounds = np.asarray(scene["table"]["bounds_xy_m"])
    fruit_mesh(assets/"lemon.obj", radii, scene["lemon"]["profile_power"])
    hoop_mesh(assets/"ring.obj", ring, tube)
    desk_mesh(assets/"desk.obj", bounds)
    root = ET.Element("mujoco", model="HumanEgo 1112 tabletop")
    element(root, "compiler", angle="radian", meshdir="assets", texturedir="assets")
    element(root, "option", timestep=".002", gravity="0 0 -9.81", integrator="implicitfast",
            cone="elliptic")
    element(root, "statistic", center="-.22 .20 .06", extent="1.30")
    visual = element(root, "visual")
    element(visual, "global", offwidth="1280", offheight="720", azimuth="155", elevation="-38")
    element(visual, "quality", shadowsize="1536", offsamples="2")
    element(visual, "map", znear=".008", zfar="8")
    element(visual, "headlight", active="1", ambient=".36 .36 .36", diffuse=".14 .14 .14",
            specular=".01 .01 .01")
    asset = element(root, "asset")
    element(asset, "texture", type="skybox", builtin="gradient", rgb1=".73 .76 .79",
            rgb2=".57 .60 .64", width="128", height="768")
    element(asset, "texture", type="2d", name="observed_table", file="desk.png")
    element(asset, "material", name="table_surface", texture="observed_table",
            texuniform="false", specular="0", shininess="0")
    element(asset, "material", name="matte", specular=".035", shininess=".12")
    element(asset, "texture", type="2d", name="observed_lemon", file="lemon.png")
    element(asset, "material", name="fruit_surface", texture="observed_lemon",
            specular=".025", shininess=".12")
    for name in ["desk", "lemon", "ring"]:
        element(asset, "mesh", name=name, file=name+".obj")
    world = element(root, "worldbody")
    element(world, "light", name="softbox", pos="-.45 -.2 1.9", dir=".18 .13 -1",
            directional="true", diffuse=".43 .43 .43", ambient=".02 .02 .02",
            specular=".04 .04 .04", castshadow="true")
    element(world, "light", name="fill", pos="0 .8 1.2", dir="0 -.35 -1", directional="true",
            diffuse=".16 .16 .16", ambient=".04 .04 .04", specular="0 0 0", castshadow="false")
    element(world, "geom", name="background_floor", type="plane", pos="0 0 -.74", size="0 0 .1",
            rgba=".55 .56 .58 1", contype="0", conaffinity="0")
    xmin, xmax, ymin, ymax = bounds
    element(world, "geom", name="support", type="box", pos=[(xmin+xmax)/2, (ymin+ymax)/2, -.016],
            size=[(xmax-xmin)/2, (ymax-ymin)/2, .016], friction=".72 .008 .0002",
            rgba=".40 .41 .42 1")
    element(world, "geom", name="desk_color", type="mesh", mesh="desk", material="table_surface",
            pos="0 0 .00015", contype="0", conaffinity="0")
    element(world, "geom", name="blue_ring", type="mesh", mesh="ring",
            material="matte", rgba=[*scene["ring"]["rgb"], 1], contype="0", conaffinity="0")
    for i, (a, b) in enumerate(zip(ring, np.roll(ring, -1, axis=0))):
        element(world, "geom", name=f"rim_{i:02}", type="capsule", fromto=[*a, *b],
                size=tube, rgba="0 0 0 0", group="3", friction=".65 .008 .0002")
    for name, transform in (("head", replay["T_marker_head"][0]), ("side", np.array(scene["side"]["T_marker_camera"]))):
        camera_xml(world, name, transform, np.array(scene["camera"]["K"]), scene["camera"]["size"])
    fruit = element(world, "body", name="lemon_body", pos=replay["lemon_xyz"][0],
                    quat=quat(Rotation.from_euler("z", replay["lemon_yaw"][0]).as_matrix()))
    element(fruit, "freejoint", name="lemon_free")
    element(fruit, "geom", name="fruit", type="mesh", mesh="lemon", mass=".055",
            material="fruit_surface", friction=".8 .007 .0012", condim="6")
    # +X opens the jaws, +Y points from palm to tips in the recorded grasp frame.
    element(world, "body", name="gripper_target", mocap="true", pos="0 0 1.6")
    hand = element(world, "body", name="gripper", pos="0 0 1.6")
    element(hand, "freejoint", name="gripper_free")
    element(hand, "geom", name="palm", type="box", pos="0 -.071 0", size=".054 .014 .017",
            rgba=".21 .24 .27 1")
    element(hand, "geom", name="wrist", type="box", pos="0 -.101 0", size=".023 .018 .022",
            rgba=".67 .69 .71 1")
    contact = element(root, "contact")
    equality = element(root, "equality")
    element(equality, "weld", body1="gripper_target", body2="gripper", solref=".012 1")
    actuators = element(root, "actuator")
    for name, sign in (("left", -1), ("right", 1)):
        jaw = element(hand, "body", name=name+"_jaw", pos=[sign*.047, 0, 0])
        # The sliding fingers enter their guide in the same gripper assembly.
        element(contact, "exclude", body1="gripper", body2=name+"_jaw")
        element(jaw, "joint", name=name+"_slide", type="slide", axis=[sign, 0, 0],
                range="-.040 0", damping="2")
        element(jaw, "geom", name=name+"_finger", type="box", pos="0 -.030 0",
                size=".0045 .034 .010", mass=".035", friction=".95 .008 .0002",
                condim="4", rgba=".26 .30 .32 1")
        element(actuators, "position", name=name+"_drive", joint=name+"_slide", kp="550",
                ctrlrange="-.040 0", forcerange="-22 22")
    ET.indent(root)
    ET.ElementTree(root).write(out/"scene.xml", encoding="utf-8", xml_declaration=True)
