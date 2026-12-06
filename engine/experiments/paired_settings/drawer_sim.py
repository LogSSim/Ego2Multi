"""MuJoCo reconstruction and contact-based qualification for drawer closure."""

import argparse
import json
from pathlib import Path
from xml.etree import ElementTree as ET

import cv2
import mujoco
import numpy as np
from scipy.spatial.transform import Rotation, Slerp

from measure import load_json, write_json
from model import camera_xml, element, quat


FPS = 15
CLOSED_LIMIT_M = .005
STABLE_SECONDS = .50
MIN_CONTACT_FORCE_N = .20
HALF_PANEL = .004
KNOB_RADIUS = .011


def box(body, name, position, size, color, **kwargs):
    return element(body, "geom", name=name, type="box", pos=position, size=size,
                   rgba=color, **kwargs)


def frame_from_measurement(scene):
    result = np.eye(4)
    result[:3, :3] = Rotation.from_euler("z", scene["yaw_rad"]).as_matrix()
    result[:2, 3] = scene["center_xy_m"]
    return result


def transform(matrix, position):
    return np.asarray(position) @ matrix[:3, :3].T + matrix[:3, 3]


def add_cabinet(world, scene, cabinet_transform):
    depth, width, height = (scene[f"cabinet_{name}_m"] for name in ("depth", "width", "height"))
    face = -depth/2
    handle_y = scene["handle_offset_y_m"]
    handle_z = scene["handle_height_m"]
    standoff = scene["handle_standoff_m"]
    cabinet = element(world, "body", name="cabinet", pos=cabinet_transform[:3, 3],
                      quat=quat(cabinet_transform[:3, :3]))
    sky = (.36, .62, .74, 1)
    side_blue = (.48, .58, .64, 1)
    beige = (.73, .75, .61, 1)
    knob = (.30, .47, .76, 1)
    box(cabinet, "blue_top", [0, 0, height-.0035], [depth/2, width/2, .0035], sky)
    box(cabinet, "blue_back", [depth/2-.003, 0, height/2-.007],
        [.003, width/2, height/2-.007], side_blue)
    box(cabinet, "blue_base", [0, 0, .003], [depth/2, width/2, .003], side_blue)
    for side in (-1, 1):
        box(cabinet, f"blue_side_{side}", [0, side*(width/2-.003), height/2-.0035],
            [depth/2, .003, height/2-.0035], side_blue)
    active_low = min(height*2/3, handle_z-.017)
    active_high = height - .008
    gap = .003
    # Distinct surfaces and knobs on the two stationary lower compartments.
    for i, (low, high) in enumerate(zip((.007, active_low/2), (active_low/2, active_low), strict=True)):
        mid = (low+high)/2
        box(cabinet, f"fixed_panel_{i}", [face+HALF_PANEL, 0, mid],
            [HALF_PANEL, width/2-.006, (high-low-gap)/2], beige)
        element(cabinet, "geom", name=f"lower_knob_{i}", type="sphere", size=KNOB_RADIUS*.83,
                pos=[face-standoff, handle_y, mid], rgba=knob)

    tray = element(cabinet, "body", name="upper_drawer")
    element(tray, "joint", name="drawer_slide", type="slide", axis="-1 0 0",
            range=[0, max(.125, scene["recorded_travel_m"]+.034)], damping="3.5",
            frictionloss=".70", solreflimit=".003 1", solimplimit=".96 .995 .0004")
    room = width/2-.007
    box(tray, "drawer_panel", [face+HALF_PANEL, 0, (active_low+active_high)/2],
        [HALF_PANEL, room, (active_high-active_low)/2], beige, mass=".09")
    box(tray, "drawer_floor", [face+depth*.39, 0, active_low+.003],
        [depth*.36, room-.001, .0025], beige, mass=".060")
    for side in (-1, 1):
        box(tray, f"drawer_wall_{side}", [face+depth*.39, side*(room-.003), active_low+.010],
            [depth*.36, .0025, .009], beige, mass=".014")
    box(tray, "drawer_back", [face+depth*.75, 0, active_low+.010],
        [.003, room-.004, .009], beige, mass=".018")
    element(tray, "geom", name="drawer_knob", type="sphere", pos=[face-standoff, handle_y, handle_z],
            size=KNOB_RADIUS, rgba=knob, mass=".012", friction=".48 .006 .0002", condim="4")


def add_markers(assets, world, scene, folder, board_transform=None):
    dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36h11)
    for mark, matrix in enumerate((np.eye(4), np.asarray(scene["T_primary_backup"]))):
        if board_transform is not None:
            matrix = board_transform @ matrix
        tag = cv2.aruco.generateImageMarker(dictionary, mark, 128)
        texture = folder / f"tag_{mark}.png"
        if not texture.is_file():
            cv2.imwrite(str(texture), tag)
        element(assets, "texture", name=f"tag_{mark}", type="2d", file=str(texture.resolve()))
        element(assets, "material", name=f"tag_{mark}", texture=f"tag_{mark}", reflectance="0",
                shininess="0", specular="0")
        element(world, "geom", name=f"tag_{mark}", type="plane",
                pos=[*matrix[:2, 3], .0006], size=".05 .05 .001", material=f"tag_{mark}",
                quat=quat(Rotation.from_euler("z", np.arctan2(matrix[1, 0], matrix[0, 0])).as_matrix()),
                contype="0", conaffinity="0")


def add_gripper(root, world):
    # The Lemon virtual gripper has a free body welded to a Cartesian target.
    element(world, "body", name="gripper_target", mocap="true", pos="0 0 1.6")
    hand = element(world, "body", name="gripper", pos="0 0 1.6")
    element(hand, "freejoint", name="gripper_free")
    box(hand, "palm", [0, -.071, 0], [.054, .014, .017], [.21, .24, .27, 1])
    box(hand, "wrist", [0, -.101, 0], [.023, .018, .022], [.67, .69, .71, 1])
    contact = element(root, "contact")
    equality = element(root, "equality")
    actuators = element(root, "actuator")
    element(equality, "weld", body1="gripper_target", body2="gripper", solref=".012 1")
    for side, sign in (("left", -1), ("right", 1)):
        jaw = element(hand, "body", name=side+"_jaw", pos=[sign*.047, 0, 0])
        element(contact, "exclude", body1="gripper", body2=side+"_jaw")
        element(jaw, "joint", name=side+"_slide", type="slide", axis=[sign, 0, 0],
                range="-.040 0", damping="2")
        box(jaw, side+"_finger", [0, -.030, 0], [.0045, .034, .010], [.26, .30, .32, 1],
            mass=".035", friction=".95 .008 .0002", condim="4")
        element(actuators, "position", name=side+"_drive", joint=side+"_slide", kp="550",
                ctrlrange="-.040 0", forcerange="-22 22")


def build_model(scene, folder, cabinet_transform=None, board_transform=None):
    cabinet_transform = frame_from_measurement(scene) if cabinet_transform is None else cabinet_transform
    root = ET.Element("mujoco", model="HumanEgo upper drawer closure")
    element(root, "compiler", angle="radian")
    element(root, "option", timestep=".001", integrator="implicitfast",
            gravity="0 0 -9.81", cone="elliptic")
    element(root, "statistic", center="-.22 .22 .08", extent="1.35")
    visual = element(root, "visual")
    element(visual, "global", offwidth="1280", offheight="720", azimuth="155", elevation="-38")
    element(visual, "quality", shadowsize="1024", offsamples="0")
    element(visual, "headlight", active="1", ambient=".40 .40 .40", diffuse=".24 .24 .24")
    assets = element(root, "asset")
    world = element(root, "worldbody")
    element(world, "light", name="key", pos="-.25 -.25 1.2", dir=".06 .13 -1",
            directional="true", diffuse=".34 .34 .34", castshadow="true")
    box(world, "support", [-.23,.245,-.018], [.48,.445,.018], [.53,.55,.54,1],
        friction=".72 .008 .0002")
    element(world, "geom", name="backdrop", type="plane", pos="0 0 -.74", size="0 0 .1",
            rgba=".68 .69 .70 1", contype="0", conaffinity="0")
    for name in ("fix", "head"):
        camera_xml(world, name, np.asarray(scene[f"T_marker_{name}"]),
                   np.asarray(scene[f"{name}_intrinsic"]), (1280, 720))
    add_markers(assets, world, scene, folder, board_transform)
    add_cabinet(world, scene, cabinet_transform)
    add_gripper(root, world)
    for name, shape in scene.get("props", {}).items():
        geometry = {key: shape[key] for key in ("type", "pos", "size", "rgba")}
        element(world, "geom", name=name, **geometry)
    xml = ET.tostring(root, encoding="unicode")
    return mujoco.MjModel.from_xml_string(xml), xml


class Drawer:
    def __init__(self, model, opened, first, control_hz=FPS, arm=None):
        self.model = model
        self.data = mujoco.MjData(model)
        self.dt = model.opt.timestep
        self.control_hz = control_hz
        self.qpos = model.joint("drawer_slide").qposadr[0]
        self.dof = model.joint("drawer_slide").dofadr[0]
        self.arm = arm
        if arm is None:
            self.fingers = {model.geom(name+"_finger").id for name in ("left", "right")}
            self.hand_geoms = self.fingers | {model.geom(name).id for name in ("wrist", "palm")}
        else:
            self.fingers, self.hand_geoms = arm.fingers, arm.hand_geoms
        self.drawer_geoms = set(np.flatnonzero(model.geom_bodyid == model.body("upper_drawer").id))
        self.table = model.geom("support").id
        self.data.qpos[self.qpos] = opened
        self.position = first[:3, 3].copy()
        self.rotation = first[:3, :3].copy()
        self.data.mocap_pos[0] = self.position
        self.data.mocap_quat[0] = quat(self.rotation)
        if arm is None:
            self.data.joint("gripper_free").qpos[:] = np.r_[self.position, self.data.mocap_quat[0]]
        else:
            arm.reset(self.data, first)
        mujoco.mj_forward(model, self.data)
        self.opened = opened
        self.first_contact = None
        self.contact_steps = self.table_steps = self.stable_steps = 0
        self.peak_stable_steps = 0
        self.peak_contact = 0.
        self.q_at_contact = opened
        self.max_tracking = 0.
        self.force = np.zeros(6)
        self.states = [self.data.qpos.copy()]
        self.commands = []
        self.slide = [opened]

    def advance(self, target, orientation, grasp):
        d = self.data
        start = self.position
        delta = target - start
        length = np.linalg.norm(delta)
        self.position = start + delta * min(1., .025/max(length, 1e-8))
        spin = Rotation.from_matrix(self.rotation.T @ orientation).as_rotvec()
        self.rotation = self.rotation @ Rotation.from_rotvec(
            min(1., np.deg2rad(20)/max(np.linalg.norm(spin), 1e-8))*spin).as_matrix()
        sweep = Slerp([0, 1], Rotation.from_matrix(np.array([
            Rotation.from_quat(d.mocap_quat[0, [1,2,3,0]]).as_matrix(), self.rotation])))
        duration = max(1, round(((len(self.commands)+1)/self.control_hz - d.time)/self.dt))
        fractions = np.arange(1, duration+1)/duration
        quaternions = sweep(fractions).as_quat()[:, [3,0,1,2]]
        if self.arm is None:
            d.ctrl[:] = -.034*grasp
        else:
            motion = self.arm.command(d, self.position, quaternions[-1], bool(grasp))
        for portion, rotation in zip(fractions, quaternions, strict=True):
            d.mocap_pos[0] = start + portion*(self.position - start)
            d.mocap_quat[0] = rotation
            if self.arm is not None:
                self.arm.apply(d, portion, motion)
            mujoco.mj_step(self.model, d)
            normal = 0.
            for i, contact in enumerate(d.contact):
                a, b = contact.geom
                if ((a in self.drawer_geoms and b in self.fingers)
                        or (b in self.drawer_geoms and a in self.fingers)) and contact.efc_address >= 0:
                    mujoco.mj_contactForce(self.model, d, i, self.force)
                    normal += max(0., self.force[0])
                if ((a == self.table and b in self.hand_geoms)
                        or (b == self.table and a in self.hand_geoms)) and contact.dist <= 0:
                    self.table_steps += 1
            self.peak_contact = max(self.peak_contact, normal)
            if normal >= MIN_CONTACT_FORCE_N:
                self.contact_steps += 1
                if self.first_contact is None:
                    self.first_contact = float(d.time)
                    self.q_at_contact = float(d.qpos[self.qpos])
            if (d.qpos[self.qpos] <= CLOSED_LIMIT_M and abs(d.qvel[self.dof]) < .015
                    and normal < MIN_CONTACT_FORCE_N):
                self.stable_steps += 1
                self.peak_stable_steps = max(self.stable_steps, self.peak_stable_steps)
            else:
                self.stable_steps = 0
        actual = d.body("gripper").xpos if self.arm is None else d.site_xpos[self.arm.tcp]
        self.max_tracking = max(self.max_tracking, np.linalg.norm(self.position-actual))
        self.states.append(d.qpos.copy())
        self.commands.append(np.r_[self.position, Rotation.from_matrix(self.rotation).as_quat(), grasp])
        self.slide.append(float(d.qpos[self.qpos]))

    def run(self, poses, states):
        for row, grasp in zip(poses, states, strict=True):
            self.advance(row[:3, 3], row[:3, :3], int(grasp))
        return self.report()

    def report(self):
        final = float(self.data.qpos[self.qpos])
        success = (self.first_contact is not None and self.q_at_contact-final >= self.opened-.009
                   and final <= CLOSED_LIMIT_M and self.stable_steps*self.dt >= STABLE_SECONDS-1e-8)
        return dict(success=bool(success), initial_mm=self.opened*1000, final_mm=final*1000,
                    first_finger_contact_s=self.first_contact, q_at_contact_mm=self.q_at_contact*1000,
                    fingertip_contact_s=self.contact_steps*self.dt, peak_fingertip_force_n=float(self.peak_contact),
                    final_unloaded_closed_seconds=self.stable_steps*self.dt,
                    table_contact=bool(self.table_steps), table_contact_samples=self.table_steps,
                    maximum_tcp_tracking_error_mm=float(self.max_tracking*1000), actions=len(self.commands))

    def trace(self, path):
        np.savez_compressed(path, qpos=self.states, commands=self.commands, drawer_m=self.slide)


def local_path(scene, opened, fractions, hand_to_cabinet=None, initial=None):
    depth = scene["cabinet_depth_m"]
    panel = -depth/2
    y = scene["handle_offset_y_m"]
    z = scene["handle_height_m"]
    points = []

    def segment(a, b, frames):
        return np.linspace(a, b, frames+1)[1:]
    start = np.array([panel-opened-.180, y+.070, z+.060])
    pre = np.array([panel-opened-.067, y, z])
    contact = np.array([panel-opened-.011, y, z])
    end = np.array([panel-.0175, y, z])
    if hand_to_cabinet is not None:
        source = hand_to_cabinet
        start[1] = y + np.clip(source[0, 1]-y, -.10, .10)
        start[2] = z + np.clip(source[0, 2]-z, .04, .12)
    if initial is not None:
        start = np.asarray(initial)
    points.extend((start, *segment(start, pre, 17), *segment(pre, contact, 13)))
    points.extend(contact + fractions[:, None]*(end-contact))
    pushed = len(points)
    points.extend([end]*12)
    points.extend(segment(end, pre, 18))
    points.extend([pre]*12)
    states = np.zeros(len(points), "u1")
    states[15:pushed] = 1
    rotation = np.array(((0., 1., 0.), (1., 0., 0.), (0., 0., -1.)))
    local = np.tile(np.eye(4), (len(points),1,1))
    local[:, :3, 3] = points
    local[:, :3, :3] = rotation
    return local, states


def recorded_phase(scene, source):
    with np.load(source, allow_pickle=False) as labels:
        good = labels["action_valid"]
        frame = labels["frame_index"][good]
        seconds = labels["head_image_timestamp_ns"][good].astype("f8") / 1e9
        poses = labels["T_marker_grasp"][good]
        grasp = labels["grasp_state"][good]
    if good.sum() < 30 or not np.isfinite(poses).all():
        raise ValueError(f"Too few valid measured poses in {source}")
    cabinet = frame_from_measurement(scene)
    points = transform(np.linalg.inv(cabinet), poses[:, :3, 3])
    opened, closed = [transform(np.linalg.inv(cabinet), scene[f"{key}_handle_xyz_m"])
                      for key in ("open", "closed")]
    start_score = np.linalg.norm((points-opened) / [.065,.095,.095], axis=1)
    end_score = np.linalg.norm((points-closed) / [.065,.095,.095], axis=1)
    pairs = []
    for i in np.flatnonzero(start_score < 1.9):
        times = seconds-seconds[i]
        options = np.flatnonzero((times > .29) & (times < 3.) & (end_score < 1.9)
                                 & (points[:,0]-points[i,0] > .45 * scene["recorded_travel_m"]))
        if len(options):
            j = options[np.argmin(end_score[options])]
            pairs.append((start_score[i]+end_score[j], i, j))
    if not pairs:
        raise ValueError("Measured trajectory has no inward push near the upper drawer")
    _, i, j = min(pairs)
    count = max(10, round((seconds[j]-seconds[i])*FPS))
    t = np.linspace(seconds[i], seconds[j], count+1)
    x = np.maximum.accumulate(np.interp(t, seconds[i:j+1], points[i:j+1,0]))
    fractions = np.clip((x[1:]-x[0])/(x[-1]-x[0]), 0, 1)
    # Preserve the capture's timing when an invalid estimate temporarily
    # leaves the controller holding its last observed target.
    clock = np.arange(0, seconds[-1]-seconds[0]+.5/FPS, 1/FPS)
    commands = np.searchsorted(seconds-seconds[0], clock, side="right")-1
    return points[:i+1], fractions, poses[commands], grasp[commands], dict(
        valid_actions=int(good.sum()), capture_frames=int(len(good)),
        push_frame_start=int(frame[i]), push_frame_end=int(frame[j]),
        measured_push_mm=float((points[j,0]-points[i,0])*1000),
        measured_push_seconds=float(seconds[j]-seconds[i]))


def replay(scene, out, actions=None):
    out.mkdir(parents=True, exist_ok=True)
    cabinet = frame_from_measurement(scene)
    model, xml = build_model(scene, out, cabinet)
    opened = scene["recorded_travel_m"]
    if actions is not None:
        start, fractions, raw_poses, raw_grasp, phases = recorded_phase(scene, actions)
        raw = Drawer(model, opened, raw_poses[0])
        raw_score = raw.run(raw_poses, raw_grasp)
        raw.trace(out/"raw_trace.npz")
    else:
        start, fractions, phases, raw_score = None, np.arange(1, 24)/23, None, None
    local, binary = local_path(scene, opened, fractions, start)
    poses = cabinet @ local
    trial = Drawer(model, opened, poses[0])
    score = trial.run(poses, binary)
    trial.trace(out/"trace.npz")
    (out/"scene.xml").write_text(xml+"\n")
    result = dict(episode=scene["episode"], method="geometry_retargeted_replay" if actions else "fixture_probe",
                  recorded_phase=phases, raw=raw_score, **score)
    write_json(out/"result.json", result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--measurements", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    choice = parser.add_mutually_exclusive_group(required=True)
    choice.add_argument("--actions", type=Path)
    choice.add_argument("--fixture-only", action="store_true")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    results = []
    for file in sorted(args.measurements.glob("episode_*.json")):
        scene = load_json(file)
        path = (args.actions/file.stem/"actions_marker_ours.npz") if args.actions is not None else None
        try:
            row = replay(scene, args.out/file.stem, path)
        except Exception as error:
            row = dict(episode=file.stem, success=False, processing_error=repr(error))
        results.append(row)
        print(json.dumps(row, allow_nan=False), flush=True)
    if not results:
        raise ValueError("No cabinet measurements")
    count = sum(row["success"] for row in results)
    write_json(args.out/"summary.json", dict(episodes=len(results), successes=count,
               success_rate=count/len(results), replay_gate=args.actions is not None and count*100>=95*len(results),
               fixture_only=args.fixture_only, results=results))


if __name__ == "__main__":
    main()
