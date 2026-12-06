"""Replay the unmodified 1118 trajectories on two free blocks in the Lemon tabletop."""
from __future__ import annotations

import json
from pathlib import Path
import shutil
import subprocess
from xml.etree import ElementTree as ET

import cv2
import mujoco
import numpy as np

from block_renderer import Scene
from eval_rollout import ContactScene, FPS, LIFT_HOLD_S, MIN_LIFT_M, RELEASE_HOLD_S, Trial
from model import camera_xml, element, quat
from replay import action_span
from replay_block import CONTACT, box, install_props
from transport import digest
from new_skill_1118_remote_runtime import write


GRIPPER_PROFILES = {
    "lemon_fixture": {},
    "short_pad": {"short": True},
    "centered_pad": {"centered": True},
    "short_centered_pad": {"short": True, "centered": True},
    "force_limited": {"force": True},
    "short_force_limited": {"short": True, "force": True},
    "short_centered_force_limited": {"short": True, "centered": True, "force": True},
    "wrist_compliance": {"soft_weld": True},
}


def adjust_gripper(root, profile):
    values = GRIPPER_PROFILES[profile]
    for side in ("left", "right"):
        finger = root.find(f".//geom[@name='{side}_finger']")
        pos = [float(x) for x in finger.get("pos").split()]
        size = [float(x) for x in finger.get("size").split()]
        if values.get("short"):
            pos[1], size[1] = -.014, .024
        if values.get("centered"):
            pos[2] = 0.
        finger.set("pos", " ".join(map(str, pos)))
        finger.set("size", " ".join(map(str, size)))
        if values.get("force"):
            motor = root.find(f"./actuator/position[@name='{side}_drive']")
            motor.set("forcerange", "-7 7")
            motor.set("ctrlrange", "-.024 0")
            motor.set("kp", "320")
    if values.get("soft_weld"):
        root.find("./equality/weld").set("solref", ".020 1")


def add_cup(world, cup):
    if cup is None:
        return
    xy = cup["initial_xyz_depth_m"][:2]
    height = np.clip(cup["bounds_z_m"][1], .042, .105)
    radii = np.clip(np.asarray(cup["horizontal_extent_m"]) / 2, .022, .060)
    yaw = cup["yaw_depth_rad"]
    color = np.clip(np.asarray(cup["color_rgb"]) / 255, .10, .90)
    body = element(world, "body", name="cup_distractor", pos=[*xy, height / 2],
                   euler=[0., 0., yaw])
    radius = float(np.min(radii))
    element(body, "geom", name="cup", type="ellipsoid",
            size=[radii[0], radius, height / 2], rgba=[*color, 1], condim=4)
    element(body, "geom", name="cup_rim", type="cylinder", pos=[0., 0., height * .43],
            size=[radius * .75, .003], rgba=[*color, 1], condim=4)
    element(body, "geom", name="cup_interior", type="cylinder", pos=[0., 0., height * .43 + .0031],
            size=[radius * .63, .0002], rgba=[*(color * .58), 1], contype=0, conaffinity=0)


def build_scene(fixture, destination, record, dimensions, profile="lemon_fixture"):
    destination.mkdir(parents=True, exist_ok=True)
    asset_dir = destination / "assets"
    asset_dir.mkdir(exist_ok=True)
    for name in ("desk.obj", "desk.png"):
        shutil.copyfile(fixture / "assets" / name, asset_dir / name)

    xml = ET.parse(fixture / "scene.xml")
    root = xml.getroot()
    root.set("model", "HumanEgo stack blocks")
    asset, world = root.find("asset"), root.find("worldbody")
    for child in list(asset):
        if child.get("name") in {"observed_lemon", "fruit_surface", "lemon", "ring"}:
            asset.remove(child)
    for child in list(world):
        name = child.get("name", "")
        if name in {"lemon_body", "blue_ring", "head"} or name.startswith("rim_"):
            world.remove(child)
    for role in ("head", "fix"):
        camera = record["cameras"][role]
        camera_xml(world, role, np.array(camera["T_marker_camera"]), np.array(camera["K"]),
                   tuple(camera["image_size"]))

    edge = dimensions["edge_m"]
    positions, rotations = {}, {}
    for name, color in (("red", (.80, .08, .05)), ("green", (.12, .76, .10))):
        x, y, _, _, yaw = record[name]["fit"]["parameters"]
        positions[name] = [x, y, edge / 2 + .001]
        rotations[name] = yaw
        box(world, name, positions[name], yaw, edge / 2, color, dimensions["cube_mass_kg"])
    if "green_edge_xy_m" in dimensions:
        planar_half = dimensions["green_edge_xy_m"] / 2
        green = world.find(".//geom[@name='green_cube']")
        plan = green.get("size").split()
        plan[:2] = [str(planar_half)] * 2
        green.set("size", " ".join(plan))
    for name in ("left_finger", "right_finger", "support"):
        world.find(f".//geom[@name='{name}']").attrib.update(CONTACT)
    for side in ("left", "right"):
        joint = world.find(f".//joint[@name='{side}_slide']")
        joint.set("solreflimit", CONTACT["solref"])
        joint.set("solimplimit", CONTACT["solimp"])
        root.find(f"./actuator/position[@name='{side}_drive']").set("ctrlrange", "-.030 0")

    adjust_gripper(root, profile)
    install_props(world, record)
    add_cup(world, record["cup"])
    ET.indent(root)
    xml.write(destination / "scene.xml", encoding="utf-8", xml_declaration=True)
    reference = json.loads((fixture / "reconstruction.json").read_text())
    camera = record["cameras"]["head"]
    write(destination / "reconstruction.json", dict(
        camera=dict(K=camera["K"], size=camera["image_size"]), cameras=record["cameras"],
        side=reference["side"], dimensions=dimensions, fixed_geometry=record,
        red_xyz_m=positions["red"], green_xyz_m=positions["green"], yaw_rad=rotations,
        fixture_scene_sha256=digest(fixture / "scene.xml"), tabletop_height_m=0.,
        nominal_closed_gap_m=.037 if GRIPPER_PROFILES[profile].get("force") else .025,
        gripper_profile=profile, gripper_parameters=GRIPPER_PROFILES[profile], contact=CONTACT,
    ))
    np.savez_compressed(destination / "trajectory.npz", frame_index=np.empty(0, np.int64))


class StackScene(ContactScene):
    def __init__(self, directory, preview=False):
        self.meta = json.loads((directory / "reconstruction.json").read_text())
        self.model = mujoco.MjModel.from_xml_path(str(directory / "scene.xml"))
        self.dt = self.model.opt.timestep
        self.support = self.model.geom("support").id
        self.fruit = self.model.geom("red_cube").id
        self.green = self.model.geom("green_cube").id
        self.ring = np.array(self.meta["green_xyz_m"][:2])
        self.half_edge = self.meta["dimensions"]["edge_m"] / 2
        self.configure_hand()
        self.scene = Scene(directory, 480, model=self.model) if preview else None
        if self.scene is not None:
            self.scene.class_by_geom[self.fruit] = 2
            self.scene.class_by_geom[self.green] = 3

    def reset_fruit(self, data, xy, initial_pose):
        red = data.joint("red_free")
        red.qpos[:2] = xy
        if initial_pose is not None:
            red.qpos[:] = np.r_[initial_pose[:3, 3], quat(initial_pose[:3, :3])]
        return red

    def relative_center(self, data):
        red, green = data.body("red_body"), data.body("green_body")
        return (red.xpos - green.xpos) @ green.xmat.reshape(3, 3)

    def clearance(self, data):
        support_half = self.model.geom_size[self.green, :2]
        return float(np.min(support_half - np.abs(self.relative_center(data)[:2])))

    def placed(self, data, contacts, is_open):
        if not is_open or self.green not in contacts or {self.support, *self.hand_geoms} & contacts:
            return False
        green_supported = any(
            {int(contact.geom1), int(contact.geom2)} == {self.support, self.green}
            for contact in data.contact
        )
        if not green_supported or self.clearance(data) < 0:
            return False

        red, green = data.body("red_body"), data.body("green_body")
        red_vel, green_vel = [data.joint(name + "_free").qvel for name in ("red", "green")]
        return (abs(self.relative_center(data)[2] - 2 * self.half_edge) < .006
                and red.xmat[8] > .94 and green.xmat[8] > .97
                and all(np.linalg.norm(v[:3]) < .015 and np.linalg.norm(v[3:]) < .5
                        for v in (red_vel, green_vel)))

    def close(self):
        if self.scene is not None:
            self.scene.close()


class StackTrial(Trial):
    def __init__(self, env, index, initial, *, red_xy=None, red_pose=None):
        self.stack_streak = self.best_stack = 0.
        self.lift_streak_free = self.best_lift_free = 0.
        self.contacted_green = False
        xy = np.array(env.meta["red_xyz_m"][:2] if red_xy is None else red_xy)
        super().__init__(env, index, xy, initial, 261201, initial_lemon_pose=red_pose)

    def advance(self, env, xyz, rotation, grasp, **kwargs):
        def score(data, contacts):
            self.contacted_green |= env.green in contacts
            self.stack_streak = self.stack_streak + env.dt if env.placed(data, contacts, not grasp) else 0.
            self.best_stack = max(self.best_stack, self.stack_streak)
            free = (env.jaws <= contacts and contacts <= env.hand_geoms
                    and self.fruit.qpos[2] - self.settled[2] >= MIN_LIFT_M)
            self.lift_streak_free = self.lift_streak_free + env.dt if free else 0.
            self.best_lift_free = max(self.best_lift_free, self.lift_streak_free)

        super().advance(env, xyz, rotation, grasp, observe_substep=score, **kwargs)
        self.lift_best = self.best_lift_free
        self.release_streak, self.release_best = self.stack_streak, self.best_stack
        self.success = bool(self.lift_best + 1e-8 >= LIFT_HOLD_S and self.release_streak + 1e-8 >= RELEASE_HOLD_S)

    def report(self, env):
        row = super().report(env)
        row["tcp_minus_block_at_first_close_mm"] = row.pop("tcp_minus_lemon_at_first_close_mm")
        contacts, _ = env.contact(self.data)
        upper, lower = self.data.body("red_body"), self.data.body("green_body")
        delta = env.relative_center(self.data)
        row.update(
            contacted_green=bool(self.contacted_green),
            resting_on_green=bool(env.placed(self.data, contacts, not self.grasp)),
            final_center_distance_mm=1000 * float(np.linalg.norm(delta[:2])),
            final_relative_center_mm=(1000 * delta).tolist(),
            final_red_xyz_m=upper.xpos.tolist(), final_green_xyz_m=lower.xpos.tolist(),
        )
        return row


def recorded_span(actions):
    start, stop, complete = action_span(actions)
    if complete:
        return start, stop, complete, []
    # At 15 Hz, one missing camera exposure gives a 133 ms interval. Preserve both
    # recorded endpoints and their real timestamps when the grip stayed unchanged.
    dt = np.diff(actions["head_image_timestamp_ns"]) * 1e-9
    normal = dt[(dt > 0.) & (dt <= .12)]
    if not len(normal):
        return start, stop, complete, []
    period = np.median(normal)
    valid = actions["action_valid"] & actions.get("grasp_valid", actions["action_valid"])
    grip = actions["grasp_state"]
    frames = np.diff(actions["frame_index"])
    gaps = dt > .12
    isolated = ~np.r_[False, gaps[:-1]] & ~np.r_[gaps[1:], False]
    one_exposure = (gaps & isolated & (abs(dt / period - 2.) <= .20)
                    & (frames >= 1) & (frames <= 2) & valid[:-1] & valid[1:]
                    & (grip[:-1] == grip[1:]) & np.isin(grip[:-1], [0, 1]))
    if not one_exposure.any():
        return start, stop, complete, []
    cuts = (gaps & ~one_exposure) | (dt <= 0) | ~valid[:-1] | ~valid[1:]
    spans = []
    for rows in np.split(np.arange(len(valid)), np.flatnonzero(cuts) + 1):
        if not valid[rows].all() or not np.isin(grip[rows], [0, 1]).all():
            continue
        opened = rows[grip[rows] == 0]
        if not len(opened):
            continue
        first, last = int(opened[0]), int(rows[-1])
        if grip[last] == 0 and np.any(grip[first:last] == 1):
            bridged = (np.flatnonzero(one_exposure[first:last]) + first).tolist()
            spans.append((first, last + 1, True, bridged))
    return max(spans, key=lambda item: item[1] - item[0], default=(start, stop, complete, []))


def replay(env, index, actions, *, measure_table_force=True):
    poses = actions["T_marker_grasp"]
    grasp = actions["grasp_state"]
    times = actions["head_image_timestamp_ns"]
    start, stop, cycle, held_gaps = recorded_span(actions)
    ticks = np.rint((times - times[start]) / (1e9 * env.dt)).astype(np.int64)
    trial = StackTrial(env, index, poses[start])
    max_position_error, max_rotation_error = 0., 0.
    for row in range(start + 1, stop):
        steps = int(ticks[row] - ticks[row - 1])
        if steps <= 0:
            raise ValueError("Source timestamps map to a nonpositive integration span")
        pose = poses[row]
        trial.advance(env, pose[:3, 3], pose[:3, :3], grasp[row],
                      limit_motion=False, steps=steps, measure_table_force=measure_table_force)
        max_position_error = max(max_position_error, float(np.linalg.norm(trial.data.mocap_pos[0] - pose[:3, 3])))
        dot = abs(trial.data.mocap_quat[0] @ quat(pose[:3, :3]))
        max_rotation_error = max(max_rotation_error, float(2 * np.rad2deg(np.arccos(np.clip(dot, 0, 1)))))
    np.testing.assert_array_equal(np.asarray(trial.actions)[:, -1].astype(np.int8), grasp[start + 1:stop])
    if max_position_error > 1e-9 or max_rotation_error > .001:
        raise RuntimeError("Replay did not issue the exact original target waypoints")
    for _ in range(8):
        pose = poses[stop - 1]
        trial.advance(env, pose[:3, 3], pose[:3, :3], grasp[stop - 1],
                      limit_motion=False, measure_table_force=measure_table_force)

    row = trial.report(env)
    row.update(first_source_row=int(start), exclusive_stop_row=int(stop), complete_grasp_cycle=cycle,
               isolated_camera_gap_after_rows=held_gaps,
               source_frames=len(poses), valid_actions=int(actions["action_valid"].sum()),
               replayed_source_frames=int(stop - start), source_target_translation_error_m=max_position_error,
               source_target_rotation_error_deg=max_rotation_error, peak_table_force_n=trial.peak_table_force_n)
    return trial, row


def scripted(env, index, *, pick=True):
    """Known-pose contact check of the reconstructed geometry and success metric."""
    yaw = env.meta["yaw_rad"]["red"]
    across = np.array([np.cos(yaw), np.sin(yaw), 0.])
    approach = np.array([0., 0., -1.])
    orientation = np.column_stack((across, approach, np.cross(across, approach)))
    pad_z = float(env.model.geom("left_finger").pos[2])
    pick_xyz = np.r_[env.meta["red_xyz_m"][:2], 2 * env.half_edge - .003] - pad_z * orientation[:, 2]
    initial = np.eye(4)
    initial[:3, :3] = orientation
    initial[:3, 3] = pick_xyz + [0., 0., .090]
    trial = StackTrial(env, index, initial)

    def go(target, grasp, frames):
        start = trial.data.mocap_pos[0].copy()
        for fraction in np.arange(1, frames + 1) / frames:
            trial.advance(env, start + fraction * (target - start), orientation, grasp)

    if not pick:
        go(initial[:3, 3], 0, 16)
        return trial
    go(pick_xyz, 0, 14)
    go(pick_xyz, 1, 9)
    above = pick_xyz + [0., 0., .110]
    go(above, 1, 20)
    hold_offset = env.hand_pose(trial.data)[:3, 3] - trial.fruit.qpos[:3]
    drop = np.r_[trial.data.body("green_body").xpos[:2], 3 * env.half_edge + .003] + hold_offset
    go(np.r_[drop[:2], above[2]], 1, 25)
    go(drop, 1, 14)
    go(drop, 0, 12)
    go(drop + [0., 0., .085], 0, 16)
    go(drop + [0., 0., .085], 0, 14)
    return trial


def video(directory, output, qpos, label):
    env = StackScene(directory, preview=True)
    scene = env.scene
    width, height = scene.width * 2, scene.height + 34
    command = ["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24",
               "-s", f"{width}x{height}", "-r", str(FPS), "-i", "-", "-an",
               "-c:v", "libx264", "-threads", "2", "-preset", "fast", "-pix_fmt", "yuv420p",
               "-movflags", "+faststart", str(output)]
    try:
        with subprocess.Popen(command, stdin=subprocess.PIPE) as encoder:
            for index, state in enumerate(qpos):
                scene.data.qpos[:] = state
                mujoco.mj_forward(env.model, scene.data)
                frame = np.full((height, width, 3), (26, 32, 37), dtype=np.uint8)
                frame[34:] = np.hstack((scene.rgb("fix"), scene.rgb("side")))
                cv2.putText(frame, f"{label}   {index / FPS:.2f} s", (11, 23),
                            cv2.FONT_HERSHEY_SIMPLEX, .55, (240, 245, 248), 1, cv2.LINE_AA)
                encoder.stdin.write(frame.tobytes())
            encoder.stdin.close()
            if encoder.wait():
                raise RuntimeError(f"Could not encode {output}")
    finally:
        env.close()
