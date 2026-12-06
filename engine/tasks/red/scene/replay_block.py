"""Pointwise replay with the Lemon tabletop, contact gripper, and a hollow bowl."""
from __future__ import annotations

import argparse
import csv
import itertools
import json
from pathlib import Path
import shutil
import subprocess
from xml.etree import ElementTree as ET

import cv2
import mujoco
import numpy as np

from eval_rollout import ContactScene, FPS, LIFT_HOLD_S, RELEASE_HOLD_S, Trial
from model import camera_xml, element, quat, yaw_rotation
from new_skill_1118_remote_runtime import read, sha, write
from block_renderer import Scene
from replay import action_span
from scene import WALL_M, bowl_geom


CONTACT = dict(solref=".004 1", solimp=".96 .99 .001 .5 2", priority="1")
CORNERS = np.array(list(itertools.product((-1., 1.), repeat=3)))


def scene_dimensions(samples):
    red = [v["red"]["fit"]["parameters"][3] for v in samples.values() if v["red"]["fit"]]
    bowls = [v["bowl"]["fit"]["parameters"] for v in samples.values() if v["bowl"]["fit"]]
    if not red or not bowls:
        raise ValueError("Missing scale reference")
    rim_height, rim_radius = np.median(bowls, axis=0)[2:4]
    return dict(edge_m=float(np.median(red)), radius_m=float(rim_radius), height_m=float(rim_height),
                wall_m=WALL_M, cube_mass_kg=.045, bowl_mass_kg=.130,
                geometry_reference_episodes=list(samples), bowl_rgb=[.34, .65, .62])


def box(world, name, center, yaw, half_edge, color, mass):
    body = element(world, "body", name=name + "_body", pos=center, quat=quat(yaw_rotation(yaw)))
    element(body, "freejoint", name=name + "_free")
    element(body, "geom", name=name + "_cube", type="box", size=[half_edge] * 3,
            mass=mass, rgba=[*color, 1], condim=6, friction=[.8, .007, .0012],
            material="matte", **CONTACT)


def install_props(world, row):
    for name, color, z_radius, span_bounds in (("lemon", (.88, .76, .10), .021, (.024, .048)),
                                               ("grapes", (.21, .079, .13), .035, (.024, .094))):
        if row[name] is None:
            continue
        center = np.asarray(row[name]["initial_xyz_depth_m"], float)
        radii = np.clip(.58*np.asarray(row[name]["horizontal_extent_m"]), *span_bounds)
        center[2] = z_radius
        body = element(world, "body", name=name + "_distractor", pos=center,
                       quat=quat(yaw_rotation(row[name]["yaw_depth_rad"])))
        if name == "lemon":
            element(body, "geom", name=name, type="ellipsoid", size=[*radii, z_radius], rgba=[*color, 1],
                    condim=4, friction=[.72, .008, .0002])
        else:
            for i in range(5):
                x = radii[0] * (i-2)/2.4
                width = radii[1] * (1 - i*.11)
                for j in (-1, 0, 1):
                    r = min(.018, width*.57)
                    element(body, "geom", name=f"grape_{i}_{j+1}", type="sphere",
                            size=[r], pos=[x, j*width*.60, r - z_radius + .010 + .008*(j == 0)],
                            rgba=[*color, 1], condim=4, friction=[.72, .008, .0002])


def build_scene(fixture, destination, record, dimensions):
    destination.mkdir(parents=True, exist_ok=True)
    asset_dir = destination / "assets"
    asset_dir.mkdir(exist_ok=True)
    for name in ("desk.obj", "desk.png"):
        shutil.copyfile(fixture / "assets" / name, asset_dir / name)
    xml = ET.parse(fixture / "scene.xml")
    root = xml.getroot()
    root.set("model", "HumanEgo put red block in bowl")
    asset, world = root.find("asset"), root.find("worldbody")
    for child in list(asset):
        if child.get("name") in ("observed_lemon", "fruit_surface", "lemon", "ring"):
            asset.remove(child)
    for child in list(world):
        name = child.get("name", "")
        if name in ("lemon_body", "blue_ring", "head") or name.startswith("rim_"):
            world.remove(child)
    camera = record["camera"]
    camera_xml(world, "head", np.array(camera["T_marker_camera"]), np.array(camera["K"]), (1280, 720))
    shape = dimensions
    edge = shape["edge_m"]
    red = record["red"]["fit"]["parameters"]
    green = record["green"]["fit"]["parameters"] if record["green"]["fit"] else None
    bowl = record["bowl"]["fit"]["parameters"]
    red_xy, box_yaw = np.array(red[:2]), red[4]
    if record["stacked"]:
        # The upper red cube occludes the green top. Keep the visible 3D side evidence
        # while constraining the support center to lie under the red cube.
        measured = np.array(record["green"]["initial_xyz_depth_m"][:2])
        delta = measured - red_xy
        green_xy = red_xy + delta * min(1., .16*edge / max(np.linalg.norm(delta), 1e-9))
        green_yaw = box_yaw
    elif green is None:
        raise ValueError("Missing initial green block fit")
    else:
        green_xy, green_yaw = np.array(green[:2]), green[4]
    red_xyz = np.r_[red_xy, edge*(1.5 if record["stacked"] else .5)+.002]
    bowl_xyz = [*bowl[:2], shape["height_m"]+.001]
    box(world, "red", red_xyz, box_yaw, edge/2, (.80, .08, .05), shape["cube_mass_kg"])
    box(world, "green", np.r_[green_xy, edge/2+.001], green_yaw, edge/2,
        (.12, .76, .10), shape["cube_mass_kg"])
    receiver = element(world, "body", name="bowl_body", pos=bowl_xyz)
    element(receiver, "freejoint", name="bowl_free")
    bowl_geom(asset, receiver, "bowl", dict(radius_m=shape["radius_m"], height_m=shape["height_m"],
                                            rgb=shape["bowl_rgb"]), asset_dir)
    for name in ("left_finger", "right_finger", "support"):
        world.find(f".//geom[@name='{name}']").attrib.update(CONTACT)
    for side in ("left", "right"):
        joint = world.find(f".//joint[@name='{side}_slide']")
        joint.set("solreflimit", CONTACT["solref"])
        joint.set("solimplimit", CONTACT["solimp"])
        drive = root.find(f"./actuator/position[@name='{side}_drive']")
        drive.set("ctrlrange", "-.030 0")
    install_props(world, record)
    ET.indent(root)
    xml.write(destination / "scene.xml", encoding="utf-8", xml_declaration=True)
    original = json.loads((fixture / "reconstruction.json").read_text())
    meta = dict(camera=dict(K=camera["K"], size=[1280,720]), side=original["side"], dimensions=dimensions,
                red_xyz_m=red_xyz, bowl_xyz_m=bowl_xyz, stacked=record["stacked"], red_yaw_rad=box_yaw,
                fixture_scene_sha256=sha(fixture/"scene.xml"), tabletop_height_m=0.,
                contact=CONTACT, nominal_closed_gap_m=.025)
    write(destination / "reconstruction.json", meta)
    # The inherited renderer is also used with an externally compiled model.
    np.savez_compressed(destination / "trajectory.npz", frame_index=np.empty(0, np.int64))


class BlockScene(ContactScene):
    def __init__(self, directory, preview=False):
        self.meta = json.loads((directory / "reconstruction.json").read_text())
        self.model = mujoco.MjModel.from_xml_path(str(directory / "scene.xml"))
        self.dt = self.model.opt.timestep
        self.support = self.table = self.model.geom("support").id
        self.green = self.model.geom("green_cube").id
        self.fruit = self.model.geom("red_cube").id
        self.ring = np.array(self.meta["bowl_xyz_m"][:2])
        self.bowl_geoms = set(np.flatnonzero(self.model.geom_bodyid == self.model.body("bowl_body").id))
        self.configure_hand()
        self.scene = Scene(directory, 360, model=self.model) if preview else None
        self.half_edge = self.meta["dimensions"]["edge_m"] / 2
        self.inner_rim = self.meta["dimensions"]["radius_m"] - WALL_M
        self.floor = -self.meta["dimensions"]["height_m"] + .010

    def reset_fruit(self, data, xy, initial_pose):
        return data.joint("red_free")

    def clearance(self, data):
        block, bowl = data.body("red_body"), data.body("bowl_body")
        corners_world = (CORNERS * self.half_edge) @ block.xmat.reshape(3,3).T + block.xpos
        local = (corners_world - bowl.xpos) @ bowl.xmat.reshape(3,3)
        return float(self.inner_rim - np.linalg.norm(local[:,:2], axis=1).max())

    def placed(self, data, contacts, open_gripper):
        if not open_gripper or not (self.bowl_geoms & contacts):
            return False
        if (self.hand_geoms & contacts) or self.table in contacts or self.green in contacts:
            return False
        block, bowl = data.body("red_body"), data.body("bowl_body")
        block_center_z = (block.xpos-bowl.xpos) @ bowl.xmat.reshape(3,3)[:,2]
        speed = data.joint("red_free").qvel
        bowl_speed = data.joint("bowl_free").qvel
        return (self.floor < block_center_z <= .003 and bowl.xmat[8] > .94 and
                self.clearance(data) >= -.0015 and np.linalg.norm(speed[:3]) < .015 and
                np.linalg.norm(speed[3:]) < .5 and np.linalg.norm(bowl_speed[:3]) < .015 and
                np.linalg.norm(bowl_speed[3:]) < .5)

    def close(self):
        if self.scene is not None:
            self.scene.close()


class BlockTrial(Trial):
    def __init__(self, env, index, initial):
        self.bowl_touch = False
        self.placement_streak = self.best_placement = 0.
        self.jaw_touch_at_release = False
        spawn_support = env.green if env.meta["stacked"] else env.table
        env.support = spawn_support
        try:
            super().__init__(env, index, np.array(env.meta["red_xyz_m"][:2]), initial, 261130)
        finally:
            env.support = env.table

    def advance(self, env, xyz, rotation, grasp, **kwargs):
        was_closed = self.grasp
        if was_closed and not grasp:
            contacts, _ = env.contact(self.data)
            self.jaw_touch_at_release |= bool(env.jaws & contacts)

        def placement(data, contacts):
            self.bowl_touch |= bool(env.bowl_geoms & contacts)
            self.placement_streak = self.placement_streak+env.dt if env.placed(data, contacts, not grasp) else 0.
            self.best_placement = max(self.best_placement, self.placement_streak)

        super().advance(env, xyz, rotation, grasp, observe_substep=placement, **kwargs)
        self.release_streak, self.release_best = self.placement_streak, self.best_placement
        self.success = self.lift_best+1e-8 >= LIFT_HOLD_S and self.release_streak+1e-8 >= RELEASE_HOLD_S

    def report(self, env):
        row = super().report(env)
        row["tcp_minus_block_at_first_close_mm"] = row.pop("tcp_minus_lemon_at_first_close_mm")
        contacts, _ = env.contact(self.data)
        row.update(stacked_start=env.meta["stacked"], contacted_bowl=self.bowl_touch,
                   resting_in_bowl=bool(env.placed(self.data, contacts, not self.grasp)),
                   jaw_contact_at_open_signal=self.jaw_touch_at_release,
                   final_block_xyz_m=self.fruit.qpos[:3].tolist(),
                   final_bowl_xyz_m=self.data.body("bowl_body").xpos.tolist(),
                   final_center_distance_mm=1000*float(np.linalg.norm(
                       self.fruit.qpos[:2] - self.data.body("bowl_body").xpos[:2])))
        return row


def scripted(env, index, pick=True):
    xy = np.array(env.meta["red_xyz_m"][:2])
    yaw = env.meta["red_yaw_rad"]
    ax = np.array([np.cos(yaw), np.sin(yaw), 0])
    ay = np.array([0., 0., -1.])
    rotation = np.column_stack((ax, ay, np.cross(ax, ay)))
    target = np.r_[xy, .043 + (2*env.half_edge if env.meta["stacked"] else 0.)] - .018*rotation[:,2]
    initial = np.eye(4)
    initial[:3,:3], initial[:3,3] = rotation, target + [0, 0, .090]
    trial = BlockTrial(env, index, initial)

    def step(waypoint, closed, frames):
        start = trial.data.mocap_pos[0].copy()
        for f in np.arange(1, frames+1)/frames:
            trial.advance(env, start + f*(waypoint-start), rotation, closed)

    if not pick:
        step(initial[:3,3], False, 16)
        return trial
    step(target, False, 14)
    step(target, True, 9)
    step(target + [0,0,.110], True, 20)
    hand = env.hand_pose(trial.data)[:3,3]
    block = trial.fruit.qpos[:3]
    hold_offset = hand[:2] - block[:2]
    goal = np.r_[env.ring+hold_offset, .128]
    step(goal, True, max(22, int(np.ceil(np.linalg.norm(goal-hand)/.009))))
    step(goal, False, 8)
    step(goal+[0,0,.085], False, 13)
    step(goal+[0,0,.085], False, 16)
    return trial


def replay(env, index, actions):
    poses = actions["T_marker_grasp"]
    grasp = actions["grasp_state"]
    times = actions["head_image_timestamp_ns"]
    start, stop, cycle = action_span(actions)
    ticks = np.rint((times-times[start])/(1e9*env.dt)).astype(np.int64)
    trial = BlockTrial(env, index, poses[start])
    for row in range(start+1, stop):
        step_count = int(ticks[row]-ticks[row-1])
        if step_count <= 0:
            raise ValueError("Source timestamps map to a nonpositive integration span")
        pose = poses[row]
        trial.advance(env, pose[:3,3], pose[:3,:3], grasp[row], limit_motion=False, steps=step_count)
        np.testing.assert_allclose(trial.data.mocap_pos[0], pose[:3,3], atol=1e-10, rtol=0)
        if abs(trial.data.mocap_quat[0] @ quat(pose[:3,:3])) < 1 - 1e-10:
            raise RuntimeError("Mocap orientation differs from the recorded waypoint")
    commanded = np.asarray(trial.actions)[:, -1].astype(np.int8)
    np.testing.assert_array_equal(commanded, grasp[start+1:stop])
    for _ in range(8):
        pose = poses[stop-1]
        trial.advance(env, pose[:3,3], pose[:3,:3], grasp[stop-1], limit_motion=False)
    row = trial.report(env)
    row.update(first_source_row=int(start), exclusive_stop_row=int(stop), complete_grasp_cycle=cycle,
               source_frames=len(poses), valid_actions=int(actions["action_valid"].sum()),
               replayed_source_frames=int(stop-start))
    return trial, row


def video(directory, output, qpos, label):
    env = BlockScene(directory, preview=True)
    scene = env.scene
    width, height = scene.width*2, scene.height+34
    command = ["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24",
               "-s", f"{width}x{height}", "-r", str(FPS), "-i", "-", "-an",
               "-c:v","libx264","-threads","2","-preset","fast","-pix_fmt","yuv420p",
               "-movflags","+faststart",str(output)]
    try:
        with subprocess.Popen(command, stdin=subprocess.PIPE) as output_proc:
            for i,state in enumerate(qpos):
                scene.data.qpos[:] = state
                mujoco.mj_forward(env.model, scene.data)
                frame = np.full((height,width,3), (26,32,37), np.uint8)
                frame[34:] = np.hstack((scene.rgb("head"), scene.rgb("side")))
                cv2.putText(frame, f"{label}   {i/FPS:.2f} s", (10, 23), cv2.FONT_HERSHEY_SIMPLEX,
                            .51, (241,245,247), 1, cv2.LINE_AA)
                output_proc.stdin.write(frame.tobytes())
            output_proc.stdin.close()
            if output_proc.wait():
                raise RuntimeError(f"Failed to encode {output}")
    finally:
        env.close()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for flag in ("fixture", "geometry", "out"):
        p.add_argument("--"+flag, type=Path, required=True)
    p.add_argument("--dimensions", type=Path)
    p.add_argument("--actions", type=Path)
    p.add_argument("--episode", action="append")
    p.add_argument("--video", action="store_true")
    args = p.parse_args()
    evidence = json.loads(args.geometry.read_text())
    dimensions = (json.loads(args.dimensions.read_text()) if args.dimensions else scene_dimensions(evidence))
    args.out.mkdir(parents=True, exist_ok=True)
    write(args.out/"dimensions.json", dimensions)
    names = list(evidence) if not args.episode else args.episode
    rows = []
    for index, name in enumerate(names):
        work = args.out / name
        build_scene(args.fixture, work, evidence[name], dimensions)
        env = BlockScene(work)
        if args.actions is None:
            trial = scripted(env, index)
            row = trial.report(env)
            negative = scripted(env, index, pick=False).report(env)
            if negative["success"] or negative["placed_stable"] or negative["lifted"]:
                raise RuntimeError("Negative control scored as a successful placement")
            row["negative_control"] = negative
        else:
            source = args.actions / name / "actions_marker_ours.npz"
            try:
                trial, row = replay(env, index, read(source))
                row["source_actions_sha256"] = sha(source)
            except (ValueError, FileNotFoundError) as error:
                row = dict(success=False, episode=name, error=str(error))
                rows.append(row)
                write(work/"result.json", row)
                continue
        row.update(episode=name, scene_xml_sha256=sha(work/"scene.xml"))
        rows.append(row)
        print(name, row["success"], row["lifted"], row["placed_stable"], round(row["max_lift_mm"],2), flush=True)
        write(work/"result.json", row)
        np.savez_compressed(work/"trace.npz", qpos=trial.pose_trace, commands=trial.actions)
        if args.video and (index == 0 or evidence[name]["stacked"]):
            caption = "Scripted control (known poses)" if args.actions is None else "Recorded 1118 replay"
            video(work, work/"preview.mp4", trial.pose_trace, f"{caption}  {name.split('_')[2]}")
    write(args.out/"summary.json", dict(mode="scripted_scene_controls" if args.actions is None else "recorded_1118",
        trials=len(rows), executed=sum("error" not in row for row in rows), successes=sum(row["success"] for row in rows),
        success_rate=sum(row["success"] for row in rows)/len(rows), results=rows))
    fields = ["episode", "success", "lifted", "two_finger_contact", "placed_stable", "stacked_start",
              "complete_grasp_cycle", "valid_actions", "replayed_source_frames", "source_frames",
              "max_lift_mm", "stable_release_s", "gripper_table_contact", "error"]
    with (args.out/"trials.csv").open("w") as csv_file:
        writer = csv.DictWriter(csv_file, fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
