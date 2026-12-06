#!/usr/bin/env python3
"""Offline xArm7 IK and URDF playback of already exported our_data targets.

This entry point only reads target poses, solves the project's local URDF IK,
writes separate diagnostics and serves a virtual model. It never creates a
controller, imports the xArm SDK, queries hardware or sends motor commands.
It preserves the selected V6 XYZ, rotation and binary grasp labels exactly.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys
import threading
import time

import numpy as np
from scipy.spatial.transform import Rotation


DEFAULT_EPISODES = (
    "episode_20261014_105210_395241_68df86",
    "episode_20261014_105230_464732_f40342",
)
HAND_CHAINS = ((5, 6, 7, 0), (5, 8, 9, 10, 1), (5, 11, 12, 13, 2),
               (5, 14, 15, 16, 3), (5, 17, 18, 19, 4))
HAND_EDGES = np.array([(a, b) for chain in HAND_CHAINS
                      for a, b in zip(chain, chain[1:])], dtype=int)


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load(path):
    with np.load(path, allow_pickle=False) as archive:
        return {key: archive[key].copy() for key in archive.files}


def write_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2,
                                    allow_nan=False) + "\n", encoding="utf-8")


def dependencies(ego_root):
    """Import only the inspected, hardware-independent geometry/IK modules."""
    ego_root = Path(ego_root).resolve()
    scripts = ego_root / "Robot_rw/HumanEgo_replay/scripts"
    policy = ego_root / "policy"
    if not (scripts / "wilor_xarm_mapping.py").is_file():
        raise ValueError(f"Missing audited local IK module: {scripts}")
    sys.path.insert(0, str(policy))
    sys.path.insert(0, str(scripts))
    from wilor_xarm_mapping import (ARM, GRIPPER, GripperTipModel, URDFChain,
                                   checked_pose, pose_error, solve_episode)
    return dict(ARM=ARM, GRIPPER=GRIPPER, GripperTipModel=GripperTipModel,
                URDFChain=URDFChain, checked_pose=checked_pose,
                pose_error=pose_error, solve_episode=solve_episode)


def validate_source(data, api, model):
    required = ("frame_index", "time_s", "zed_image_timestamp_ns", "camera_matrix",
                "T_base_virtual_hand", "T_base_flange", "T_flange_virtual_hand",
                "grasp_state", "hand_keypoints_base_m")
    missing = set(required) - data.keys()
    if missing:
        raise ValueError(f"Missing target fields: {sorted(missing)}")
    n = len(data["frame_index"])
    if n < 2:
        raise ValueError("Expected at least two source frames")
    for key in ("frame_index", "zed_image_timestamp_ns"):
        a = data[key]
        if a.shape != (n,) or a.dtype.kind not in "iu" or np.any(np.diff(a) <= 0):
            raise ValueError(f"{key} must be strictly increasing integers")
    times = data["time_s"]
    if times.shape != (n,) or not np.isfinite(times).all() or np.any(np.diff(times) <= 0):
        raise ValueError("Invalid source times")
    expected_times = (data["zed_image_timestamp_ns"] - data["zed_image_timestamp_ns"][0]) * 1e-9
    if not np.allclose(times - times[0], expected_times, atol=1e-7, rtol=0):
        raise ValueError("Source time does not match the recorded ZED timestamps")
    if data["grasp_state"].shape != (n,) or not np.isin(data["grasp_state"], [0, 1]).all():
        raise ValueError("Expected saved binary grasp, 0=open / 1=closed")
    if data["camera_matrix"].shape != (3, 3) or not np.isfinite(data["camera_matrix"]).all():
        raise ValueError("Expected finite 3x3 source camera intrinsics")
    bones = data["hand_keypoints_base_m"]
    if bones.shape != (n, 21, 3) or not np.isfinite(bones).all():
        raise ValueError("Expected the current-frame fused 21-point skeleton")
    for key in ("T_base_virtual_hand", "T_base_flange", "T_flange_virtual_hand"):
        if data[key].shape != (n, 4, 4):
            raise ValueError(f"{key} must have shape [N,4,4]")
        for pose in data[key]:
            api["checked_pose"](pose)
    tools = np.array([model.transform(float(g)) for g in data["grasp_state"]])
    if not np.allclose(tools, data["T_flange_virtual_hand"], atol=1e-9, rtol=0):
        raise ValueError("Saved dynamic tool transforms differ from the actual gripper asset")
    expected_flange = data["T_base_virtual_hand"] @ np.linalg.inv(data["T_flange_virtual_hand"])
    if not np.allclose(expected_flange, data["T_base_flange"], atol=1e-8, rtol=0):
        raise ValueError("Saved flange targets disagree with the tip-center/tool conversion")
    if "T_base_virtual_hand_raw" in data:
        if data["T_base_virtual_hand_raw"].shape != (n, 4, 4):
            raise ValueError("Invalid raw diagnostic trajectory shape")
        for pose in data["T_base_virtual_hand_raw"]:
            api["checked_pose"](pose)
    if "T_base_zed" in data:
        api["checked_pose"](data["T_base_zed"])
    return n


def prepare(args, api):
    output = args.output.resolve()
    if output.exists() and any(output.iterdir()):
        raise ValueError("Output directory is not empty; use --replay for saved IK or a new directory")
    model = api["GripperTipModel"](api["GRIPPER"])
    chain = api["URDFChain"](api["ARM"])
    output.mkdir(parents=True, exist_ok=True)
    report = dict(simulation_only=True, hardware_connections=0, hardware_motion_calls=0,
                  source_kind="saved smoothed V6; current-frame fused bones are diagnostics",
                  targets_root=str(args.targets_root.resolve()),
                  coordinate_convention="T_A_B maps B into A; meters; joint radians",
                  geometry_changes="none; no recentering, scaling, clipping, orientation reconstruction or additional smoothing",
                  robot_urdf=str(api["ARM"]), gripper_urdf=str(api["GRIPPER"]),
                  robot_urdf_sha256=sha256(api["ARM"]), gripper_geometry=model.metadata(),
                  ik_solver="project local URDF first-frame branch search then warm-started incremental IK",
                  ik_tolerance=dict(position_mm=1., rotation_deg=.5),
                  collision_checked=False, contact_dynamics=False,
                  table_definition="display base plane z=0; no measured table or collision claim",
                  robot_mount_definition="native URDF identity flange mount; mounting yaw not measured",
                  episodes=[])
    for name in args.episode_names:
        if Path(name).name != name or not name.startswith("episode_"):
            raise ValueError(f"Invalid episode name: {name}")
        source = args.targets_root.resolve() / name / "robot_targets.npz"
        source_hash = sha256(source)
        data = load(source)
        n = validate_source(data, api, model)
        tools, targets = data["T_flange_virtual_hand"], data["T_base_virtual_hand"]
        # An independent flange-only FK chain checks the solver's own residuals.
        chain.tcp_transform = tools[0].copy()
        diagnostic = None
        try:
            results, seed = api["solve_episode"](chain, targets, seed_count=args.seed_count, tools=tools)
        except ValueError as error:
            # Failed branch searches remain inspectable. They never become valid
            # labels, usable training actions or a robot-execution fallback.
            from prepare_model_comparison_xarm import follow_with_limits
            initial = np.clip(np.array([.7, -.3, 0., 1., 0., 1.4, 0.]), chain.lower, chain.upper)
            results = follow_with_limits(chain, targets, initial, tools)
            seed, diagnostic = "diagnostic_default_seed", str(error)
        q = np.array([r.joints for r in results])
        flange_chain = api["URDFChain"](api["ARM"])
        achieved_flange = np.array([flange_chain.fk(row) for row in q])
        achieved_virtual = achieved_flange @ tools
        errors = np.array([api["pose_error"](actual, goal)
                           for actual, goal in zip(achieved_virtual, targets)])
        position_mm = np.linalg.norm(errors[:, :3], axis=1) * 1000
        rotation_deg = np.degrees(np.linalg.norm(errors[:, 3:], axis=1))
        converged = np.array([r.converged for r in results], bool)
        joint_in_limits = ((q >= flange_chain.lower - 1e-7) &
                           (q <= flange_chain.upper + 1e-7)).all(axis=1)
        valid = converged & joint_in_limits & (position_mm <= 1.00001) & (rotation_deg <= .50001)
        reported_position = np.array([r.position_error_m for r in results]) * 1000
        reported_rotation = np.degrees([r.rotation_error_rad for r in results])
        if (not np.allclose(position_mm, reported_position, atol=1e-7, rtol=0) or
                not np.allclose(rotation_deg, reported_rotation, atol=1e-7, rtol=0)):
            raise ValueError("Independent flange FK disagrees with the IK residuals")
        arrays = dict(data, joints_rad=q, ik_valid=valid, ik_converged=converged,
                      joint_in_limits=joint_in_limits, position_error_mm=position_mm,
                      rotation_error_deg=rotation_deg, T_base_flange_achieved=achieved_flange,
                      T_base_virtual_hand_achieved=achieved_virtual,
                      ik_reason=np.array([r.reason for r in results]))
        directory = output / name
        directory.mkdir()
        np.savez_compressed(directory / "robot_ik.npz", **arrays)
        item = dict(name=name, frames=n, valid_frames=int(valid.sum()),
                    failed_source_frames=data["frame_index"][~valid].tolist(),
                    selected_first_seed=seed, first_seed_diagnostic=diagnostic,
                    max_position_error_mm=float(position_mm.max()),
                    max_rotation_error_deg=float(rotation_deg.max()),
                    max_joint_step_deg=float(np.degrees(np.max(np.abs(np.diff(q, axis=0))))),
                    source_file=str(source), source_sha256=source_hash,
                    output_file=str(directory / "robot_ik.npz"),
                    output_sha256=sha256(directory / "robot_ik.npz"))
        write_json(directory / "report.json", item)
        if sha256(source) != source_hash:
            raise RuntimeError("Source trajectory changed while solving IK")
        report["episodes"].append(item)
        print(f"{name}: {valid.sum()}/{n} valid local IK; FK {position_mm.max():.4f} mm / "
              f"{rotation_deg.max():.4f} deg", flush=True)
    report["frames"] = sum(ep["frames"] for ep in report["episodes"])
    report["valid_frames"] = sum(ep["valid_frames"] for ep in report["episodes"])
    write_json(output / "report.json", report)
    return report


def pose_frame(server, name, pose, length=.06):
    return server.scene.add_frame(name, position=pose[:3, 3],
                                  wxyz=Rotation.from_matrix(pose[:3, :3]).as_quat()[[3, 0, 1, 2]],
                                  axes_length=length, axes_radius=.0015)


def update_frame(handle, pose):
    handle.position = pose[:3, 3]
    handle.wxyz = Rotation.from_matrix(pose[:3, :3]).as_quat()[[3, 0, 1, 2]]


def serve(args, api, report):
    import viser
    from humanego_policy.gripper_visual import ArmGripperVisual
    episodes = {}
    for item in report["episodes"]:
        path = Path(item["output_file"])
        if sha256(path) != item["output_sha256"]:
            raise ValueError("Saved IK output changed; recompute into a new directory")
        episodes[item["name"]] = load(path)
    server = viser.ViserServer(host="example.invalid", port=args.port, label="V6 · xArm7 离线轨迹")
    server.scene.set_up_direction("+z")
    robot = ArmGripperVisual(server, api["ARM"], api["GRIPPER"], "/robot", (160, 183, 208))
    pose_frame(server, "/base_axes", np.eye(4), .12)
    server.scene.add_label("/base_label", "机械臂基座", position=(0., 0., .02))
    server.scene.add_box("/base_plane", dimensions=(1.5, 1.5, .02), position=(.15, 0., -.01),
                         color=(117, 127, 142), opacity=.18)
    target_frame = pose_frame(server, "/selected_target", np.eye(4))
    achieved_frame = pose_frame(server, "/achieved_target", np.eye(4), .04)
    flange_frame = pose_frame(server, "/flange_target", np.eye(4), .075)
    target_label = server.scene.add_label("/target_label", "夹持中点目标", position=(0., 0., 0.))
    flange_label = server.scene.add_label("/flange_label", "法兰目标", position=(0., 0., 0.))
    raw_path = server.scene.add_line_segments("/raw_path", points=np.zeros((1, 2, 3)),
                                             colors=(255, 165, 70), line_width=2.)
    smooth_path = server.scene.add_line_segments("/smoothed_path", points=np.zeros((1, 2, 3)),
                                                colors=(49, 214, 239), line_width=3.)
    flange_path = server.scene.add_line_segments("/flange_path", points=np.zeros((1, 2, 3)),
                                                colors=(200, 132, 255), line_width=2.)
    bad_points = server.scene.add_point_cloud("/failed_targets", points=np.zeros((1, 3)),
                                             colors=(250, 62, 62), point_size=.009, visible=False)
    bones = server.scene.add_line_segments("/current_hand_bones", points=np.zeros((len(HAND_EDGES), 2, 3)),
                                          colors=(245, 216, 134), line_width=2.)
    joints = server.scene.add_point_cloud("/current_hand_joints", points=np.zeros((21, 3)),
                                          colors=(248, 211, 106), point_size=.003)
    selected = server.scene.add_point_cloud("/source_target_point", points=np.zeros((1, 3)),
                                            colors=(49, 214, 239), point_size=.01)
    zed_frame, zed_label = None, None
    with server.gui.add_folder("数据与播放", expand_by_default=True):
        episode = server.gui.add_dropdown("Demo", options=tuple(episodes), initial_value=next(iter(episodes)))
        slider = server.gui.add_slider("源帧行号", min=0, max=1, step=1, initial_value=0)
        play = server.gui.add_button("播放虚拟机械臂")
        speed = server.gui.add_slider("速度", min=.1, max=2., step=.1, initial_value=.5)
        show_raw = server.gui.add_checkbox("显示原始 V6 轨迹（橙色）", initial_value=True)
        show_hand = server.gui.add_checkbox("显示当前帧融合骨架", initial_value=True)
        show_axes = server.gui.add_checkbox("显示目标／FK姿态坐标轴", initial_value=True)
        show_flange = server.gui.add_checkbox("显示法兰轨迹与当前坐标轴（紫色）", initial_value=True)
        status = server.gui.add_markdown("")
        server.gui.add_markdown("青色：已保存的平滑 V6 夹持中点轨迹。橙色：原始 V6。"
                                "紫色：动态夹爪工具补偿后的法兰轨迹。"
                                "\n\n机器人沿完整 URDF 的离线逆解播放，夹爪按已保存 0/1 开合。"
                                "模型无有效逆解时隐藏并标红目标点。"
                                "\n\nV6 开合切换帧保持夹持中点位姿；URDF 指尖中点距法兰在打开／关闭时为 "
                                "162.14／174.49 mm，法兰因此补偿约 12.35 mm。"
                                "\n\n这是几何预览；未检查自碰撞、接触或实机动态。z=0 平面仅作基座参考。")
    lock = threading.RLock()
    state = dict(playing=False, source_time=0., episode=None, row=None)

    @server.on_client_connect
    def connect(client):
        client.camera.position = (1.15, -1.15, .9)
        client.camera.look_at = (.3, 0., .25)

    @play.on_click
    def toggle(_):
        with lock:
            data = episodes[episode.value]
            state["playing"] = not state["playing"]
            if state["playing"] and slider.value == len(data["time_s"]) - 1:
                slider.value = 0
            state["source_time"] = float(data["time_s"][int(slider.value)])
            play.label = "暂停" if state["playing"] else "播放虚拟机械臂"

    @slider.on_update
    def seek(event):
        # Browser scrubbing pauses. Programmatic playback updates keep running.
        if event.client is not None:
            with lock:
                state["playing"] = False
                state["source_time"] = float(episodes[episode.value]["time_s"][int(slider.value)])
                play.label = "播放虚拟机械臂"

    previous = time.monotonic()
    print(f"Offline URDF viewer: http://127.0.0.1:{server.get_port()}/", flush=True)
    try:
        while True:
            now = time.monotonic()
            dt, previous = now - previous, now
            with lock:
                name = str(episode.value)
                data = episodes[name]
                if name != state["episode"]:
                    state.update(episode=name, row=None, playing=False, source_time=float(data["time_s"][0]))
                    play.label = "播放虚拟机械臂"
                    slider.max = len(data["time_s"]) - 1
                    slider.value = 0
                    points = data["T_base_virtual_hand"][:, :3, 3]
                    smooth_path.points = np.stack([points[:-1], points[1:]], axis=1)
                    flange_points = data["T_base_flange"][:, :3, 3]
                    flange_path.points = np.stack([flange_points[:-1], flange_points[1:]], axis=1)
                    has_raw = "T_base_virtual_hand_raw" in data
                    if has_raw:
                        points_raw = data["T_base_virtual_hand_raw"][:, :3, 3]
                        raw_path.points = np.stack([points_raw[:-1], points_raw[1:]], axis=1)
                    show_raw.disabled = not has_raw
                    bad = points[~data["ik_valid"]]
                    bad_points.visible = len(bad) > 0
                    if len(bad): bad_points.points = bad
                    if zed_frame is not None: zed_frame.visible = zed_label.visible = False
                    if "T_base_zed" in data:
                        pose = data["T_base_zed"]
                        if zed_frame is None:
                            zed_frame = pose_frame(server, "/zed_axes", pose, .1)
                            zed_label = server.scene.add_label("/zed_label", "ZED 左目光学坐标", position=pose[:3, 3])
                        else:
                            update_frame(zed_frame, pose)
                            zed_label.position = pose[:3, 3]
                            zed_frame.visible = zed_label.visible = True
                if state["playing"]:
                    state["source_time"] = min(float(data["time_s"][-1]), state["source_time"] + dt * float(speed.value))
                    slider.value = int(np.searchsorted(data["time_s"], state["source_time"], side="right") - 1)
                    if state["source_time"] >= data["time_s"][-1]:
                        state["playing"] = False
                        play.label = "播放虚拟机械臂"
                row = int(slider.value)
                raw_path.visible = bool(show_raw.value) and "T_base_virtual_hand_raw" in data
                bones.visible = joints.visible = bool(show_hand.value)
                target_frame.visible = bool(show_axes.value)
                achieved_frame.visible = bool(show_axes.value) and bool(data["ik_valid"][row])
                target_label.visible = bool(show_axes.value)
                flange_frame.visible = flange_path.visible = flange_label.visible = bool(show_flange.value)
                # Every displayed row is an exact source endpoint: no joint or
                # grasp interpolation that could obscure a V6 transition hold.
                if row != state["row"]:
                    state["row"] = row
                    valid = bool(data["ik_valid"][row])
                    robot.show_visual = valid
                    if valid:
                        robot.update_cfg(data["joints_rad"][row], int(data["grasp_state"][row]))
                    update_frame(target_frame, data["T_base_virtual_hand"][row])
                    update_frame(achieved_frame, data["T_base_virtual_hand_achieved"][row])
                    update_frame(flange_frame, data["T_base_flange"][row])
                    target_label.position = data["T_base_virtual_hand"][row, :3, 3]
                    flange_label.position = data["T_base_flange"][row, :3, 3]
                    bones.points = data["hand_keypoints_base_m"][row][HAND_EDGES]
                    joints.points = data["hand_keypoints_base_m"][row]
                    selected.points = data["T_base_virtual_hand"][row, None, :3, 3]
                    closure = int(data["grasp_state"][row])
                    label = "关闭" if closure else "打开"
                    status.content = (f"**源帧 {int(data['frame_index'][row])} · {data['time_s'][row]:.3f} s · 夹爪 {closure}（{label}）**"
                                      f"\n\n离线 IK：{'有效' if valid else '**失败**'}；"
                                      f"独立 FK 误差 {data['position_error_mm'][row]:.4f} mm / "
                                      f"{data['rotation_error_deg'][row]:.4f}°。"
                                      f"\n\n已保存标签未修改。完整有效帧 {int(data['ik_valid'].sum())}/{len(data['time_s'])}。")
            time.sleep(.02)
    finally:
        server.stop()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ego-root", type=Path, default=Path("/home/operator/Ego"))
    parser.add_argument("--targets-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--episode-names", nargs="+", default=list(DEFAULT_EPISODES))
    parser.add_argument("--seed-count", type=int, default=16)
    parser.add_argument("--port", type=int, default=8887)
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--replay", action="store_true", help="Display existing saved IK without solving again")
    args = parser.parse_args(argv)
    if args.seed_count < 1:
        parser.error("--seed-count must be positive")
    api = dependencies(args.ego_root)
    if args.replay:
        report = json.loads((args.output / "report.json").read_text(encoding="utf-8"))
        if report.get("simulation_only") is not True:
            raise ValueError("Only a saved offline diagnostic report can be replayed")
    else:
        report = prepare(args, api)
    if not args.prepare_only:
        serve(args, api, report)


if __name__ == "__main__":
    main()
