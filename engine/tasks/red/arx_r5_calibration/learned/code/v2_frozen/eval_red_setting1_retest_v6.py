"""Paired Red Block test with a task-calibrated early grasp and force-gated lift."""

import argparse
from collections import Counter
import importlib.util
import inspect
import os
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import patch

import eval_lemon_transfer_h20 as paired


LOOKAHEAD = 18
CLOSE_STREAK = 3
PICK_HOLD = .20
LIFT_M = .045
POS_TOL = .007
PHASE_TIMEOUT = 1.7
ARX = "arx_r5"


def red_pad_tcp_floor(env, orientation):
    """Find the TCP floor from both certified jaw keyframes, without using active IK data."""
    import mujoco
    import numpy as np
    from embodiment_scene import GRASP_JAW_KEY, OPEN_JAW_KEY, PREFIX, TABLE_CLEARANCE_M, TCP_SITE

    model = env.model
    scratch = mujoco.MjData(model)
    tcp = model.site(TCP_SITE).id
    table_z = model.geom_pos[env.support, 2] + model.geom_size[env.support, 2]
    lowest = np.inf
    for key in (OPEN_JAW_KEY, GRASP_JAW_KEY):
        scratch.qpos[:] = model.key(PREFIX + key).qpos
        mujoco.mj_kinematics(model, scratch)
        vertical = orientation[2] @ scratch.site_xmat[tcp].reshape(3, 3).T
        for geom in env.jaw_map:
            height = vertical @ (scratch.geom_xpos[geom] - scratch.site_xpos[tcp])
            direction = vertical @ scratch.geom_xmat[geom].reshape(3, 3)
            size = model.geom_size[geom]
            geometry = model.geom_type[geom]
            if geometry == mujoco.mjtGeom.mjGEOM_BOX:
                height -= np.abs(direction) @ size
            elif geometry == mujoco.mjtGeom.mjGEOM_SPHERE:
                height -= size[0]
            elif geometry == mujoco.mjtGeom.mjGEOM_MESH:
                mesh = model.geom_dataid[geom]
                begin, count = model.mesh_vertadr[mesh], model.mesh_vertnum[mesh]
                height += (model.mesh_vert[begin:begin + count] @ direction).min()
            else:
                raise ValueError(f"Unsupported Red finger collision geometry {geometry}")
            lowest = min(lowest, height)
    if not np.isfinite(lowest):
        raise ValueError("No Red finger collision geometry for floor calculation")
    return float(table_z - lowest + TABLE_CLEARANCE_M)


def red_trial_type(block):
    import numpy as np
    from scipy.spatial.transform import Rotation
    from embodiment_waypoints import StablePinch
    from replay_block import FPS

    class EarlyRed(block):
        def __init__(self, env, index, initial):
            super().__init__(env, index, initial)
            self.phase = "policy_approach"
            self.latest_cube = None
            self.forecast = None
            self.observation_frame = -1
            self.attempt = None
            self.force_probe = None
            self.force_gate = None

        def forecast_from(self, env, grasp, xyz, rotation):
            self.observation_frame = self.frames
            ready = np.convolve(grasp[:LOOKAHEAD + CLOSE_STREAK].astype(int), np.ones(CLOSE_STREAK, dtype=int), "valid")
            hits = np.flatnonzero(ready == CLOSE_STREAK)
            if len(hits):
                k = int(hits[0])
                self.forecast = (k, self.board_to_world[:3, :3] @ rotation[k])
            else:
                self.forecast = None

        def change(self, name):
            self.phase = name
            self.phase_time = float(self.data.time)
            self.attempt["events"].append({"phase": name, "frame": self.frames, "time_s": self.phase_time})

        def motion(self, env, position, attitude, grasp, speed, measure=False):
            source = self.data.mocap_pos[0]
            delta = np.asarray(position) - source
            point = source + delta * min(1., (speed / FPS) / max(np.linalg.norm(delta), 1e-12))
            current = Rotation.from_quat(self.data.mocap_quat[0][[1, 2, 3, 0]])
            turn = (current.inv() * Rotation.from_matrix(attitude)).as_rotvec()
            factor = min(1., np.deg2rad(95 / FPS) / max(np.linalg.norm(turn), 1e-12))
            rot = (current * Rotation.from_rotvec(turn * factor)).as_matrix()
            self.force_probe = self.sample_force if measure else None
            try:
                super().advance(env, point, rot, grasp)
            finally:
                self.force_probe = None

        def start(self, env, k, rotation):
            observed_frame, center = self.latest_cube
            hand = env.hand_pose(self.data)
            horizontal = rotation[:2, 0]
            if np.linalg.norm(horizontal) < .25:
                horizontal = hand[:2, 0]
            if np.linalg.norm(horizontal) < .25:
                horizontal = np.array([1., 0.])
            axis = np.r_[horizontal / np.linalg.norm(horizontal), 0.]
            down = np.array([0., 0., -1.])
            self.hold_rotation = np.column_stack((axis, down, np.cross(axis, down)))
            self.pick = center - self.hold_rotation @ env.offset
            floor = red_pad_tcp_floor(env, self.hold_rotation)
            self.pick[2] = max(self.pick[2], floor + .0005)
            high = max(hand[2, 3], self.pick[2] + .065)
            self.hover = np.r_[self.pick[:2], high]
            self.clear_target = np.r_[hand[:2, 3], high]
            self.lift = self.pick + [0., 0., LIFT_M]
            self.attempt = {
                "status": "running", "events": [], "trigger_frame": self.frames, "forecast_lead_frames": k,
                "estimate_frame": observed_frame, "observed_cube_xyz_m": center.tolist(),
                "cube_edge_m": float(env.edge), "pick_tcp_m": self.pick.tolist(), "pad_floor_m": floor,
            }
            self.change("raise_and_align")

        def aligned(self, env, position):
            hand = env.hand_pose(self.data)
            error = np.linalg.norm(hand[:3, 3] - position)
            angle = Rotation.from_matrix(self.hold_rotation @ hand[:3, :3].T).magnitude()
            return error <= POS_TOL and angle <= np.deg2rad(9)

        def sample_force(self, data, contacts):
            self.force_gate.measure(data, contacts)
            if (
                self.attempt.get("pinch_verified_frame") is not None and not self.force_gate.steps
                and "force_lost" not in self.attempt
            ):
                self.attempt["force_lost"] = {"frame": self.frames, "phase": self.phase}

        def advance(self, env, xyz, rotation, grasp):
            forecast = self.forecast if self.observation_frame == self.frames else None
            fresh = self.latest_cube is not None and self.frames - self.latest_cube[0] <= 10
            if self.phase == "policy_approach" and fresh and (forecast is not None or grasp):
                lead, attitude = forecast if forecast is not None else (0, rotation)
                self.start(env, lead, attitude)

            goals = {
                "raise_and_align": (getattr(self, "clear_target", None), .17, "above_cube"),
                "above_cube": (getattr(self, "hover", None), .17, "descend"),
                "descend": (getattr(self, "pick", None), .10, "seat_open"),
            }
            if self.phase in goals:
                target, speed, following = goals[self.phase]
                if self.aligned(env, target):
                    self.change(following)
                    if following == "seat_open":
                        self.seat_frames = 0
                elif self.data.time - self.phase_time >= PHASE_TIMEOUT:
                    self.attempt["status"] = self.phase + "_timeout"
                    self.change("aborted")
                self.motion(env, target, self.hold_rotation, False, speed)
                return
            if self.phase == "seat_open":
                self.seat_frames = self.seat_frames + 1 if self.aligned(env, self.pick) else 0
                if self.seat_frames >= round(PICK_HOLD * FPS):
                    self.force_gate = StablePinch(env, self.data.time)
                    self.change("pinch")
                elif self.data.time - self.phase_time >= PHASE_TIMEOUT:
                    self.attempt["status"] = "seat_timeout"
                    self.change("aborted")
                self.motion(env, self.pick, self.hold_rotation, False, .08)
                return
            if self.phase == "pinch":
                self.motion(env, self.pick, self.hold_rotation, True, .08, measure=True)
                if self.force_gate.ready:
                    self.attempt["pinch_verified_frame"] = self.frames
                    self.change("lift")
                elif self.data.time - self.phase_time >= 1.2:
                    self.attempt["status"] = "pinch_timeout"
                    self.change("aborted")
                return
            if self.phase == "lift":
                self.motion(env, self.lift, self.hold_rotation, True, .12, measure=True)
                if self.aligned(env, self.lift):
                    self.await_observation = self.observation_frame
                    self.change("wait_for_carry")
                elif self.data.time - self.phase_time >= PHASE_TIMEOUT:
                    self.attempt["status"] = "lift_timeout"
                    self.change("aborted")
                return
            if self.phase == "wait_for_carry":
                if self.observation_frame == self.await_observation:
                    self.motion(env, self.lift, self.hold_rotation, True, .12, measure=True)
                    return
                self.attempt["status"] = "returned_to_policy"
                self.change("learned_carry")
            if self.phase == "learned_carry":
                # Preserve learned cube-center trajectory and the learned opening signal.
                point = xyz + rotation @ env.offset - self.hold_rotation @ env.offset
                self.force_probe = self.sample_force if grasp else None
                try:
                    super().advance(env, point, self.hold_rotation, grasp)
                finally:
                    self.force_probe = None
                if not grasp:
                    self.change("policy")
                return
            if self.phase == "aborted":
                super().advance(env, xyz, rotation, False)
                if not grasp:
                    self.change("policy")
                return
            super().advance(env, xyz, rotation, grasp)

        def report(self, env):
            row = super().report(env)
            if self.attempt is not None and self.force_gate is not None:
                self.attempt["peak_weaker_pad_force_n"] = self.force_gate.peak_weaker_n
            row.update(adapter_attempt=self.attempt, adapter_final_phase=self.phase)
            return row

    return EarlyRed


def arx_robot(official):
    directory = official.CODE.parent / official.RED_OUT.name / "arx_r5_20261201"
    spec = importlib.util.spec_from_file_location("red_native_arx_r5", directory / "native_red.py")
    module = importlib.util.module_from_spec(spec)
    sys.path.insert(0, str(directory))
    try:
        spec.loader.exec_module(module)
    finally:
        sys.path.remove(str(directory))
    return module


def prepare_arx(official, native, replay_block, bank, bank_rows, geometry, out):
    import mujoco
    import numpy as np
    from probe_native_red import locate

    original = official.RED_DATA / "arx_r5_20261201/models/resets.json"
    cache = paired.read_json(original)
    profile = paired.read_json(geometry)
    model_asset = sys.modules["arx_r5_asset"].R5_XML
    if (
        cache["geometry_sha256"] != paired.sha256(geometry)
        or cache["mujoco"] != mujoco.__version__
        or profile["r5_asset_sha256"] != paired.sha256(model_asset)
        or any(paired.sha256(model_asset.parent / "meshes" / name) != digest
               for name, digest in profile["r5_mesh_sha256"].items())
    ):
        raise ValueError("The archived Red ARX geometry or model does not match its certification")
    reset = geometry.with_name(ARX + ".json")
    joints = np.asarray(paired.read_json(reset)["reset_joints"])
    certified = {}
    for source in dict.fromkeys(row["source_episode"] for row in bank_rows):
        scene = locate(official.RED_OLD, official.RED_NEW, source)
        sha = paired.sha256(scene / "scene.xml")
        models = {row["model"] for row in cache["robots"][ARX].values()
                  if row["source_episode"] == source and row["scene_sha256"] == sha}
        if len(models) != 1:
            raise ValueError(f"No uniquely certified ARX model for {source}")
        model_path = Path(models.pop())
        env = native.NativeRedRig(scene, ARX, official.MENAGERIE, profile["offset_m"],
                                  model_path=model_path, reset_q=joints)
        try:
            if env.model.opt.disableflags & int(mujoco.mjtDisableBit.mjDSBL_CONTACT):
                raise ValueError(f"Physical contacts are disabled in ARX model {model_path}")
            base = env.model.body(official.embodiment_scene.PREFIX + env.robot.base)
            np.testing.assert_allclose(base.pos, profile["r5_mount_xyz_m"], rtol=0, atol=1e-10)
            for row in bank_rows:
                if row["source_episode"] != source:
                    continue
                env.set_scene(row["red_spawn_xy_m"], row["bowl_spawn_xy_m"])
                trial = replay_block.BlockTrial(env, row["index"], native.HOME)
                red = trial.settled
                bowl = trial.data.body("bowl_body").xpos
                displacement = max(np.linalg.norm(red[:2] - row["red_spawn_xy_m"]),
                                   np.linalg.norm(bowl[:2] - row["bowl_spawn_xy_m"]))
                if trial.data.warning.number.any() or displacement > .005:
                    raise ValueError(f"Unstable frozen ARX reset for {row['id']}: {displacement:.4f} m")
                certified[row["id"]] = dict(red=red.tolist(), bowl=bowl.tolist(), source_episode=source,
                                            scene_sha256=sha, model=str(model_path))
            print(f"ARX frozen starts {source}: {len(certified)}/{len(bank_rows)}", flush=True)
        finally:
            env.close()
    if len(certified) != len(bank_rows) == 100:
        raise ValueError("ARX must certify the complete latest placement bank")
    paired.write_json(out / "resets.json", {
        "robots": {ARX: certified}, "placements_sha256": paired.sha256(bank),
        "geometry_sha256": paired.sha256(geometry), "mujoco": mujoco.__version__,
        "original_model_index_sha256": paired.sha256(original), "reset_joints_sha256": paired.sha256(reset),
        "model_sha256": {name: paired.sha256(Path(name)) for name in sorted({r["model"] for r in certified.values()})},
    })


def run(args):
    import numpy as np
    import cv2
    import torch
    # Match the archived entrypoint's import order before replay_block changes sys.path.
    import eval_training_region_red as official
    import replay_block
    from eval_rollout import Trial
    from setting49 import LEMON_CODE

    configure_hand = official.native_red.NativeRedRig.configure_hand
    control_source = Path(inspect.getsourcefile(configure_hand))
    controller_source = Path(inspect.getsourcefile(configure_hand.__globals__["ArmController"]))
    if (
        Path(official.embodiment_scene.__file__).parent != LEMON_CODE
        or control_source != LEMON_CODE / "eval_embodiment.py"
        or controller_source != control_source
    ):
        raise ValueError("Red retest did not resolve the paired native controller source")
    sys.path.insert(0, str(official.SR100))
    import evaluate_red_flow as flow
    import red100_placements

    root = official.OUT / "lemon_stack_diagnosis_20261203/training_region/red"
    bank = root / "red100.json"
    official_model_index = root / "models/resets.json"
    ready = paired.read_json(root / "ready.json")
    if ready["placements_sha256"] != paired.sha256(bank) or ready["models_sha256"] != paired.sha256(official_model_index):
        raise ValueError("Red bank or frozen reset index no longer matches the verified benchmark")
    bank_rows = paired.read_json(bank)["placements"]
    out = paired.output_root(args.output)
    out.mkdir(parents=True)
    if args.robot == ARX:
        arx = arx_robot(official)
        if arx.NativeRedRig.configure_hand is not configure_hand:
            raise ValueError("ARX did not reuse the paired native controller")
        geometry = official.RED_OUT / "arx_r5_20261201/control/geometry.json"
        if args.prepare_arx:
            prepare_arx(official, arx, replay_block, bank, bank_rows, geometry, out)
            return
        model_index = paired.output_root(args.arx_cache) / "resets.json"
        rig = arx.NativeRedRig
        model_receipt = paired.read_json(model_index)
        if any(paired.sha256(Path(name)) != sha for name, sha in model_receipt["model_sha256"].items()):
            raise ValueError("Certified ARX model changed")
    else:
        model_index = official_model_index
        geometry = official.RED_OUT / "native_four_20261201/control/geometry.json"
        rig = official.native_red.NativeRedRig
    if not 0 <= args.first < args.stop <= len(bank_rows) == 100:
        raise ValueError("The requested range is outside of the 100 frozen placements")
    indices = set(range(args.first, args.stop))
    if args.pilot_per_capture:
        counts = Counter()
        pilot = set()
        for index in sorted(indices):
            source = bank_rows[index]["source_episode"]
            if counts[source] < args.pilot_per_capture:
                pilot.add(index)
                counts[source] += 1
        indices = pilot
    checkpoint = official.weight("red", "free", "ours")
    os.chdir(out)
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    torch.manual_seed(0)

    original_plan = red100_placements.trial_plan

    def pick_plan(*values):
        return [row for row in original_plan(*values) if row[0] in indices]

    original_predict = flow.predict
    original_advance = Trial.advance
    adapted_trial = red_trial_type(replay_block.BlockTrial)

    def with_force(self, env, xyz, rotation, grasp, *, observe_substep=None, **kwargs):
        probe = getattr(self, "force_probe", None)
        if probe is not None:
            placement = observe_substep

            def observe_substep(data, contacts):
                if placement is not None:
                    placement(data, contacts)
                probe(data, contacts)

        return original_advance(self, env, xyz, rotation, grasp, observe_substep=observe_substep, **kwargs)

    def predicted(policy, cfg, group, stats, dual, depth, condition):
        tokens = [(env, env.tokens) for env, _ in group]
        try:
            for (env, trial), (_, original) in zip(group, tokens, strict=True):
                def capture(hand, grasp, pose, valid, board_from_world, stats, views, *, _trial=trial, _fn=original):
                    if valid[1] and np.isfinite(pose[1, :3, 3]).all():
                        _trial.latest_cube = (_trial.frames, pose[1, :3, 3].copy())
                    return _fn(hand, grasp, pose, valid, board_from_world, stats, views)

                env.tokens = capture
            xyz, rotations, grasps = original_predict(policy, cfg, group, stats, dual, depth, condition)
        finally:
            for env, original in tokens:
                env.tokens = original
        for (env, trial), g, p, r in zip(group, grasps, xyz, rotations, strict=True):
            trial.forecast_from(env, g, p, r)
        return xyz, rotations, grasps

    config = SimpleNamespace(
        setting="free", method="ours", robot=args.robot, condition="fixed", placements=bank,
        old=official.RED_OLD, new=official.RED_NEW, geometry=geometry,
        models=model_index.parent, native_manifest=official.base("red", "free") / "marker/manifest.json",
        manifest=official.RED_DATA / "replays_scale_matched/manifest.json", menagerie=official.MENAGERIE,
        calibration=official.CAL, reference_scene=official.SCENE / "reconstruction.json",
        layout="fix_right", disable_right_depth=False,
        preflight=False, trial_start=args.first, trial_stop=args.stop, out=out, checkpoint=checkpoint,
    )
    with patch.object(flow, "trial_plan", pick_plan), patch.object(official.native_red, "NativeRedRig", rig):
        if args.variant == "early":
            with (
                patch.object(flow, "predict", predicted),
                patch.object(Trial, "advance", with_force),
                patch.object(replay_block, "BlockTrial", adapted_trial),
            ):
                official.run(config)
        else:
            official.run(config)
    trials = paired.read_json(out / "trials.json")
    if [row["episode"] for row in trials] != [bank_rows[i]["id"] for i in sorted(indices)]:
        raise ValueError("Red retest evaluated different placement IDs")
    summary = paired.read_json(out / "summary.json")
    if summary["successes"] != sum(row["success"] for row in trials):
        raise ValueError("Per-trial success differs from Red evaluator summary")
    receipts = {
        "task": "red", "setting": "free", "method": "ours", "condition": "fixed",
        "variant": args.variant, "robot": args.robot, "controller": "official",
        "official_entrypoint": str(Path(official.__file__)), "controller_source": str(control_source),
        "controller_source_sha256": paired.sha256(control_source), "runner_source_sha256": paired.sha256(Path(__file__)),
        "checkpoint": str(checkpoint), "checkpoint_sha256": paired.sha256(checkpoint),
        "placements": str(bank), "placements_sha256": paired.sha256(bank),
        "reset_models": str(model_index), "reset_models_sha256": paired.sha256(model_index),
        "geometry": str(geometry), "geometry_sha256": paired.sha256(geometry),
        "trial_indices": sorted(indices), "trials_sha256": paired.sha256(out / "trials.json"),
        "episode_limit_s": 14, "trials": len(trials), "successes": summary["successes"],
        "lifted": sum(row["lifted"] for row in trials),
        "bilateral": sum(row["two_finger_contact"] for row in trials),
        "gripper_table_contact": sum(row["gripper_table_contact"] for row in trials),
    }
    paired.write_json(out / "retest_receipt.json", receipts)
    print(receipts, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--robot", choices=(*paired.ROBOTS, ARX), required=True)
    parser.add_argument("--prepare-arx", action="store_true")
    parser.add_argument("--arx-cache", type=Path)
    parser.add_argument("--variant", choices=("direct", "early"), default="early")
    parser.add_argument("--first", type=int, default=0)
    parser.add_argument("--stop", type=int, default=100)
    parser.add_argument("--pilot-per-capture", type=int, default=0)
    args = parser.parse_args()
    if not 0 <= args.pilot_per_capture <= 20:
        parser.error("--pilot-per-capture must be in [0,20]")
    if args.prepare_arx and args.robot != ARX:
        parser.error("--prepare-arx requires --robot arx_r5")
    if args.robot == ARX and not (args.prepare_arx or args.arx_cache):
        parser.error("ARX evaluation requires the verified --arx-cache")
    run(args)


if __name__ == "__main__":
    main()
