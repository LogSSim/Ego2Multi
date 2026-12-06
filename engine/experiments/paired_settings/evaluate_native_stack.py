"""Evaluate unchanged stack checkpoints with articulated arms, or resume a cell."""

import argparse
import fcntl
import importlib
import json
from pathlib import Path
from types import SimpleNamespace

import cv2
import mujoco
import numpy as np
import torch

from transport import digest, json_write


ROBOTS = ("xarm7", "aloha2", "panda", "ur5e")
METHODS = ("single_fix", "humanego", "ours")
CONDITIONS = ("fixed", "moved", "fixed_screen", "fixed_black")


def load(path):
    return json.loads(path.read_text())


def policy_for(args):
    training = load(args.source / "evaluation" / "comparison.json")
    if args.method == "humanego":
        paper = importlib.import_module("evaluate_stack_humanego")
        from eval_humanego_paper import NativeArm

        class Episode(paper.Episode):
            def __init__(self, env, trial, name):
                super().__init__(env, trial, name)
                self.arm = NativeArm(env, trial, self.front.camera_from_world)
                self.controller = paper.SimController({"left": self.arm}, paper.CONTROLLER)

            def inputs(self, policy):
                self.env.set_texture(self.trial.texture)
                return super().inputs(policy)

        checkpoint = args.source / "humanego_training" / "latest.pt"
        assert digest(checkpoint) == training["weights_sha256"][args.method]
        saved = torch.load(checkpoint, map_location="cpu", weights_only=False)
        epoch = training.get("epochs", {}).get("humanego", 400)
        assert saved["epoch"] == epoch
        del saved
        torch.set_float32_matmul_precision("highest")
        torch.manual_seed(0)
        policy = paper.ICTPolicy({"ckpt": str(checkpoint), "num_inference_steps": 20}, device="cuda")
        assert policy.sides == ["left"] and policy.frame_mode == "camera_frame" and not policy.use_done_in_flow
        return SimpleNamespace(checkpoint=checkpoint, epoch=epoch, policy=policy, module=paper, episode=Episode,
                               fps=paper.CONTROL_HZ, batch=paper.SOLVER_BATCH)

    import evaluate_stack_flow as flow
    from dual_rgbd import LEGACY_PROTOCOL, PROTOCOL, observe
    from functools import partial

    checkpoint = args.source / "ours_training" / "policy.pt"
    assert digest(checkpoint) == training["weights_sha256"][args.method]
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    experiment = saved["experiment"]
    protocol = load(args.source / "ours_input/manifest.json").get("dual_rgbd_pose")
    if args.method == "ours" and protocol in (LEGACY_PROTOCOL, PROTOCOL):
        flow.observe = partial(observe, protocol=protocol)
    elif protocol not in (None, LEGACY_PROTOCOL, PROTOCOL):
        raise ValueError(f"Unknown stack RGB-D pose protocol {protocol}")
    conditioning = load(args.source / "ours_input/manifest.json")["arm_conditioning"]
    if (experiment["embodiment_conditioning"] != conditioning or saved["epoch"] != 48
            or experiment["data_manifest_sha256"] != digest(args.source / "ours_input/manifest.json")):
        raise ValueError("Unexpected stack checkpoint or training input")
    cfg = SimpleNamespace(**saved["cfg"])
    policy = flow.TwoHeadMarkerICT(cfg).to(cfg.device).eval()
    policy.load_state_dict(saved["model"], strict=True)
    stats = tuple(np.asarray(saved["stats"]["pos"][key], dtype=np.float32) for key in ("mean", "std"))
    torch.set_float32_matmul_precision("high")
    return SimpleNamespace(checkpoint=checkpoint, epoch=48, policy=flow.FixedBatchVelocity(policy).eval(),
                           module=flow, cfg=cfg, stats=stats, fps=flow.FPS, batch=flow.SOLVER_BATCH)


class ScenarioPool:
    def __init__(self, args, bank):
        from native_stack import NativeStackRig
        from stack_policy_env import scene_cameras
        self.items = {}
        for episode, setup in bank["native_models"][args.robot].items():
            path = args.bank.parent / setup["native_model"]
            scene = args.source / "replay" / episode
            if digest(path) != setup["native_model_sha256"] or digest(scene / "scene.xml") != setup["source_scene_sha256"]:
                raise ValueError(f"Failed native scene or capture hash for {episode}")
            model = mujoco.MjModel.from_binary_path(str(path))
            assert model.nq == setup["native_nq"]
            env = NativeStackRig(scene, args.robot, model, scene_cameras(scene, args.calibration, args.reference_scene))
            if getattr(args, "native_training", False):
                from embodiment_tokens import add_arm_token
                standard = env.tokens

                def native_tokens(*values, standard=standard):
                    ict, mask, uv = standard(*values)
                    mask[6] = False
                    ict, mask = add_arm_token(ict, mask, args.robot)
                    return ict, mask, uv

                env.tokens = native_tokens
            env.controller.reset_q = np.asarray(setup["reset_q"])
            env.controller.reference_ik_score = setup["reference_ik_score"]
            self.items[episode] = (env, np.array(setup["initial"]))

    def reset(self, case, args):
        from camera_rig import moved_board
        from evaluate_stack_flow import BOARD_SEED, POLICY_SEED
        from native_stack import create_trial

        environment, initial = self.items[case["source_episode"]]
        trial = create_trial(environment, case, initial)
        if args.method != "humanego":
            trial.rng = np.random.default_rng(POLICY_SEED + 90000 + case["index"])
        environment.data = trial.data
        board = moved_board(BOARD_SEED, case["index"]) if args.condition == "moved" else np.eye(4)
        trial.texture = environment.tabletop.texture_for(board) if args.condition == "moved" else environment.fixed_texture
        environment.set_texture(trial.texture)
        estimate, tags = environment.calibrate()
        trial.board_to_world = estimate
        trial.world_to_board = None if estimate is None else np.linalg.inv(estimate)
        trial.patch = environment.patch(args.condition) if args.condition in ("fixed_screen", "fixed_black") else None
        trial.reset = dict(source_episode=case["source_episode"],
                           board_true=board.tolist(), board_est=None if estimate is None else estimate.tolist(),
                           tag_ids=tags, red_initial_xyz_m=trial.settled.tolist(),
                           green_initial_xyz_m=trial.data.body("green_body").xpos.tolist(),
                           occluder=None if trial.patch is None else dict(box=trial.patch[0], rgb=trial.patch[1]))
        target = case["initial_by_robot"][args.robot]
        for color in ("red", "green"):
            np.testing.assert_allclose(trial.reset[f"{color}_initial_xyz_m"], target[f"{color}_settled_xyz_m"],
                                       atol=1e-9, rtol=0)
        return environment, trial

    def close(self):
        for env, _ in self.items.values():
            env.close()


def solve_flow(args, model, group):
    flow = model.module
    dual = args.method == "ours"
    duration = 14 * model.fps
    for frame in range(0, duration, flow.REPLAN):
        live = [(env, t) for env, t in group if t.board_to_world is not None and not (t.success or t.dropped_off_table)]
        if not live:
            break
        xyz, rotation, grasp = flow.predict(model.policy, model.cfg, live, model.stats, dual, dual, args.condition)
        for i, (env, trial) in enumerate(live):
            transform = trial.board_to_world
            pos = xyz[i] @ transform[:3, :3].T + transform[:3, 3]
            axes = transform[:3, :3] @ rotation[i]
            for j in range(min(flow.REPLAN, duration - frame)):
                trial.advance(env, pos[j], axes[j], grasp[i, j])
                if trial.success or trial.dropped_off_table:
                    break


def solve_humanego(model, group, cases):
    episodes = []
    for (env, trial), case in zip(group, cases, strict=True):
        env.set_texture(trial.texture)
        episodes.append(model.episode(env, trial, case["id"]))
    for _ in range(model.module.TIMEOUT * model.fps):
        active = [item for item in episodes if not (item.trial.success or item.trial.dropped_off_table)]
        if not active:
            break
        for item in active:
            if item.release_reason:
                item.hold_open()
        for visible in (True, False):
            selected = [item for item in active if not item.release_reason and ("obj1" in item.objects) == visible]
            if not selected:
                continue
            predicted = model.module.batch_predict(model.policy, selected)
            for item, trajectory, grasp, done in zip(selected, *predicted):
                item.execute(trajectory, grasp, done)
    return [dict(initial_camera_objects=item.initial_objects, release_reason=item.release_reason,
                 max_grasp_probability=item.max_grasp, max_done_probability=item.max_done) for item in episodes]


def install_flow_texture_binding(flow):
    observe = flow.observe

    def bind(env, trial, *args, **kwargs):
        env.set_texture(trial.texture)
        return observe(env, trial, *args, **kwargs)

    flow.observe = bind


def evaluate(args, bank, cases, model):
    spec = dict(robot=args.robot, method=args.method, condition=args.condition,
                layouts=[c["id"] for c in cases], placements_sha256=digest(args.bank),
                checkpoint_sha256=digest(model.checkpoint), policy_epoch=model.epoch,
                evaluator_sha256=digest(Path(__file__)),
                native_adapter_sha256=digest(Path(__file__).with_name("native_stack.py")))
    meta = args.out / "run.json"
    checkpoint = args.out / "partial_trials.json"
    if meta.is_file() and load(meta) != spec:
        raise ValueError(f"Existing outputs belong to a different run: {args.out}")
    args.out.mkdir(parents=True, exist_ok=True)
    json_write(meta, spec)
    rows = load(checkpoint) if checkpoint.is_file() else []
    assert [r["episode"] for r in rows] == spec["layouts"][:len(rows)]
    for row in rows:
        assert digest(args.out / (row["episode"] + ".npz")) == row["trace_sha256"]
    native = ScenarioPool(args, bank)
    if args.method != "humanego":
        install_flow_texture_binding(model.module)
    try:
        for start in range(len(rows), len(cases), model.batch):
            batch = cases[start:start + model.batch]
            group = [native.reset(case, args) for case in batch]
            extra = [{} for _ in group]
            if args.method == "humanego":
                extra = solve_humanego(model, group, batch)
            else:
                solve_flow(args, model, group)
            next_rows = []
            for case, (env, trial), details in zip(batch, group, extra, strict=True):
                if trial.data.warning.number.any():
                    raise RuntimeError(f"MuJoCo warning for {args.robot}/{case['id']}")
                row = trial.report(env)
                path = args.out / (case["id"] + ".npz")
                qpos = np.asarray(trial.pose_trace)
                command = np.asarray(trial.actions).reshape(-1, 8)
                if not np.isfinite(qpos).all() or not np.isfinite(command).all():
                    raise ValueError(f"Invalid trajectory for {case['id']}")
                np.savez_compressed(path, qpos=qpos, commands=command, fps=model.fps)
                next_rows.append(dict(row, **details, episode=case["id"], reset=trial.reset,
                                      calibrated=trial.board_to_world is not None, observations=trial.obs_log,
                                      trace_sha256=digest(path)))
                env.controller.commanded_joints.pop(id(trial.data), None)
            rows.extend(next_rows)
            json_write(checkpoint, rows)
            progress = dict(trials=len(cases), processed=len(rows), successes=sum(r["success"] for r in rows))
            json_write(args.out / "progress.json", progress)
            print(json.dumps(progress), flush=True)
    finally:
        native.close()
    result = dict(**spec, status="complete", trials=len(rows), successes=sum(row["success"] for row in rows),
                  lifted=sum(row["lifted"] for row in rows), calibrated=sum(row["calibrated"] for row in rows),
                  stable_placement=sum(row["placed_stable"] for row in rows),
                  table_contact=sum(row["gripper_table_contact"] for row in rows),
                  fps=model.fps, right_depth=args.method == "ours",
                  front_depth=(args.method == "ours" and bool(load(args.source/"ours_input/manifest.json").get("dual_rgbd_pose"))))
    json_write(args.out / "trials.json", rows)
    json_write(args.out / "summary.json", result)
    print(json.dumps({k: v for k, v in result.items() if k != "layouts"}), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "bank", "calibration", "reference-scene", "out"):
        p.add_argument("--" + name, required=True, type=Path)
    p.add_argument("--robot", choices=ROBOTS, required=True)
    p.add_argument("--method", choices=METHODS, required=True)
    p.add_argument("--condition", choices=CONDITIONS, required=True)
    p.add_argument("--first", type=int, default=0)
    p.add_argument("--stop", type=int, default=100)
    args = p.parse_args()
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    if args.method == "humanego":
        importlib.import_module("evaluate_stack_humanego")
    # Select the shared Lemon controller before the paper controller imports it.
    importlib.import_module("native_stack")
    bank = load(args.bank)
    manifest = args.source / "ours_input" / "manifest.json"
    assert digest(manifest) == bank["source_manifest_sha256"]
    assert 0 <= args.first < args.stop <= 100 == len(bank["placements"])
    cases = bank["placements"][args.first:args.stop]
    args.out.mkdir(parents=True, exist_ok=True)
    # The baseline can start while Marker-ICT is training. Its cell may also
    # be reached by the full scheduler before that first process finishes.
    with (args.out / "cell.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        done = args.out / "summary.json"
        if done.exists():
            receipt = load(done)
            weights = load(args.source/"evaluation/comparison.json")["weights_sha256"]
            if (receipt["layouts"] != [case["id"] for case in cases]
                    or receipt["trials"] != len(cases) or receipt["placements_sha256"] != digest(args.bank)
                    or receipt["evaluator_sha256"] != digest(Path(__file__))
                    or receipt["checkpoint_sha256"] != weights[args.method]
                    or (receipt["robot"], receipt["method"], receipt["condition"]) != (args.robot, args.method, args.condition)):
                raise ValueError(f"Incompatible completed cell {args.out}")
            return
        evaluate(args, bank, cases, policy_for(args))


if __name__ == "__main__":
    main()
