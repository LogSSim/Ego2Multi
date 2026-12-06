"""Use the native benchmark evaluator with an adapted policy or official R5 assets."""

import argparse
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

import evaluate_native_stack as benchmark
from evaluate_native_stack import load
from transport import digest


def adapted_policy(args, work):
    gate_hash = digest(work / "replay_gate.json")
    assert load(work / "replay_gate.json")["training_qualified"]
    if args.method == "humanego":
        import evaluate_stack_humanego as paper
        from eval_humanego_paper import NativeArm

        class Episode(paper.Episode):
            def __init__(self, env, trial, name):
                super().__init__(env, trial, name)
                self.arm = NativeArm(env, trial, self.front.camera_from_world)
                self.controller = paper.SimController({"left": self.arm}, paper.CONTROLLER)

            def inputs(self, policy):
                self.env.set_texture(self.trial.texture)
                return super().inputs(policy)

        training = work / "humanego_training"
        note = load(training / "warm_start.json")
        dataset = work / "humanego_input/cam0/dataset.json"
        assert note["dataset_sha256"] == digest(dataset)
        assert load(dataset)["physical_replay_gate_sha256"] == gate_hash
        checkpoint = training / "latest.pt"
        saved = torch.load(checkpoint, map_location="cpu", weights_only=False)
        epoch = saved["epoch"]
        assert epoch == note["epochs"] and saved["cfg"]["epochs"] == epoch
        del saved
        torch.set_float32_matmul_precision("highest")
        torch.manual_seed(0)
        policy = paper.ICTPolicy({"ckpt": str(checkpoint), "num_inference_steps": 20}, device="cuda")
        assert policy.sides == ["left"] and policy.frame_mode == "camera_frame" and not policy.use_done_in_flow
        return SimpleNamespace(checkpoint=checkpoint, epoch=epoch, policy=policy, module=paper,
                               episode=Episode, fps=paper.CONTROL_HZ, batch=paper.SOLVER_BATCH)

    import evaluate_stack_flow as flow
    from red_observations import FREE_GRIPPER

    manifest = work / "ours_input/manifest.json"
    checkpoint = work / "ours_training/policy.pt"
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    config = saved["experiment"]
    assert load(manifest)["replay_gate_sha256"] == gate_hash
    assert config["initialization"] == "warm_start" and config["embodiment_conditioning"] == FREE_GRIPPER
    assert config["data_manifest_sha256"] == digest(manifest) and saved["epoch"] == config["epochs"]
    assert load(work / "ours_training/status.json")["sha256"] == digest(checkpoint)
    cfg = SimpleNamespace(**saved["cfg"])
    policy = flow.TwoHeadMarkerICT(cfg).to(cfg.device).eval()
    policy.load_state_dict(saved["model"], strict=True)
    stats = tuple(np.asarray(saved["stats"]["pos"][k], dtype=np.float32) for k in ("mean", "std"))
    torch.set_float32_matmul_precision("high")
    return SimpleNamespace(checkpoint=checkpoint, epoch=saved["epoch"],
                           policy=flow.FixedBatchVelocity(policy).eval(), module=flow, cfg=cfg, stats=stats,
                           fps=flow.FPS, batch=flow.SOLVER_BATCH)


def main():
    p = argparse.ArgumentParser(add_help=False)
    group = p.add_mutually_exclusive_group(required=True)
    group.add_argument("--fit", type=Path)
    group.add_argument("--r5-assets", type=Path)
    mode, remaining = p.parse_known_args()
    if mode.fit:
        benchmark.policy_for = lambda args: adapted_policy(args, mode.fit)
    else:
        from arx_r5 import register

        register(mode.r5_assets)
        benchmark.ROBOTS = (*benchmark.ROBOTS, "arx_r5")
    sys.argv[1:] = remaining
    benchmark.main()


if __name__ == "__main__":
    main()
