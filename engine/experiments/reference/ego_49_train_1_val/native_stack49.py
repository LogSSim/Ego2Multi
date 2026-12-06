"""Use the certified Stack test fixtures with the new 49/1 checkpoints."""
from types import SimpleNamespace
import sys

import numpy as np
import torch

import evaluate_native_stack as evaluator
from cache49 import attach, reuse_padding
from select49 import sha
from setting49 import REPO, checkpoint, task_data


def trained_policy(args):
    weight = checkpoint("stack", args.method)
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

        torch.set_float32_matmul_precision("highest")
        torch.manual_seed(0)
        policy = paper.ICTPolicy({"ckpt": str(weight), "num_inference_steps": 20}, device="cuda")
        if policy.sides != ["left"] or policy.frame_mode != "camera_frame":
            raise ValueError("Unexpected HumanEgo architecture")
        attach(policy.model)
        return SimpleNamespace(checkpoint=weight, epoch=48, policy=policy, module=paper, episode=Episode,
                               fps=paper.CONTROL_HZ, batch=paper.SOLVER_BATCH)

    import evaluate_stack_flow as flow

    saved = torch.load(weight, map_location="cpu", weights_only=True)
    config = saved["experiment"]
    if (config["embodiment_conditioning"], config["data_manifest_sha256"], saved["epoch"]) != (
            "free_gripper_one_hot_v1", sha(task_data("stack") / "manifest.json"), 48):
        raise ValueError("Wrong source or weights for the matched Stack 49/1 benchmark")
    cfg = SimpleNamespace(**saved["cfg"])
    policy = flow.TwoHeadMarkerICT(cfg).to(cfg.device).eval()
    policy.load_state_dict(saved["model"], strict=True)
    stats = tuple(np.asarray(saved["stats"]["pos"][key], dtype=np.float32) for key in ("mean", "std"))
    torch.set_float32_matmul_precision("high")
    attach(policy)
    reuse_padding(flow.FixedBatchVelocity, flow.SOLVER_BATCH)
    return SimpleNamespace(checkpoint=weight, epoch=48, policy=flow.FixedBatchVelocity(policy).eval(),
                           module=flow, cfg=cfg, stats=stats, fps=flow.FPS, batch=flow.SOLVER_BATCH)


if __name__ == "__main__":
    robot = sys.argv[sys.argv.index("--robot") + 1]
    if robot == "piper":
        from piper49 import register

        register()
    elif robot == "arx_r5":
        from arx_r5 import register

        register(REPO / "arx_r5_assets_20261201")
    evaluator.ROBOTS = ("xarm7", "arx_r5", "panda", "piper")
    evaluator.policy_for = trained_policy
    evaluator.main()
