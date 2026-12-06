"""Run the previous paired native Stack fixtures with a verified checkpoint."""
import os
import sys
from types import SimpleNamespace

import numpy as np
import torch

import native_stack49 as legacy
from setting2000 import budget, verified_checkpoint
from virtual2000 import load_ours


def trained(args):
    phase = os.environ.get("EGO2000_PHASE", "final")
    weight, _ = verified_checkpoint("stack", args.method, phase)
    epoch, _ = budget("stack", phase)
    if args.method == "humanego":
        legacy.checkpoint = lambda task, method: weight
        result = legacy.trained_policy(args)
        result.epoch = epoch
        return result
    import evaluate_stack_flow as flow

    torch.set_float32_matmul_precision("high")
    saved, policy, cfg = load_ours("stack", phase, weight)
    stats = tuple(np.asarray(saved["stats"]["pos"][key], dtype=np.float32) for key in ("mean", "std"))
    return SimpleNamespace(checkpoint=weight, epoch=epoch, policy=policy, module=flow, cfg=cfg,
                           stats=stats, fps=flow.FPS, batch=flow.SOLVER_BATCH)


if __name__ == "__main__":
    robot = sys.argv[sys.argv.index("--robot") + 1]
    if robot == "piper":
        from piper49 import register

        register()
    elif robot == "arx_r5":
        from arx_r5 import register

        register(legacy.REPO / "arx_r5_assets_20261201")
    evaluator = legacy.evaluator
    evaluator.ROBOTS = ("xarm7", "arx_r5", "panda", "piper")
    evaluator.policy_for = trained
    evaluator.main()
