"""Reuse the native Red SR100 adapter with the matched replay manifest."""
import os
import sys

from cache49 import attach, reuse_padding
from setting2000 import PAPER_RUNTIME, RED_CODE, budget, verified_checkpoint

robot = sys.argv[sys.argv.index("--robot") + 1]
if robot == "piper":
    from piper49 import register

    register()
import red_adapter_retest as evaluator
sys.path.append(str(PAPER_RUNTIME))
evaluator.R5_NAME = robot
args = evaluator.arguments()
phase = os.environ.get("EGO2000_PHASE", "final")
weight, _ = verified_checkpoint("red", args.method, phase)
if args.checkpoint != weight:
    raise ValueError("Unexpected Red checkpoint argument")
evaluator.OURS_EPOCH = budget("red", phase)[0]
if args.method == "humanego":
    import preprocess

    preprocess.__path__.append("/opt/ego2multi/workspace/code/HumanEgo/repo/preprocess")
    # Resolve the native controller before the paper modules extend sys.path.
    import native_red

    sys.path.insert(0, str(RED_CODE / "sr100_20261201"))
    import evaluate_red_humanego as paper

    original = paper.ICTPolicy

    def cached_policy(*values, **options):
        policy = original(*values, **options)
        attach(policy.model)
        return policy

    paper.ICTPolicy = cached_policy
else:
    import two_view_policy
    from eval_camera_mix import FixedBatchVelocity, SOLVER_BATCH

    class CachedMarkerICT(two_view_policy.TwoHeadMarkerICT):
        def __init__(self, cfg):
            super().__init__(cfg)
            attach(self)

    two_view_policy.TwoHeadMarkerICT = CachedMarkerICT
    reuse_padding(FixedBatchVelocity, SOLVER_BATCH)
evaluator.run(args)
