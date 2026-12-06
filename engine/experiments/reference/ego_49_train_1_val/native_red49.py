"""Reuse the native Red SR100 adapter with the matched replay manifest."""
import importlib.util
import sys

from cache49 import attach, reuse_padding
from setting49 import PAPER_RUNTIME, RED_CODE

robot = sys.argv[sys.argv.index("--robot") + 1]
if robot == "piper":
    from piper49 import register

    register()
source = RED_CODE / "arx_r5_virtual_gripper_20261202/evaluate_native_red.py"
spec = importlib.util.spec_from_file_location("red_sr100_shared", source)
evaluator = importlib.util.module_from_spec(spec)
spec.loader.exec_module(evaluator)
sys.path.append(str(PAPER_RUNTIME))
evaluator.R5_NAME = robot
args = evaluator.arguments()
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
