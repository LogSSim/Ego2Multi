"""Run Red R5 checkpoints on the frozen Setting 1 bank."""
import argparse
from contextlib import ExitStack
import inspect
import os
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import patch

import eval_lemon_transfer_h20 as paired
from eval_red_setting1_retest_v6 import ARX, arx_robot


def run(args, adapter=None):
    import cv2
    import torch

    import eval_training_region_red as official
    import replay_block
    from setting49 import LEMON_CODE

    control_source = Path(inspect.getsourcefile(official.native_red.NativeRedRig.configure_hand))
    if control_source != LEMON_CODE / "eval_embodiment.py":
        raise ValueError(f"Unexpected native controller {control_source}")
    rig = arx_robot(official).NativeRedRig
    if Path(inspect.getsourcefile(rig.configure_hand)) != control_source:
        raise ValueError("ARX R5 controller differs from the paired evaluator")
    sys.path.insert(0, str(official.SR100))
    import evaluate_red_flow as flow
    import red100_placements

    box = official.OUT / "lemon_stack_diagnosis_20261203/training_region/red"
    bank = box / "red100.json"
    placements = paired.read_json(bank)["placements"]
    model_index = args.arx_cache / "resets.json"
    model_receipt = paired.read_json(model_index)
    geometry = official.RED_OUT / "arx_r5_20261201/control/geometry.json"
    if model_receipt["placements_sha256"] != paired.sha256(bank) or model_receipt["geometry_sha256"] != paired.sha256(geometry):
        raise ValueError("ARX R5 frozen reset receipt differs from this bank")
    if any(paired.sha256(Path(name)) != sha for name, sha in model_receipt["model_sha256"].items()):
        raise ValueError("Certified native model changed")

    pick = list(range(args.first, args.stop))
    if args.pilot:
        pick = [i for i in pick if i % 20 in (6, 14)]
    if not pick or not 0 <= args.first < args.stop <= len(placements) == 100:
        raise ValueError("Expected one or more of the 100 frozen placements")
    selected = set(pick)
    checkpoint = official.weight("red", "free", args.method)
    out = paired.output_root(args.output)
    out.mkdir(parents=True, exist_ok=False)
    os.chdir(out)
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    torch.manual_seed(0)
    if args.method == "humanego":
        import preprocess
        preprocess.__path__.append(str(official.CODE.parent / "repo/preprocess"))

    def plan(*values):
        return [row for row in red100_placements.trial_plan(*values) if row[0] in selected]

    config = SimpleNamespace(
        setting="free", method=args.method, robot=ARX, condition=args.condition, placements=bank,
        old=official.RED_OLD, new=official.RED_NEW, geometry=geometry, models=args.arx_cache,
        native_manifest=official.base("red", "free") / "marker/manifest.json",
        manifest=official.RED_DATA / "replays_scale_matched/manifest.json", menagerie=official.MENAGERIE,
        calibration=official.CAL, reference_scene=official.SCENE / "reconstruction.json",
        layout="fix_right" if args.method == "ours" else "fix", disable_right_depth=False,
        preflight=False, trial_start=args.first, trial_stop=args.stop, out=out, checkpoint=checkpoint,
    )
    with ExitStack() as edits:
        edits.enter_context(patch.object(official.native_red, "NativeRedRig", rig))
        edits.enter_context(patch.object(flow, "trial_plan", plan))
        if args.method == "humanego":
            import evaluate_red_humanego as paper
            edits.enter_context(patch.object(paper, "trial_plan", plan))
        if adapter is not None:
            edits.enter_context(adapter.install(flow, replay_block))
        official.run(config)
    trials = paired.read_json(out / "trials.json")
    summary = paired.read_json(out / "summary.json")
    if [row["episode"] for row in trials] != [placements[i]["id"] for i in pick]:
        raise ValueError("Red evaluation returned unexpected placement IDs")
    metrics = ("success", "lifted", "two_finger_contact", "gripper_table_contact", "contacted_bowl", "placed_stable")
    counts = {field: sum(bool(row[field]) for row in trials) for field in metrics}
    if counts["success"] != summary["successes"]:
        raise ValueError("Red summary and per-trial success differ")
    receipt = {
        "task": "red", "setting": "free", "robot": ARX, "method": args.method, "condition": args.condition,
        "variant": "native_baseline" if adapter is None else adapter.VARIANT,
        "checkpoint_sha256": paired.sha256(checkpoint), "placements_sha256": paired.sha256(bank),
        "reset_models_sha256": paired.sha256(model_index), "geometry_sha256": paired.sha256(geometry),
        "controller_source_sha256": paired.sha256(control_source), "runner_source_sha256": paired.sha256(Path(__file__)),
        "adapter": None if adapter is None else adapter.provenance(),
        "trial_indices": pick, "trials_sha256": paired.sha256(out / "trials.json"),
        "trials": len(trials), "counts": counts, "policy_views": config.layout,
    }
    paired.write_json(out / "receipt.json", receipt)
    print(receipt, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("method", choices=("humanego", "marker_single", "ours"))
    parser.add_argument("condition", choices=("fixed", "moved", "fixed_screen", "fixed_black"))
    parser.add_argument("--arx-cache", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--first", type=int, default=0)
    parser.add_argument("--stop", type=int, default=100)
    parser.add_argument("--pilot", action="store_true")
    args = parser.parse_args()
    if args.method == "ours":
        if args.condition != "fixed":
            parser.error("ARX R5 motion calibration uses the fixed unobstructed condition")
        import red_arx_setting1_adapter as adapter
    else:
        adapter = None
    run(args, adapter)


if __name__ == "__main__":
    main()
