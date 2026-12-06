"""Evaluate the rebuilt Red Setting 2 cohort on the frozen latest layouts."""

import argparse
from contextlib import ExitStack
import inspect
import os
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import patch

import eval_lemon_transfer_h20 as paired
from eval_red_setting1_aligned import ARX_CACHE, aligned_observation
from eval_red_setting1_retest_v6 import ARX, arx_robot


ROOT = Path('/opt/ego2multi/workspace/others/humanego/setting2_arx_20261203/red')
DATA = Path('/opt/ego2multi/workspace/data/humanego/setting2_arx_20261203/red/four_arx_r5')
ARMS = ('xarm7', 'arx_r5', 'panda', 'ur5e')
OLD_ARMS = ('xarm7', 'aloha2', 'panda', 'ur5e')
MASKED_BRANCH = 'old_four_masked_r5'


def configure_cohort(args, official, paper):
    old = args.cohort == MASKED_BRANCH
    if old:
        if paper:
            raise ValueError('The old masked-R5 cohort is a Marker-ICT diagnostic only')
        checkpoint = official.weight('red', 'four', args.method)
        marker_manifest = official.base('red', 'four') / 'marker/manifest.json'
        if args.checkpoint is not None and args.checkpoint.resolve() != checkpoint.resolve():
            raise ValueError('Old masked-R5 diagnostic must use the exact frozen four-arm checkpoint')
        if args.manifest is not None and args.manifest.resolve() != marker_manifest.resolve():
            raise ValueError('Old masked-R5 diagnostic must use the exact frozen old four-arm manifest')
        model_arms = OLD_ARMS
    else:
        marker_manifest = DATA / 'marker/manifest.json'
        if paper:
            checkpoint = args.checkpoint or ROOT / 'paper/latest.pt'
            paper_manifest = args.manifest or DATA / 'paper/dataset.json'
            paths = (checkpoint.parent / 'paper_ready.json', ROOT / 'paper_ready.json')
            ready = next((path for path in paths if path.is_file()), None)
            if ready is None:
                raise ValueError('New four-body HumanEgo checkpoint is not yet sealed')
            proof = paired.read_json(ready)
            if (tuple(proof['robots']) != ARMS or proof['checkpoint_sha256'] != paired.sha256(checkpoint)
                    or proof['dataset_manifest_sha256'] != paired.sha256(paper_manifest)
                    or proof['raw_marker_manifest_sha256'] != paired.sha256(marker_manifest)):
                raise ValueError('HumanEgo dataset/checkpoint proof differs from the rebuilt four-body cohort')
        else:
            checkpoint = args.checkpoint or ROOT / 'marker/policy.pt'
            marker_manifest = args.manifest or marker_manifest
        model_arms = ARMS

    data = paired.read_json(marker_manifest)
    if tuple(data['robots']) != model_arms or data['training_setting'] != 'four':
        raise ValueError('Red Setting 2 checkpoint corpus has the wrong body cohort')
    if not old and (data['training_cohort'] != 'native_r5_four' or tuple(data['arm_token_order']) != ARMS):
        raise ValueError('Red native ARX corpus must explicitly certify the new four-arm token order')
    return checkpoint.resolve(strict=True), marker_manifest.resolve(strict=True), model_arms


def cohort_tokens(original, robot, model_arms):
    import numpy as np
    from embodiment_tokens import ARM_SLOT

    expected = np.zeros(20, np.float32)
    known = robot in model_arms
    if known:
        expected[[0, 1 + model_arms.index(robot), 19]] = [5., 1., -1.]

    def tokens(self, *args):
        values, mask, uv = original(self, *args)
        if model_arms == OLD_ARMS:
            if not np.array_equal(values[ARM_SLOT], expected) or bool(mask[ARM_SLOT]) != known:
                raise ValueError(f'Frozen Red embodiment token differs for {robot}')
        else:
            # Existing bodies retain their original bits. The rebuilt corpus explicitly
            # assigns the second trained bit to genuine native ARX replays.
            values[ARM_SLOT] = expected
            mask[ARM_SLOT] = known
        return values, mask, uv

    return tokens


def run(args):
    import cv2
    import torch

    import eval_training_region_red as official
    import replay_block
    from setting49 import LEMON_CODE

    sys.path.insert(0, str(official.SR100))
    import evaluate_red_flow as flow
    import red100_placements

    paper = args.method == 'humanego'
    checkpoint, manifest, model_arms = configure_cohort(args, official, paper)
    box = official.OUT / 'lemon_stack_diagnosis_20261203/training_region/red'
    bank = box / 'red100.json'
    bank_sha = paired.sha256(bank)
    rows = paired.read_json(bank)['placements']
    model_index = box / 'models/resets.json'
    known = paired.read_json(box / 'ready.json')
    if known['placements_sha256'] != bank_sha or known['models_sha256'] != paired.sha256(model_index):
        raise ValueError('Published Red latest placement bank or native models have changed')
    if not 0 <= args.first < args.stop <= len(rows) == 100:
        raise ValueError('Invalid Red held-out placement interval')
    if not args.smoke and (args.first % flow.SOLVER_BATCH or (args.stop != 100 and args.stop % flow.SOLVER_BATCH)):
        raise ValueError('Red shard endpoints must preserve the official solver batch boundaries')
    indices = list(range(args.first, args.stop))
    selected = set(indices)
    rig = official.native_red.NativeRedRig
    geometry = official.RED_OUT / 'native_four_20261201/control/geometry.json'
    if args.robot == ARX:
        rig = arx_robot(official).NativeRedRig
        geometry = official.RED_OUT / 'arx_r5_20261201/control/geometry.json'
        model_index = ARX_CACHE / 'resets.json'
        certified = paired.read_json(model_index)
        if certified['placements_sha256'] != bank_sha or certified['geometry_sha256'] != paired.sha256(geometry):
            raise ValueError('ARX R5 reset certification does not match the Red held-out benchmark')
        if any(paired.sha256(Path(name)) != sha for name, sha in certified['model_sha256'].items()):
            raise ValueError('An ARX R5 held-out model changed')
    controller = Path(inspect.getsourcefile(rig.configure_hand))
    if controller != LEMON_CODE / 'eval_embodiment.py':
        raise ValueError('Unexpected native Red arm controller')

    out = paired.output_root(args.out)
    if not out.is_relative_to(ROOT) or out.is_relative_to(ROOT / MASKED_BRANCH) != (args.cohort == MASKED_BRANCH):
        raise ValueError('Use the isolated output authority for the selected Red weight cohort')
    out.mkdir(parents=True)
    os.chdir(out)
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    torch.manual_seed(0)

    def plan(*values):
        return [row for row in red100_placements.trial_plan(*values) if row[0] in selected]

    layout = 'fix_right' if args.method == 'ours' else 'fix'
    config = SimpleNamespace(setting='four', method=args.method, robot=args.robot, condition=args.condition,
                             placements=bank, old=official.RED_OLD, new=official.RED_NEW, geometry=geometry,
                             models=model_index.parent, native_manifest=manifest,
                             manifest=official.RED_DATA / 'replays_scale_matched/manifest.json', menagerie=official.MENAGERIE,
                             calibration=official.CAL, reference_scene=official.SCENE / 'reconstruction.json',
                             layout=layout, disable_right_depth=False, preflight=False, trial_start=args.first,
                             trial_stop=args.stop, out=out, checkpoint=checkpoint)
    use_adapter = not paper and args.execution == 'aligned'
    with ExitStack() as active:
        active.enter_context(patch.object(official.native_red, 'NativeRedRig', rig))
        active.enter_context(patch.object(flow, 'trial_plan', plan))
        if paper:
            import preprocess
            preprocess.__path__.append(str(official.CODE.parent / 'repo/preprocess'))
            import evaluate_red_humanego
            active.enter_context(patch.object(evaluate_red_humanego, 'trial_plan', plan))
        else:
            active.enter_context(patch.object(rig, 'tokens', cohort_tokens(rig.tokens, args.robot, model_arms)))
        if use_adapter:
            active.enter_context(aligned_observation(flow, replay_block, robot=args.robot, with_side=layout == 'fix_right'))
        official.run(config)

    trials = paired.read_json(out / 'trials.json')
    summary = paired.read_json(out / 'summary.json')
    if [r['trial'] for r in trials] != indices or [r['episode'] for r in trials] != [rows[i]['id'] for i in indices]:
        raise ValueError('Red Setting 2 evaluation returned different placements')
    counts = {'successes': sum(r['success'] for r in trials), 'lifted': sum(r['lifted'] for r in trials),
              'bilateral': sum(r['two_finger_contact'] for r in trials),
              'table_contact': sum(r['gripper_table_contact'] for r in trials)}
    if summary['successes'] != counts['successes']:
        raise ValueError('Red Setting 2 summary disagrees with per-trial outcomes')
    if paper:
        way = 'humanego_original_native'
    elif use_adapter:
        way = 'calibrated_smooth_v2' if args.robot == ARX else 'early_red_grasp'
    else:
        way = 'native_original_policy'
    identity = 'paper_camera_state' if paper else ('native_one_hot' if args.robot in model_arms else 'masked_unseen')
    receipt = dict(task='red', setting='four', cohort=args.cohort, robot=args.robot, condition=args.condition,
                   method=args.method, view='dual' if layout == 'fix_right' else 'single', execution=way,
                   training_robots=list(model_arms), identity=identity, checkpoint=str(checkpoint),
                   checkpoint_sha256=paired.sha256(checkpoint), marker_manifest_sha256=paired.sha256(manifest),
                   placements_sha256=bank_sha, reset_models_sha256=paired.sha256(model_index), geometry_sha256=paired.sha256(geometry),
                   controller_source_sha256=paired.sha256(controller), runner_sha256=paired.sha256(Path(__file__)),
                   episode_limit_s=14, trials=len(trials), trial_indices=indices,
                   raw_episode_ids=[r['episode'] for r in trials], trials_sha256=paired.sha256(out / 'trials.json'), **counts)
    paired.write_json(out / 'receipt.json', receipt)
    print(receipt, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--robot', choices=ARMS, required=True)
    parser.add_argument('--condition', choices=paired.CONDITIONS, required=True)
    parser.add_argument('--method', choices=('marker_single', 'ours', 'humanego'), required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--first', type=int, required=True)
    parser.add_argument('--stop', type=int, required=True)
    parser.add_argument('--checkpoint', type=Path)
    parser.add_argument('--manifest', type=Path)
    parser.add_argument('--cohort', choices=('native_r5_four', MASKED_BRANCH), default='native_r5_four')
    parser.add_argument('--execution', choices=('aligned', 'direct'), default='aligned')
    parser.add_argument('--smoke', action='store_true')
    run(parser.parse_args())
