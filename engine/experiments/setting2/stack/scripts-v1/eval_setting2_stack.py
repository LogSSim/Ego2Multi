"""Evaluate the newly trained ARX-inclusive Setting 2 Stack checkpoint."""

import argparse
from contextlib import ExitStack
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from eval_stack_aligned_setting1 import ARX_DEFAULT_BANK, CONDITIONS, camera_observer, digest, proven_bank
from prepare_stack_setting2_arx import ARMS, DATA, R5, ensure_link


ROOT = Path('/opt/ego2multi/workspace/others/humanego/setting2_arx_20261203/stack')
METHODS = ('marker_single', 'ours', 'humanego')


def adapter_inputs(args, read, write):
    from training_region_stack import SOURCE

    method = {'marker_single': 'single_fix', 'ours': 'ours', 'humanego': 'humanego'}[args.method]
    paths = ROOT / 'eval_inputs' / method
    proof = paths / 'evaluation/comparison.json'
    proof.parent.mkdir(parents=True, exist_ok=True)
    for name, src in (
        ('replay', SOURCE / 'replay'), ('ours_input', DATA / 'marker'),
        ('ours_training', ROOT / 'marker'),
    ):
        ensure_link(paths / name, src)
    if args.method == 'humanego':
        ensure_link(paths / 'humanego_training', ROOT / 'paper')
    checkpoint = ROOT / ('paper/latest.pt' if args.method == 'humanego' else 'marker/policy.pt')
    expected = dict(weights_sha256={method: digest(checkpoint)}, epochs={'humanego': 48})
    if proof.exists() and read(proof) != expected:
        raise ValueError('Setting 2 inference metadata already points to a different checkpoint')
    if not proof.exists():
        write(proof, expected)
    return method, paths, checkpoint


def run(args):
    import cv2
    import fcntl
    import mujoco
    import numpy as np
    import torch
    import evaluate_native_stack as evaluator
    import eval_stack_setting1_feedback_hold as feedback
    from dual_rgbd import PROTOCOL
    from eval_graph import attach
    from settings import CAL, SCENE, read, write
    from training_region_stack import BANK

    native_training_manifest = DATA / 'marker/manifest.json'
    manifest = read(native_training_manifest)
    if (tuple(manifest['robots']) != ARMS or tuple(manifest.get('arm_identity_vocab', ())) != ARMS
            or manifest['arm_conditioning'] != 'native_arm_one_hot_v1' or manifest['dual_rgbd_pose'] != PROTOCOL):
        raise ValueError('Not the balanced, ARX-inclusive Setting 2 training data')
    replacement = DATA / 'replacement_proof.json'
    if manifest.get('replacement_proof_sha256') != digest(replacement):
        raise ValueError('R5 training data replacement receipt changed')
    method, source, checkpoint = adapter_inputs(args, read, write)
    paper = args.method == 'humanego'
    dual = args.method == 'ours'
    if paper:
        import preprocess
        package_dir = Path('/opt/ego2multi/workspace/code/HumanEgo/repo/preprocess')
        if str(package_dir) not in preprocess.__path__:
            preprocess.__path__.append(str(package_dir))
    bank_path, bank, parent = proven_bank(args.robot, BANK, args.arx_bank, read)
    if len(bank['placements']) != 100 or [p['index'] for p in bank['placements']] != list(range(100)):
        raise ValueError('Unexpected current 100-layout Stack bank')
    selected = bank['placements'][args.first:args.stop]
    cfg = SimpleNamespace(
        robot=args.robot, method=method, condition=args.condition, source=source, bank=bank_path,
        calibration=CAL, reference_scene=SCENE / 'reconstruction.json', native_training=False, out=args.out.resolve(),
    )
    torch.manual_seed(0)
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision('highest' if paper else 'high')
    wrapper = evaluator.policy_for(cfg)
    if wrapper.checkpoint.resolve() != checkpoint.resolve() or wrapper.epoch != 48:
        raise ValueError('Setting 2 Stack loaded an unapproved checkpoint')
    attach(wrapper.policy.model if paper else wrapper.policy)

    original_pool, original_reset = evaluator.ScenarioPool.__init__, evaluator.ScenarioPool.reset
    slot = 1 + ARMS.index(args.robot)
    pickup_type = feedback.controller_factory() if not paper else None

    def native_pool(pool, config, bank):
        original_pool(pool, config, bank)
        if paper:
            return
        for env, _ in pool.items.values():
            original_tokens = env.tokens

            def native_tokens(*values, original_tokens=original_tokens):
                tokens, mask, uv = original_tokens(*values)
                tokens[6] = 0.
                tokens[6, (0, slot, -1)] = [5., 1., -1.]
                mask[6] = True
                return tokens, mask, uv

            env.tokens = native_tokens

    def reset(pool, case, config):
        env, trial = original_reset(pool, case, config)
        if env.model.opt.disableflags & int(mujoco.mjtDisableBit.mjDSBL_CONTACT):
            raise ValueError('Native contacts are disabled in Setting 2 Stack')
        if paper:
            return env, trial
        setup = bank['native_models'][args.robot][case['source_episode']]
        if args.execution == 'direct':
            trial.pickup = SimpleNamespace(observe=lambda poses, valid: None)
            return env, trial
        pickup = pickup_type(trial, setup['source_offset_tcp_m'], wrapper.fps, 'feedback_pose')
        trial.pickup = pickup
        advance_original, report_original = trial.advance, trial.report

        def advance(rig, p, rotation, grasp):
            with patch.object(trial, 'advance', advance_original):
                pickup.advance(rig, p, rotation, grasp)

        def report(rig):
            return dict(report_original(rig), early_grasp=pickup.report())

        trial.advance, trial.report = advance, report
        return env, trial

    observe_stack = camera_observer(dual, cfg.condition) if not paper else None

    def observe(env, trial, stats, dual_mode, depth):
        images, tokens, mask, uv = observe_stack(env, trial, stats, dual_mode, depth)
        # A post-observation assertion catches accidental historical ALOHA
        # lookup or a missing model token before the network sees it.
        expected = np.zeros(tokens.shape[-1], dtype=tokens.dtype)
        expected[[0, slot, -1]] = (5., 1., -1.)
        if not mask[6] or not np.array_equal(tokens[6], expected):
            raise ValueError('Model saw a different native-arm token than the new training vocabulary')
        trial.obs_log[-1]['arm_token_body'] = args.robot
        trial.obs_log[-1]['arm_token_feature'] = slot
        return images, tokens, mask, uv

    cfg.out.mkdir(parents=True, exist_ok=True)
    cell_identity = dict(
        task='stack', setting='four_arx_r5', method=args.method, robot=args.robot, condition=args.condition,
        view='dual' if dual else 'single', first=args.first, stop=args.stop, indices=list(range(args.first, args.stop)),
        checkpoint_sha256=digest(checkpoint), training_manifest_sha256=digest(native_training_manifest),
        manifest_sha256=digest(native_training_manifest), training_replacement_sha256=digest(replacement),
        arm_identity_vocab=list(ARMS), arm_token_feature=None if paper else slot,
        arm_encoding='paper_single_front_native' if paper else 'native_arm_one_hot_v1',
        placements_sha256=digest(bank_path), parent_placements_sha256=parent,
        marker_source_guard='observed_front_first_rgbd' if dual else 'native_paper_front' if paper else 'front_only_rgbd',
        front_rgb_masked=args.condition in ('fixed_screen', 'fixed_black'),
        front_depth_masked=None if paper else args.condition in ('fixed_screen', 'fixed_black'),
        right_rgbd=dual, physics_contacts_enabled=True, native_table_guard='official', mujoco=mujoco.__version__,
        native_models_sha256={ep: v['native_model_sha256'] for ep, v in bank['native_models'][args.robot].items()},
        execution='official_paper' if paper else args.execution, runner_sha256=digest(Path(__file__)),
        adapter_sha256=digest(Path(feedback.__file__)) if args.execution == 'feedback_pose' and not paper else None,
    )
    with (cfg.out / 'cell.lock').open('a') as file:
        fcntl.flock(file, fcntl.LOCK_EX)
        receipt_file = cfg.out / 'receipt.json'
        prior = cfg.out / 'setting2_run.json'
        if prior.exists() and read(prior) != cell_identity:
            raise ValueError('Output already belongs to a different Setting 2 Stack run')
        write(prior, cell_identity)
        if receipt_file.exists():
            receipt = read(receipt_file)
            if (any(receipt.get(key) != value for key, value in cell_identity.items())
                    or receipt['trials_sha256'] != digest(cfg.out / 'trials.json')):
                raise ValueError('Existing Setting 2 Stack cell receipt changed')
            return
        with ExitStack() as stack:
            stack.enter_context(patch.object(evaluator.ScenarioPool, '__init__', native_pool))
            stack.enter_context(patch.object(evaluator.ScenarioPool, 'reset', reset))
            if not paper:
                stack.enter_context(patch.object(wrapper.module, 'observe', observe))
            evaluator.evaluate(cfg, bank, selected, wrapper)
        trial_path = cfg.out / 'trials.json'
        rows = read(trial_path)
        if [r['episode'] for r in rows] != [p['id'] for p in selected]:
            raise ValueError('Unexpected test placements evaluated in Setting 2 Stack')
        counts = {k: sum(r[k] for r in rows) for k in (
            'success', 'lifted', 'two_finger_contact', 'gripper_table_contact', 'placed_stable', 'calibrated',
        )}
        write(receipt_file, dict(cell_identity, trials=len(rows), counts=counts, trials_sha256=digest(trial_path)))
        print(args.robot, args.condition, args.method, len(rows), counts, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--robot', choices=ARMS, required=True)
    parser.add_argument('--method', choices=METHODS, required=True)
    parser.add_argument('--condition', choices=CONDITIONS, required=True)
    parser.add_argument('--first', type=int, default=0)
    parser.add_argument('--stop', type=int, default=100)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--arx-bank', type=Path, default=ARX_DEFAULT_BANK)
    parser.add_argument('--execution', choices=('feedback_pose', 'direct'), default='feedback_pose')
    args = parser.parse_args()
    if not 0 <= args.first < args.stop <= 100:
        parser.error('Require 0 <= first < stop <= 100')
    run(args)


if __name__ == '__main__':
    main()
