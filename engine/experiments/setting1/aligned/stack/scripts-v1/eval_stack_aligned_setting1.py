"""Paired single-front and dual-view Stack Setting 1 with a shared feedback adapter."""

import argparse
from hashlib import file_digest
import inspect
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch


ROBOTS = ('xarm7', 'panda', 'ur5e', 'arx_r5')
VIEWS = ('single', 'dual')
CONDITIONS = ('fixed', 'moved', 'fixed_screen', 'fixed_black')
ARX_DEFAULT_BANK = Path('/opt/ego2multi/workspace/others/humanego/free_setting1_red_stack_retest_20261203/stack/arx_region_bank/placements.json')
ARX_ASSETS = Path('/opt/ego2multi/workspace/code/HumanEgo/arx_r5_assets_20261201')


def digest(path):
    with path.open('rb') as stream:
        return file_digest(stream, 'sha256').hexdigest()


def proven_bank(robot, official_path, arx_path, read):
    original = read(official_path)
    parent = digest(official_path)
    if robot != 'arx_r5':
        return official_path, original, parent
    from arx_r5 import register

    register(ARX_ASSETS)
    derivative = read(arx_path)
    proof = read(arx_path.with_name('arx_reference.json'))
    if proof['exact_parent_sha256'] != parent or derivative['source_latest_placements_sha256'] != parent:
        raise ValueError('ARX setup is not derived from the current 100 placement bank')
    if digest(arx_path) != proof['derivative_bank_sha256'] or proof['verified_resets'] != 100:
        raise ValueError('Certified ARX reset bank changed')
    if len(proof['controls']) != 3 or not all(v['success'] and not v['numerical_warning']
                                             for v in proof['controls'].values()):
        raise ValueError('Native ARX block stack qualification changed')
    for derived_case, parent_case in zip(derivative['placements'], original['placements'], strict=True):
        initial = dict(derived_case['initial_by_robot'])
        initial.pop('arx_r5')
        if dict(derived_case, initial_by_robot=initial) != parent_case:
            raise ValueError('ARX certification changed an original placement or native reset')
    return arx_path, derivative, parent


def camera_observer(use_side, condition):
    import numpy as np
    from dual_rgbd import centers, choose
    from red_observations import hand_state, paint_patch

    def observe(env, trial, stats, dual, depth):
        if dual != use_side:
            raise ValueError('Policy mode and camera binding disagree')
        env.data = trial.data
        hand = env.hand_pose(trial.data)
        state = hand_state(hand, trial.grasp)
        front, z0, mask0 = env.view(env.front, 'head', depth=True)
        occlusion = trial.patch is not None
        if occlusion != (condition in ('fixed_screen', 'fixed_black')):
            raise ValueError('Unexpected native camera occluder')
        if occlusion:
            box, rgb = trial.patch
            front = paint_patch(front, box, rgb)
            z0 = paint_patch(z0, box, 0)
            x0, y0, x1, y1 = box
            if np.any(z0[y0:y1, x0:x1]) or np.any(front[y0:y1, x0:x1] != rgb):
                raise ValueError('Front RGB and depth are not both masked in the native occluder')
        seen0 = centers(front, z0, env, 0)
        seen1 = (None, None)
        if use_side:
            side, z1, mask1 = env.view(env.right, 'side', depth=True)
            seen1 = centers(side, z1, env, 1)
        poses, valid, choices = choose(seen0, seen1)
        front_clean = env.clean(front, mask0, 0, state)
        if occlusion:
            front_clean = paint_patch(front_clean, *trial.patch)
        images = np.stack((front_clean, env.clean(side, mask1, 1, state)) if use_side else (front_clean,))
        camera_indices = (0, 1) if use_side else (0,)
        trial.pickup.observation_frame = trial.frames
        trial.pickup.observe(poses, valid)
        tokens, token_mask, uv = env.tokens(hand, trial.grasp, poses, valid, trial.world_to_board, stats, camera_indices)
        trial.obs_log.append(dict(
            frame=trial.frames, policy_views=len(images), front_rgb_masked=occlusion, front_depth_masked=occlusion,
            pose_sources=dict(zip(('green', 'red'), choices, strict=True)),
            view_valid=dict(front=[p is not None for p in seen0], side=[p is not None for p in seen1]),
            green_visible=bool(valid[0]), cube_visible=bool(valid[1]),
            cube_visible_front=seen0[1] is not None, right_depth_valid=seen1[1] is not None,
        ))
        return images, tokens, token_mask, uv

    return observe


def run(args):
    import cv2
    import mujoco
    import torch
    from dual_rgbd import PROTOCOL
    from eval_graph import attach
    import evaluate_native_stack as evaluator
    import eval_stack_setting1_feedback_hold as feedback
    from settings import CAL, SCENE, read, write
    from training_region_stack import BANK, BOX, SOURCE

    bank_path, bank, parent = proven_bank(args.robot, BANK, args.arx_bank, read)
    if len(bank['placements']) != 100 or [p['index'] for p in bank['placements']] != list(range(100)):
        raise ValueError('Unexpected full placement bank')
    source_comparison = read(SOURCE / 'evaluation/comparison.json')
    weight_proof = source_comparison['weights_sha256']
    official = [r for r in read(BOX / 'final/results.json')['cells']
                if (r['task'], r['setting'], r['method'], r['condition']) == ('stack', 'free', 'ours', 'fixed')]
    if len(official) != 4 or {r['placements_sha256'] for r in official} != {parent}:
        raise ValueError('Official Stack placement certification no longer agrees')
    weights = {r['checkpoint_sha256'] for r in official}
    if len(weights) != 1 or {weight_proof['single_fix'], weight_proof['ours']} != weights:
        raise ValueError('The single and dual-view checkpoints differ')
    manifest = SOURCE / 'ours_input/manifest.json'
    if digest(manifest) != bank['source_manifest_sha256'] or read(manifest)['dual_rgbd_pose'] != PROTOCOL:
        raise ValueError('Official Stack training manifest or front-first pose protocol changed')
    selected = bank['placements'][args.first:args.stop]
    use_side = args.view == 'dual'
    cfg = SimpleNamespace(
        robot=args.robot, method='ours' if use_side else 'single_fix', condition=args.condition,
        source=SOURCE, bank=bank_path, calibration=CAL, reference_scene=SCENE / 'reconstruction.json',
        native_training=False, out=args.out.resolve(),
    )
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision('high')
    torch.manual_seed(0)
    wrapper = evaluator.policy_for(cfg)
    if digest(wrapper.checkpoint) not in weights:
        raise ValueError('Loaded an unapproved Stack Setting 1 checkpoint')
    attach(wrapper.policy)
    original_reset = evaluator.ScenarioPool.reset
    pickup_type = feedback.controller_factory()

    def reset(pool, case, config):
        env, trial = original_reset(pool, case, config)
        if env.model.opt.disableflags & int(mujoco.mjtDisableBit.mjDSBL_CONTACT):
            raise ValueError('Native contacts disabled in aligned Stack')
        setup = bank['native_models'][args.robot][case['source_episode']]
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

    cfg.out.mkdir(parents=True, exist_ok=True)
    lock = cfg.out / 'aligned.lock'
    import fcntl

    receipt_path = cfg.out / 'receipt.json'
    method_path = Path(inspect.getsourcefile(evaluator))
    run_identity = dict(
        task='stack', setting='free', view=args.view, method=cfg.method, condition=args.condition, robot=args.robot,
        first=args.first, stop=args.stop, placement_indices=list(range(args.first, args.stop)),
        checkpoint_sha256=digest(wrapper.checkpoint), original_placements_sha256=parent,
        placements_sha256=digest(bank_path), manifest_sha256=digest(manifest),
        planning_views=2 if use_side else 1, front_rgbd=True, right_rgbd=use_side, source_protocol=PROTOCOL,
        front_rgb_and_depth_masked=args.condition in ('fixed_screen', 'fixed_black'),
        policy_seed_rule='POLICY_SEED+90000+official_layout_index', adapter='feedback_pose',
        native_guard='official', physics_contacts_enabled=True, mujoco=mujoco.__version__,
        adapter_sha256=digest(Path(feedback.__file__)), evaluator_sha256=digest(method_path),
        runner_sha256=digest(Path(__file__)),
        native_models_sha256={ep: row['native_model_sha256'] for ep, row in bank['native_models'][args.robot].items()},
    )
    with lock.open('a') as file:
        fcntl.flock(file, fcntl.LOCK_EX)
        plan_identity = cfg.out / 'aligned_run.json'
        if plan_identity.exists() and read(plan_identity) != run_identity:
            raise ValueError('Output belongs to a different aligned Stack run')
        write(plan_identity, run_identity)
        if receipt_path.exists():
            previous = read(receipt_path)
            if any(previous.get(key) != value for key, value in run_identity.items()):
                raise ValueError('Existing Stack aligned receipt does not match the requested run')
            if previous['trials_sha256'] != digest(cfg.out / 'trials.json'):
                raise ValueError('Previously complete Stack rollout rows changed')
            print('Verified completed shard', cfg.out, flush=True)
            return
        with (patch.object(evaluator.ScenarioPool, 'reset', reset),
              patch.object(wrapper.module, 'observe', camera_observer(use_side, cfg.condition))):
            evaluator.evaluate(cfg, bank, selected, wrapper)
        trial_path = cfg.out / 'trials.json'
        rows = read(trial_path)
        if [r['episode'] for r in rows] != [p['id'] for p in selected]:
            raise ValueError('Aligned Stack processed different official placements')
        counts = {key: sum(r[key] for r in rows) for key in (
            'success', 'lifted', 'two_finger_contact', 'gripper_table_contact', 'placed_stable', 'calibrated',
        )}
        write(receipt_path, dict(run_identity, trials=len(rows), trials_sha256=digest(trial_path), counts=counts))
        print('Aligned Stack verified', args.robot, args.condition, args.view, len(rows), counts, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--robot', choices=ROBOTS, required=True)
    parser.add_argument('--view', choices=VIEWS, required=True)
    parser.add_argument('--condition', choices=CONDITIONS, required=True)
    parser.add_argument('--arx-bank', type=Path, default=ARX_DEFAULT_BANK)
    parser.add_argument('--first', type=int, default=0)
    parser.add_argument('--stop', type=int, default=100)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    if not 0 <= args.first < args.stop <= 100:
        parser.error('Require 0 <= first < stop <= 100')
    run(args)


if __name__ == '__main__':
    main()
