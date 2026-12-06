"""Canonical pinch rollout with physically matched front RGB-D observations."""

from contextlib import ExitStack
from dataclasses import asdict
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import patch


HUMANEGO = Path('/opt/ego2multi/workspace/others/humanego')
PINCH = HUMANEGO / 'lemon_setting1_pinch_20261203'
ARX_FIXTURE = HUMANEGO / 'free_setting1_red_stack_retest_20261203/lemon'
ARMS = ('xarm7', 'panda', 'ur5e', 'arx_r5')
CAMERAS = {'single': ('marker_single', 'fix'), 'dual': ('ours', 'fix_right')}
CONDITIONS = ('fixed', 'moved', 'fixed_screen', 'fixed_black')

ALIGNED = HUMANEGO / 'setting1_aligned_20261203/lemon'
sys.path[:0] = [str(PINCH / 'scripts'), str(ARX_FIXTURE / 'scripts'), str(ALIGNED / 'scripts')]

import setting2_lemon_rollout as paired


from eval_lemon_setting1_aligned import observe_aligned


def run(args):
    import numpy as np

    placement, placement_hash, scene_hash = paired.benchmark_inputs()
    arx_reset_path = None
    native_model_hash = None
    if args.robot == 'arx_r5':
        from eval_lemon_arx_setting1 import RESET_FILE, load_robot

        _, robot_model, profile = load_robot()
        arx_reset_path = ARX_FIXTURE / 'arx_reset/reset.json'
        frozen = paired.read_json(arx_reset_path)
        native_model_hash = paired.sha256(robot_model)
        if (frozen['verified_placements'] != 100 or frozen['latest_placements_sha256'] != placement_hash
                or frozen['scene_sha256'] != scene_hash or frozen['native_robot_sha256'] != native_model_hash):
            raise ValueError('Incompatible certified ARX reset')
        profile_file = HUMANEGO / 'lemon_arx_r5_20261201/config.json'

    import eval_camera_mix
    from embodiment_scene import LEMON_OFFSET_TCP_M
    from embodiment_waypoints import FORCE_HOLD_S, NORMAL_FORCE_N, WaypointProfile
    from eval_lemon_canonical_transfer import native_early_trial
    from lemon_canonical_pinch import pinch_targets_to_tcp
    from setting49 import LEMON_PARENT

    if arx_reset_path is None:
        profile_file = LEMON_PARENT / 'waypoint_profiles.json'
        profile = WaypointProfile(**paired.read_json(profile_file)[args.robot])
    authority = args.authority
    contract = authority.action_representation
    offset = np.asarray(LEMON_OFFSET_TCP_M)
    np.testing.assert_array_equal(offset, contract['native_tcp_to_pinch_m'].get(args.robot, contract['free_tcp_to_pinch_m']))
    output = args.out
    method, expected_layout = CAMERAS[args.view]
    use_right = args.view == 'dual'
    official_evaluate = eval_camera_mix.evaluate_cell
    profile_hash = paired.sha256(profile_file)
    source_hash = paired.sha256(Path(__file__))

    def evaluate(env, model, config, stats, initial, xy, layout, condition, out, batch, *, first_trial=0):
        if layout != expected_layout or condition != args.condition:
            raise ValueError('Evaluator chose a different camera layout or condition')
        if getattr(env.controller.avoid_table, '__self__', None) is not env.controller:
            raise ValueError('Expected the unmodified native collision guard')
        original_predict = env.predict_group

        def observe(trial, mean, std):
            return observe_aligned(env, trial, mean, std, offset, use_right)

        def predict(model, trials, rig, cfg, mean, std, device):
            centers, rotations, grasps = original_predict(model, trials, rig, cfg, mean, std, device)
            tcp = pinch_targets_to_tcp(centers, rotations, offset)
            for trial, grasp, point, rotation in zip(trials, grasps, tcp, rotations, strict=True):
                trial.record_forecast(grasp, point, rotation, trial.world_from_board)
            return tcp, rotations, grasps

        with patch.multiple(env, observe=observe, predict_group=predict):
            return official_evaluate(env, model, config, stats, initial, xy, layout, condition, out, batch,
                                     first_trial=first_trial, trial_type=native_early_trial(profile, wait_release=True))

    with ExitStack() as stack:
        if arx_reset_path is not None:
            old_read, old_sha = paired.read_json, paired.sha256

            def read_reset(path):
                return frozen if Path(path) == RESET_FILE else old_read(path)

            def hash_reset(path):
                return old_sha(arx_reset_path if Path(path) == RESET_FILE else path)

            stack.enter_context(patch.multiple(paired, read_json=read_reset, sha256=hash_reset))
        stack.enter_context(patch.object(eval_camera_mix, 'evaluate_cell', evaluate))
        paired.evaluate(SimpleNamespace(robot=args.robot, method=method, condition=args.condition,
                                        controller='official', model='setting2-four-arx-canonical-pinch',
                                        first=args.first, stop=args.stop, output=output, **vars(authority)))
    receipt_path = output / 'receipt.json'
    receipt = paired.read_json(receipt_path)
    rows = paired.read_json(output / 'trials.json')
    np.testing.assert_array_equal([r['initial_xy_m'] for r in rows], placement['positions_m'][args.first:args.stop])
    observations = [o for r in rows for o in r['observations']]
    if not use_right and any(any(o['view_valid'][1]) or 1 in o['source_ids'] for o in observations):
        raise ValueError('Single-view evaluator used a side-camera observation')
    attempts = [r['adapter_attempt'] for r in rows if r.get('adapter_attempt') is not None]
    receipt.update(view=args.view, camera_layout=expected_layout, execution='early_native_pinch_release_wait',
                   policy_rgb_cameras=['front', 'right'] if use_right else ['front'],
                   adapter_pose_cameras=['front', 'right_fallback'] if use_right else ['front'],
                   front_depth_used_for_pose=True, physical_contacts_enabled=True, table_guard='native_unchanged',
                   profile_sha256=profile_hash, native_profile=asdict(profile), source_sha256=source_hash,
                   canonical_schema=contract['schema'], native_tcp_to_pinch_m=offset.tolist(), native_model_sha256=native_model_hash,
                   force_threshold_n=NORMAL_FORCE_N, force_hold_s=FORCE_HOLD_S,
                   side_fruit_observations=sum(o['source_ids'][1] == 1 for o in observations),
                   side_ring_observations=sum(o['source_ids'][0] == 1 for o in observations),
                   adapter_attempts=len(attempts), pinch_verified=sum('force_verified_frame' in a for a in attempts))
    paired.write_json(receipt_path, receipt)
    print(args.robot, args.view, args.condition, receipt['counts'], 'right lemon:', receipt['side_fruit_observations'], flush=True)
