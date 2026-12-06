"""Evaluate a matched one- versus two-camera Setting 1 Lemon adapter cell."""

import argparse
from contextlib import ExitStack
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import patch


HUMANEGO = Path('/opt/ego2multi/workspace/others/humanego')
ROOT = HUMANEGO / 'setting1_aligned_20261203/lemon'
PINCH = HUMANEGO / 'lemon_setting1_pinch_20261203'
ARX_FIXTURE = HUMANEGO / 'free_setting1_red_stack_retest_20261203/lemon'
ARMS = ('xarm7', 'panda', 'ur5e', 'arx_r5')
CAMERAS = {'single': ('marker_single', 'fix'), 'dual': ('ours', 'fix_right')}
CONDITIONS = ('fixed', 'moved', 'fixed_screen', 'fixed_black')

sys.path[:0] = [str(PINCH / 'scripts'), str(ARX_FIXTURE / 'scripts')]

import eval_lemon_transfer_h20 as paired


def observe_aligned(env, trial, mean, std, offset, use_right):
    import numpy as np
    from camera_rig import screen_patch
    from eval_fixed_dual import continuous_axis
    from lemon_canonical_pinch import canonicalize_hand_pose
    from priority_sensors import depth_image, lemon_view, pick
    from replay_dataset import SIZE

    trial.observe_estimate(None)
    env.scene.data = trial.data
    actual_hand = env.hand_pose(trial.data)
    cameras = env.camera_poses(actual_hand)
    views = (0, 1) if use_right else (0,)
    raw, images = env.capture(actual_hand, trial.grasp, views, trial.texture, screen=env.screen)
    env.scene.renderer.update_scene(trial.data, camera='head')
    front_depth = depth_image(env.scene.renderer)
    if env.screen:
        (x0, y0, x1, y1), _ = screen_patch(env.screen, cameras[0], env.all_k[0], SIZE[::-1])
        front_depth[y0:y1, x0:x1] = np.nan
    front = lemon_view(raw[0], front_depth, cameras[0], env.all_k[0], env.radii)
    if use_right:
        side_rgb = env.right_rgb(trial.texture, native=True)
        side = lemon_view(side_rgb, depth_image(env.right_renderer), cameras[1],
                          np.asarray(env.measured_right['native_K']), env.radii)
    else:
        side = (None, None)

    values, valid, source, seen = pick(front, side)
    objects = np.repeat(np.eye(4)[None], 2, axis=0)
    for i, observed in enumerate(values):
        if observed is not None:
            objects[i] = observed
    if valid[1]:
        convention = getattr(trial, 'lemon_axis', trial.world_from_board[:3, 1])
        objects[1, :3, :3] = continuous_axis(objects[1, :3, :3], convention)
        trial.lemon_axis = objects[1, :3, 0].copy()
        trial.observe_estimate(objects[1])

    layout = 'fix_right' if use_right else 'fix'
    hand = canonicalize_hand_pose(actual_hand, offset)
    ict, mask, uv = env.tokens(trial.board_from_world, hand, trial.grasp, objects, valid,
                              cameras, layout, mean, std)
    # Ground truth is confined to reporting, after the policy and adapter inputs are built.
    error = float(1000 * np.linalg.norm(objects[1, :3, 3] - trial.fruit.qpos[:3])) if valid[1] else None
    trial.obs_log.append(dict(frame=trial.frames, ring_valid=bool(valid[0]), lemon_valid=bool(valid[1]),
                              right_depth_valid=bool(seen[1, 1]), lemon_error_mm=error,
                              source_ids=source.tolist(), view_valid=seen.tolist()))
    if trial.frames == 0:
        trial.obs_log[-1]['identical_front_inputs'] = {
            'raw_rgb_sha256': sha256(raw[0].tobytes()).hexdigest(),
            'policy_rgb_sha256': sha256(images[0].tobytes()).hexdigest(),
            'masked_depth_sha256': sha256(front_depth.tobytes()).hexdigest(),
            'front_poses': [None if pose is None else pose.tolist() for pose in front],
        }
    return images, ict, mask, uv


def run(args):
    import numpy as np
    import torch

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
    from lemon_canonical_pinch import pinch_targets_to_tcp, representation
    from setting49 import LEMON_PARENT

    if arx_reset_path is None:
        profile_file = LEMON_PARENT / 'waypoint_profiles.json'
        profile = WaypointProfile(**paired.read_json(profile_file)[args.robot])
    manifest = PINCH / 'marker_data/manifest.json'
    checkpoint = PINCH / 'marker/policy.pt'
    contract = paired.read_json(manifest)['action_representation']
    if contract != representation():
        raise ValueError('Unexpected canonical checkpoint action representation')
    offset = np.asarray(LEMON_OFFSET_TCP_M)
    np.testing.assert_array_equal(offset, contract['native_tcp_to_pinch_m'].get(args.robot, contract['free_tcp_to_pinch_m']))
    output = ROOT / ('smoke' if args.smoke else 'raw') / args.robot / args.condition / args.view / f'{args.first:03}-{args.stop:03}'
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

    old_load = torch.load

    def load_checked(file, *options, **kwargs):
        loaded = old_load(file, *options, **kwargs)
        if isinstance(file, (Path, str)) and Path(file).resolve() == checkpoint:
            if loaded['experiment'].get('action_representation') != contract:
                raise ValueError('Checkpoint action encoding differs from its manifest')
        return loaded

    with ExitStack() as stack:
        if arx_reset_path is not None:
            old_read, old_sha = paired.read_json, paired.sha256

            def read_reset(path):
                return frozen if Path(path) == RESET_FILE else old_read(path)

            def hash_reset(path):
                return old_sha(arx_reset_path if Path(path) == RESET_FILE else path)

            stack.enter_context(patch.multiple(paired, read_json=read_reset, sha256=hash_reset))
        stack.enter_context(patch.object(eval_camera_mix, 'evaluate_cell', evaluate))
        stack.enter_context(patch.object(torch, 'load', load_checked))
        paired.evaluate(SimpleNamespace(robot=args.robot, method=method, condition=args.condition,
                                        controller='official', model='shared-canonical-pinch-early',
                                        first=args.first, stop=args.stop, manifest=manifest,
                                        checkpoint=checkpoint, output=output))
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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--robot', required=True, choices=ARMS)
    parser.add_argument('--view', required=True, choices=CAMERAS)
    parser.add_argument('--condition', required=True, choices=CONDITIONS)
    parser.add_argument('--first', type=int, default=0)
    parser.add_argument('--stop', type=int, default=100)
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    if not 0 <= args.first < args.stop <= 100:
        parser.error('Unexpected layout interval')
    run(args)


if __name__ == '__main__':
    main()
