"""Extend the paired latest Lemon Setting 1 cell to the existing ARX R5 native model."""
import argparse
from contextlib import ExitStack
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import patch

import eval_lemon_transfer_h20 as paired

ARX_CODE = Path('/opt/ego2multi/workspace/code/HumanEgo/lemon_arx_r5_20261201')
ARX_ARCHIVE = Path('/opt/ego2multi/workspace/others/humanego/lemon_arx_r5_20261201')
ARX_NAME = 'arx_r5'
PINCH_RUN = Path('/opt/ego2multi/workspace/others/humanego/lemon_setting1_pinch_20261203')
TCP_RUN = Path('/opt/ego2multi/workspace/others/humanego/lemon_setting1_target_smooth_20261203')
TCP_MANIFEST = Path('/opt/ego2multi/workspace/data/humanego/lemon_setting1_target_smooth_20261203/lemon/free/marker/manifest.json')
VARIANTS = ('tcp-direct', 'pinch-direct', 'pinch-adapted')
RESET_FILE = Path('/opt/ego2multi/workspace/data/humanego/paired_settings_20261202/lemon/frozen_resets/arx_r5.json')


def load_robot():
    sys.path.insert(0, str(ARX_CODE))
    import embodiment_scene
    from arx_r5_experiment import register_arx_r5
    from embodiment_waypoints import WaypointProfile

    if Path(embodiment_scene.__file__).parent != ARX_CODE:
        raise ValueError('ARX fixture did not resolve to the registered native source')
    config = paired.read_json(ARX_ARCHIVE / 'config.json')
    model = Path(config['model']).resolve(strict=True)
    register_arx_r5(model, config['mount_xyz'], config['mount_yaw_deg'], config['reverse_jaws'])
    return config, model, WaypointProfile(**config['waypoint_profile'])


def fixtures():
    import h5py
    import numpy as np
    from eval_embodiment import make_env
    from settings import BANK_LEMON, CAL
    from setting49 import MENAGERIE

    config, model, profile = load_robot()
    bank, hash_positions, scene_hash = paired.benchmark_inputs()
    positions = np.asarray(bank['positions_m'])
    np.testing.assert_array_equal(positions, paired.read_json(BANK_LEMON)['positions_m'])
    with h5py.File(config['demo'], 'r') as demo:
        reference = demo['T_marker_grasp'][:]
        closed = demo['grasp_state'][:].astype(bool)
        first_closed = int(np.flatnonzero(closed)[0])
        fruit_axis = demo['T_marker_lemon_replay'][0, :2, 0].copy()
    env = make_env(paired.BENCHMARK / 'scene', CAL, MENAGERIE, ARX_NAME, None, 'dual_axis')
    return env, config, model, profile, positions, reference, first_closed, fruit_axis, hash_positions, scene_hash


def prepare(args):
    import numpy as np
    from eval_camera_mix import LEMON_SEED
    from eval_rollout import Trial
    from settings import BANK_LEMON

    out = paired.output_root(args.output)
    out.mkdir(parents=True, exist_ok=True)
    env, cfg, model, profile, pos, ref, _, _, ph, sh = fixtures()
    try:
        env.controller.reference = ref[8::8]
        trial = Trial(env, 0, pos[0], ref[0], LEMON_SEED)
        joints = env.controller.reset_q.copy()
        # Confirm the native pose chosen from the published source against the archived ARX state.
        with np.load(ARX_ARCHIVE / 'run/evaluation/dual_axis/fixed/trace_00.npz') as source:
            archived = source['qpos'][0]
        discrepancy = float(np.max(np.abs(archived[env.controller.qpos] - trial.data.qpos[env.controller.qpos])))
        if discrepancy > .004:
            raise ValueError(f'ARX native reset differs from its historical arm posture by {discrepancy:.5f} rad')
        native_tcp = env.hand_pose(trial.data)
        target_miss = float(np.linalg.norm(native_tcp[:3, 3] - ref[0, :3, 3]))
        if target_miss > .008 or trial.data.warning.number.any():
            raise ValueError(f'ARX does not track the shared initial TCP: {target_miss:.5f} m')
        for i, xy in enumerate(pos):
            env.controller.reset_q = joints.copy()
            check = Trial(env, i, xy, ref[0], LEMON_SEED)
            np.testing.assert_array_equal(check.data.qpos[env.controller.qpos], trial.data.qpos[env.controller.qpos])
            if check.data.warning.number.any():
                raise ValueError(f'ARX reset warning {i}')
            env.controller.commanded_joints.pop(id(check.data), None)
        value = dict(robot=ARX_NAME, initial_tcp=ref[0].tolist(), arm_joints=joints.tolist(),
                     verified_placements=100, placements_sha256=paired.sha256(BANK_LEMON),
                     latest_placements_sha256=ph, scene_sha256=sh,
                     native_robot_sha256=paired.sha256(model), origin='ARX calibrated mount with shared reference TCP',
                     mount_xyz_m=cfg['mount_xyz'], mount_yaw_deg=cfg['mount_yaw_deg'],
                     native_reset_diff_rad=discrepancy, initial_tcp_error_m=target_miss)
        paired.write_json(out / 'reset.json', value)
        print(value, flush=True)
    finally:
        env.close()


def reference(args):
    import numpy as np
    from embodiment_waypoints import grasp_rotation, grasp_waypoints, replay_waypoints
    from eval_camera_mix import LEMON_SEED
    from eval_rollout import Trial

    out = paired.output_root(args.output)
    out.mkdir(parents=True)
    env, _, _, profile, pos, ref, closed, axis, ph, sh = fixtures()
    frozen = paired.read_json(args.reset)
    if frozen['latest_placements_sha256'] != ph or frozen['scene_sha256'] != sh:
        raise ValueError('ARX reset authority does not match benchmark')
    env.controller.reset_q = np.asarray(frozen['arm_joints'])
    env.controller.reference = ()
    # The pose is frozen from prepare, so reference replay did not score an IK branch.
    env.controller.reference_ik_score = (None,)
    orientation = grasp_rotation(ref[closed, :3, :3], axis, profile.tilt_deg)
    score = []
    try:
        for i in range(args.first, args.stop):
            trial = Trial(env, i, pos[i], ref[0], LEMON_SEED)
            plan = grasp_waypoints(env, pos[i], orientation, profile)
            gates, _ = replay_waypoints(env, trial, ref[0], plan, profile)
            if trial.data.warning.number.any():
                raise ValueError(f'ARX reference numerical warning {i}')
            score.append({**trial.report(env), **gates})
            env.controller.commanded_joints.pop(id(trial.data), None)
        paired.write_json(out / 'trials.json', score)
        paired.write_json(out / 'summary.json', dict(trials=len(score), success=sum(r['success'] for r in score),
                          lifted=sum(r['lifted'] for r in score), placements_sha256=ph, scene_sha256=sh,
                          reset_sha256=paired.sha256(args.reset), first=args.first, stop=args.stop))
        print(len(score), sum(r['success'] for r in score), flush=True)
    finally:
        env.close()


def evaluate(args):
    import numpy as np
    import eval_camera_mix
    from embodiment_scene import LEMON_OFFSET_TCP_M
    from lemon_canonical_pinch import canonicalize_hand_pose, pinch_targets_to_tcp, representation
    from eval_lemon_canonical_transfer import native_early_trial

    _, model_path, profile = load_robot()
    offset = np.asarray(LEMON_OFFSET_TCP_M)
    canonical = args.variant != 'tcp-direct'
    adapted = args.variant == 'pinch-adapted'
    checkpoint = (PINCH_RUN if canonical else TCP_RUN) / 'marker/policy.pt'
    manifest = PINCH_RUN / 'marker_data/manifest.json' if canonical else TCP_MANIFEST
    if canonical and paired.read_json(manifest).get('action_representation') != representation():
        raise ValueError('Canonical model geometry disagrees with training manifest')
    if not np.array_equal(offset, representation()['free_tcp_to_pinch_m']):
        raise ValueError('ARX transfer TCP was not calibrated with the same nominal pinch displacement')

    original_read = paired.read_json
    original_hash = paired.sha256
    frozen = original_read(args.reset)
    _, ph, sh = paired.benchmark_inputs()
    if (frozen['latest_placements_sha256'], frozen['scene_sha256'], frozen['native_robot_sha256']) != (ph, sh, paired.sha256(model_path)):
        raise ValueError('ARX reset does not match fixture or placement hash')
    read_for_arx = lambda path: frozen if Path(path) == RESET_FILE else original_read(path)
    hash_for_arx = lambda path: original_hash(args.reset if Path(path) == RESET_FILE else path)
    original_evaluate = eval_camera_mix.evaluate_cell

    def execute(env, model, config, stats, initial, xy, layout, condition, out, batch, **options):
        official_observe, official_tokens, official_predict = env.observe, env.tokens, env.predict_group

        def observe(trial, mean, std):
            if adapted:
                trial.observe_estimate(None)

            def tokens(board_from_world, hand, grasp, objects, valid, cameras, view, mean, std):
                if adapted and valid[1]:
                    trial.observe_estimate(objects[1])
                if canonical:
                    hand = canonicalize_hand_pose(hand, offset)
                return official_tokens(board_from_world, hand, grasp, objects, valid, cameras, view, mean, std)

            with patch.object(env, 'tokens', tokens):
                return official_observe(trial, mean, std)

        def predict(model, trials, rig, config, mean, std, device):
            points, rotations, grasps = official_predict(model, trials, rig, config, mean, std, device)
            if canonical:
                points = pinch_targets_to_tcp(points, rotations, offset)
            if adapted:
                for trial, point, rots, grip in zip(trials, points, rotations, grasps, strict=True):
                    trial.record_forecast(grip, point, rots, trial.world_from_board)
            return points, rotations, grasps

        if adapted:
            options['trial_type'] = native_early_trial(profile, wait_release=True)
        with patch.object(env, 'observe', observe), patch.object(env, 'predict_group', predict):
            return original_evaluate(env, model, config, stats, initial, xy, layout, condition, out, batch, **options)

    with ExitStack() as patching:
        patching.enter_context(patch.object(paired, 'read_json', read_for_arx))
        patching.enter_context(patch.object(paired, 'sha256', hash_for_arx))
        patching.enter_context(patch.object(eval_camera_mix, 'evaluate_cell', execute))
        paired.evaluate(SimpleNamespace(robot=ARX_NAME, method='ours', condition='fixed', controller='guard-off',
                                        model=args.variant, first=args.first, stop=args.stop, manifest=manifest,
                                        checkpoint=checkpoint, output=args.output))
    receipt = paired.read_json(args.output / 'receipt.json')
    receipt.update(reset_source_sha256=paired.sha256(args.reset), robot_model_sha256=paired.sha256(model_path),
                   early_control_profile={'tilt_deg': profile.tilt_deg} if adapted else None,
                   native_tcp_to_pinch_m=offset.tolist(), source_sha256=paired.sha256(Path(__file__)))
    paired.write_json(args.output / 'receipt.json', receipt)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('stage',choices=('prepare','reference','evaluate'))
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--reset',type=Path)
    p.add_argument('--variant',choices=VARIANTS,default='pinch-direct')
    p.add_argument('--first',type=int,default=0)
    p.add_argument('--stop',type=int,default=100)
    args=p.parse_args()
    if args.stage!='prepare' and (args.reset is None or not 0<=args.first<args.stop<=100):
        p.error('Expected a prepared reset and valid trial range')
    # Keep module resolution fixed in the same manner as the existing ARX benchmark.
    sys.path.insert(0,str(ARX_CODE))
    {'prepare':prepare,'reference':reference,'evaluate':evaluate}[args.stage](args)


if __name__=='__main__':
    main()
