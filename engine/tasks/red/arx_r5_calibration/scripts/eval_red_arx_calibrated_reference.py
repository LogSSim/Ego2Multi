"""Evaluate calibrated ARX Red grasp mechanics on certified benchmark resets."""

import argparse
import inspect
from pathlib import Path
import sys
from unittest.mock import patch


OFFICIAL_SCRIPTS = Path('/opt/ego2multi/workspace/others/humanego/free_setting1_red_stack_retest_20261203/scripts')
MAX_EPISODE_S = 14
MINILIFT_M = .025
GRASP_SHIFT_TOL_M = .012


class FrameBudgetReached(Exception):
    pass


class Motion:
    def __init__(self, env, trial, monitor, joint_motion, fps):
        self.env = env
        self.trial = trial
        self.monitor = monitor
        self.joint_motion = joint_motion
        self.fps = fps
        self.diagnostics = []

    def frame(self, xyz, rotation, closed, phase, joints=None):
        from contextlib import nullcontext
        import numpy as np
        from scipy.spatial.transform import Rotation

        if self.trial.frames >= self.fps * MAX_EPISODE_S:
            raise FrameBudgetReached

        def command(data, goal, quaternion, grasp):
            attitude = Rotation.from_quat(quaternion[[1, 2, 3, 0]]).as_matrix()
            return self.joint_motion(self.env, data, joints, goal, attitude, grasp)

        ctx = patch.object(self.env.controller, 'command', command) if joints is not None else nullcontext()
        with ctx:
            self.trial.advance(self.env, xyz, rotation, closed)
        data = self.trial.data
        hand = self.env.hand_pose(data)
        contacts, table = self.env.contact(data)
        cube = self.trial.fruit.qpos[:3].copy()
        bowl = data.body('bowl_body').xpos.copy()
        self.diagnostics.append(dict(
            frame=self.trial.frames, phase=phase, closed=bool(closed), bilateral=bool(self.env.jaws <= contacts),
            force_ready=bool(self.monitor.ready), hand_table_contact=bool(table),
            actual_tcp_m=hand[:3, 3].tolist(), actual_cube_m=cube.tolist(), bowl_m=bowl.tolist(),
            cube_to_bowl_xy_m=float(np.linalg.norm(cube[:2] - bowl[:2])),
            lift_m=float(cube[2] - self.trial.settled[2]),
            tcp_error_m=float(np.linalg.norm(hand[:3, 3] - xyz)),
            angle_error_deg=float(np.rad2deg(Rotation.from_matrix(hand[:3, :3] @ rotation.T).magnitude())),
            cube_relative_tcp_m=((cube - hand[:3, 3]) @ hand[:3, :3]).tolist(),
        ))

    def move(self, goal, rotation, closed, phase, *, speed, minimum=.24, joints=None):
        import numpy as np
        from scipy.spatial.transform import Rotation

        data = self.trial.data
        start = data.mocap_pos[0].copy()
        initial = Rotation.from_quat(data.mocap_quat[0][[1, 2, 3, 0]])
        twist = (initial.inv() * Rotation.from_matrix(rotation)).as_rotvec()
        distance = np.linalg.norm(goal - start)
        seconds = max(minimum, 1.50 * distance / speed, 1.50 * np.linalg.norm(twist) / np.deg2rad(120))
        if joints is not None:
            initial_joints = self.env.controller.commanded_joints[id(data)].copy()
            joint_delta = joints - initial_joints
            seconds = max(seconds, 1.50 * float(np.abs(joint_delta).max()) / 2.)
        steps = int(np.ceil(seconds * self.fps))
        for k in range(1, steps + 1):
            f = k / steps
            smooth = f * f * (3 - 2 * f)
            xyz = start + smooth * (goal - start)
            attitude = (initial * Rotation.from_rotvec(smooth * twist)).as_matrix()
            q = None if joints is None else initial_joints + smooth * joint_delta
            self.frame(xyz, attitude, closed, phase, q)

    def hold(self, xyz, rotation, closed, phase, seconds, stop=None, joints=None):
        for _ in range(round(seconds * self.fps)):
            self.frame(xyz, rotation, closed, phase, joints)
            if stop is not None and stop():
                return True
        return False

    def latest(self):
        return self.diagnostics[-1]


def calibrated_rollout(env, trial, arx, calibration):
    import numpy as np

    data = trial.data
    cube_start = trial.settled.copy()
    bowl_start = data.body('bowl_body').xpos.copy()
    plan = calibration.plan_grasp(env, data, cube_start, cube_yaw_rad=float(env.meta['red_yaw_rad']),
                                  preferred_rotation=arx.HOME[:3, :3], bowl_xy=bowl_start[:2])
    if plan is None:
        return {'status': 'no_reachable_plan', 'plan': None}, []
    if plan.drop is None or plan.carry is None:
        raise RuntimeError('The calibrated known-position reference requires planned carry and drop targets')
    monitor = calibration.PinchMonitor(env, plan.rotation)
    motion = Motion(env, trial, monitor, calibration.guarded_joint_motion, arx.FPS)
    base_trial = arx.BlockTrial.__mro__[1]
    official_advance = base_trial.advance
    result = {'plan': plan.receipt(), 'stable_pinch': False, 'verified_minilift': False, 'released': False}
    trial.calibration_partial = (result, motion.diagnostics)

    def with_observer(self, env, xyz, rotation, grasp, *, observe_substep=None, **kwargs):
        if self is not trial or not grasp:
            return official_advance(self, env, xyz, rotation, grasp, observe_substep=observe_substep, **kwargs)

        def observe(data, contacts):
            if observe_substep is not None:
                observe_substep(data, contacts)
            monitor.observe(data, contacts)

        return official_advance(self, env, xyz, rotation, grasp, observe_substep=observe, **kwargs)

    def aligned():
        last = motion.latest()
        return last['tcp_error_m'] <= calibration.TCP_TOL_M and np.deg2rad(last['angle_error_deg']) <= calibration.TCP_TOL_RAD

    def finish(status):
        result.update(status=status, pinch_monitor=monitor.summary())
        return result, motion.diagnostics

    with patch.object(base_trial, 'advance', with_observer):
        seat_joints = plan.joints.get('seat')
        motion.move(plan.prepare, plan.rotation, False, 'prepare', speed=.24, joints=plan.joints.get('prepare'))
        motion.move(plan.hover, plan.rotation, False, 'hover', speed=.24, joints=plan.joints.get('hover'))
        motion.move(plan.seat, plan.rotation, False, 'descend', speed=.18, joints=seat_joints)
        if not motion.hold(plan.seat, plan.rotation, False, 'seat', .45, stop=aligned, joints=seat_joints):
            result['seat_error_m'] = motion.latest()['tcp_error_m']
            result['seat_error_deg'] = motion.latest()['angle_error_deg']
            return finish('seat_tracking_error')
        motion.hold(plan.seat, plan.rotation, False, 'settle_open', .20, joints=seat_joints)
        if not motion.hold(plan.seat, plan.rotation, True, 'pinch', 1.15, stop=lambda: monitor.ready, joints=seat_joints):
            return finish('pinch_not_verified')
        result.update(stable_pinch=True, pinch_frame=trial.frames)
        local_at_pinch = np.asarray(motion.latest()['cube_relative_tcp_m'])
        mini_target = np.asarray(plan.seat) + [0., 0., MINILIFT_M]
        motion.move(mini_target, plan.rotation, True, 'minilift', speed=.065)

        def stable_lift():
            last = motion.latest()
            local_drift = np.linalg.norm(np.asarray(last['cube_relative_tcp_m']) - local_at_pinch)
            return bool(last['lift_m'] >= .020 and local_drift <= GRASP_SHIFT_TOL_M and last['force_ready'])

        if not motion.hold(mini_target, plan.rotation, True, 'minilift_verify', .40, stop=stable_lift):
            return finish('minilift_not_retained')
        result.update(verified_minilift=True, minilift_frame=trial.frames)
        held_offset = np.asarray(motion.latest()['cube_relative_tcp_m'])
        # Carry and drop preserve the observed offset from the native TCP to the
        # cube instead of assuming that the cube is centred in the grasp.
        actual_cube_from_tcp = plan.rotation @ held_offset
        correction = plan.pinch_offset - actual_cube_from_tcp
        result.update(verified_cube_relative_tcp_m=held_offset.tolist(), carry_offset_correction_m=correction.tolist())
        if np.linalg.norm(correction) > .025:
            return finish('hold_offset_outside_carry_plan')
        motion.move(plan.lift, plan.rotation, True, 'raise', speed=.15, joints=plan.joints.get('lift'))
        motion.move(plan.carry + correction, plan.rotation, True, 'carry', speed=.22)
        drop = plan.drop + correction
        motion.move(drop, plan.rotation, True, 'lower_over_bowl', speed=.14)

        def ready_to_release():
            last = motion.latest()
            drift = np.linalg.norm(np.asarray(last['cube_relative_tcp_m']) - held_offset)
            cube = np.asarray(last['actual_cube_m'])
            bowl = np.asarray(last['bowl_m'])
            return bool(last['bilateral'] and drift <= GRASP_SHIFT_TOL_M and
                        last['cube_to_bowl_xy_m'] <= .020 and cube[2] - bowl[2] >= env.half_edge + .004)

        if not motion.hold(drop, plan.rotation, True, 'verify_over_bowl', .32, stop=ready_to_release):
            result.update(pre_release_cube_to_bowl_xy_m=motion.latest()['cube_to_bowl_xy_m'],
                          pre_release_bilateral=motion.latest()['bilateral'])
            return finish('not_retained_over_bowl')
        result.update(released=True, release_frame=trial.frames,
                      release_cube_to_bowl_xy_m=motion.latest()['cube_to_bowl_xy_m'])
        motion.hold(drop, plan.rotation, False, 'release', .70)
        retreat = drop + [0., 0., .060]
        motion.move(retreat, plan.rotation, False, 'retreat', speed=.16)
        motion.hold(retreat, plan.rotation, False, 'settled', .70)
    return finish('completed')


def run(args):
    import mujoco
    import numpy as np
    import eval_training_region_red as official
    from probe_native_red import locate
    import red_arx_calibrated_motion as calibration

    sys.path.append(str(OFFICIAL_SCRIPTS))
    import eval_lemon_transfer_h20 as paired
    from eval_red_setting1_retest_v6 import ARX, arx_robot

    arx = arx_robot(official)
    if arx.NativeRedRig.configure_hand is not official.native_red.NativeRedRig.configure_hand:
        raise ValueError('Native controller differs from the approved Red runtime')
    bank = official.OUT / 'lemon_stack_diagnosis_20261203/training_region/red/red100.json'
    geometry = official.RED_OUT / 'arx_r5_20261201/control/geometry.json'
    cache = paired.output_root(args.arx_cache) / 'resets.json'
    legacy = paired.output_root(args.control)
    placements = paired.read_json(bank)['placements']
    profile = paired.read_json(geometry)
    resets = paired.read_json(cache)
    if (resets['placements_sha256'] != paired.sha256(bank) or
            resets['geometry_sha256'] != paired.sha256(geometry) or resets['mujoco'] != mujoco.__version__):
        raise ValueError('ARX reference requires matching frozen benchmark placements, geometry, and MuJoCo')
    if len(placements) != 100 or [x['index'] for x in placements] != list(range(100)):
        raise ValueError('Expected 100 certified placements in official order')
    if any(paired.sha256(Path(name)) != sha for name, sha in resets['model_sha256'].items()):
        raise ValueError('Certified ARX native model changed')
    indices = sorted(args.index) if args.index else list(range(args.first, args.stop))
    if not indices or len(indices) != len(set(indices)) or min(indices) < 0 or max(indices) >= len(placements):
        raise ValueError('Indices must be unique and in the frozen benchmark range')
    baseline = {row['episode']: row for file in legacy.glob('*/trials.json') for row in paired.read_json(file)}
    if set(baseline) != {p['id'] for p in placements}:
        raise ValueError('Original 100-case physical reference is incomplete')
    joint_file = geometry.with_name(ARX + '.json')
    if resets['reset_joints_sha256'] != paired.sha256(joint_file):
        raise ValueError('Certified reset joints changed')
    reset_joints = np.asarray(paired.read_json(joint_file)['reset_joints'])
    out = paired.output_root(args.output)
    out.mkdir(parents=True, exist_ok=False)
    rows = []
    for index in indices:
        placement = placements[index]
        frozen = resets['robots'][ARX][placement['id']]
        scene = locate(official.RED_OLD, official.RED_NEW, placement['source_episode'])
        if paired.sha256(scene / 'scene.xml') != frozen['scene_sha256']:
            raise ValueError('Certified ARX source scene changed')
        env = arx.NativeRedRig(scene, ARX, official.MENAGERIE, profile['offset_m'],
                               model_path=Path(frozen['model']), reset_q=reset_joints)
        try:
            if env.model.opt.disableflags & int(mujoco.mjtDisableBit.mjDSBL_CONTACT):
                raise ValueError('Native contacts disabled')
            env.set_scene(placement['red_spawn_xy_m'], placement['bowl_spawn_xy_m'])
            trial = arx.BlockTrial(env, index, arx.HOME)
            initial_bowl = trial.data.body('bowl_body').xpos.copy()
            np.testing.assert_allclose(trial.settled, frozen['red'], rtol=0., atol=1e-9)
            np.testing.assert_allclose(initial_bowl, frozen['bowl'], rtol=0., atol=1e-9)
            try:
                candidate, frames = calibrated_rollout(env, trial, arx, calibration)
            except FrameBudgetReached:
                candidate, frames = trial.calibration_partial
                candidate['status'] = 'episode_frame_budget'
            if trial.data.warning.number.any():
                raise RuntimeError(f"Mujoco numerical warning at {placement['id']}: {trial.data.warning.number.tolist()}")
            row = trial.report(env)
            trace_name = out / f"{placement['id']}.npz"
            np.savez_compressed(trace_name, qpos=trial.pose_trace, commands=np.asarray(trial.actions).reshape(-1, 8),
                                fps=arx.FPS)
            frame_name = out / f"{placement['id']}.frames.json"
            paired.write_json(frame_name, frames)
            old = baseline[placement['id']]
            if index != old['trial'] or str(scene) != old['scene_dir']:
                raise ValueError('Original physical reference placement identity changed')
            np.testing.assert_allclose(trial.settled, old['settled_xyz_m'], rtol=0., atol=1e-9)
            row.update(episode=placement['id'], source_episode=placement['source_episode'], scene_dir=str(scene),
                       initial_bowl_xyz_m=initial_bowl.tolist(), original_success=old['success'],
                       original_lifted=old['lifted'], calibrated_grasp=candidate, trace_sha256=paired.sha256(trace_name),
                       frame_log_sha256=paired.sha256(frame_name), physics_warnings=trial.data.warning.number.tolist())
            rows.append(row)
            print(index, candidate['status'], 'lift', int(row['lifted']), 'success', int(row['success']), flush=True)
        finally:
            env.close()
    paired.write_json(out / 'trials.json', rows)
    counts = {key: sum(row[key] for row in rows) for key in (
        'success', 'lifted', 'two_finger_contact', 'gripper_table_contact', 'placed_stable', 'contacted_bowl',
        'original_success', 'original_lifted',
    )}
    counts.update({key: sum(row['calibrated_grasp'].get(key, False) for row in rows)
                   for key in ('stable_pinch', 'verified_minilift', 'released')})
    receipt = dict(
        task='red', robot=ARX, variant='calibrated_known_position_reference',
        controller='official_native', policy_used=False, pose_source='simulator_positions',
        physics_contacts=True, native_table_guard=True, mujoco=mujoco.__version__, bank=str(bank), arx_cache=str(cache),
        geometry_sha256=paired.sha256(geometry), placements_sha256=paired.sha256(bank), native_models=resets['model_sha256'],
        runtime_controller_sha256=paired.sha256(Path(inspect.getsourcefile(arx.NativeRedRig.configure_hand))),
        reset_models_sha256=paired.sha256(cache), plan_source_sha256=paired.sha256(Path(calibration.__file__)),
        runner_source_sha256=paired.sha256(Path(__file__)), matched_baseline=str(legacy),
        trial_indices=indices, trials=len(rows), trials_sha256=paired.sha256(out / 'trials.json'),
        episode_limit_s=MAX_EPISODE_S, counts=counts,
    )
    paired.write_json(out / 'reference_receipt.json', receipt)
    print(receipt, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--arx-cache', type=Path, required=True)
    parser.add_argument('--control', type=Path, required=True)
    parser.add_argument('--index', type=int, action='append')
    parser.add_argument('--first', type=int, default=0)
    parser.add_argument('--stop', type=int, default=100)
    run(parser.parse_args())


if __name__ == '__main__':
    main()
