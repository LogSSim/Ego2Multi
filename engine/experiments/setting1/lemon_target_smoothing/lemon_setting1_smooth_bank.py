"""Smooth only the first open approach of the archived Setting 1 Lemon bank."""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys

import numpy as np


CURRENT = Path('/opt/ego2multi/workspace/data/humanego/paired_settings_20261202/lemon/free')
ARCHIVE = Path('/opt/ego2multi/workspace/others/humanego/two_head_marker_ICT_20261125/fixed_waypoints_replay_20261125')
CAPTURES = Path('/opt/ego2multi/workspace/data/humanego/two_head_marker_ICT_20261125')
OPTIMIZER = Path('/opt/ego2multi/workspace/code/HumanEgo/repo/scripts')
FPS = 15
BOUND_M = .020
REPLAY_SCALES = (1., .75, .50, .25, 0.)


def read(path):
    return json.loads(path.read_text())


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def write(path, value):
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    temporary.replace(path)


def distance_stats(points, times, target, gap):
    change = np.diff(np.linalg.norm(points - target, axis=1))[np.diff(times) <= gap]
    return dict(pairs=len(change), increasing_pairs=int((change > 1e-7).sum()),
                max_increase_mm=float(1000 * max(0., change.max(initial=0.))))


def smooth(positions, times, target, config, optimize):
    """Use the longest feasible continuous suffix of the first open phase."""
    if len(positions) < 3:
        return positions.copy(), dict(status='short_approach', start=None, stop=len(positions), attempts=[])
    radius = np.linalg.norm(positions - target, axis=1)
    gaps = np.flatnonzero(np.diff(times) > config.max_frame_gap_s)
    start = int(gaps[-1] + 1) if len(gaps) else 0
    attempts = []
    for begin in range(start, len(positions) - 2):
        r = radius[begin:]
        low, high = np.maximum(0., r - config.max_change_m), r + config.max_change_m
        low[[0, -1]], high[[0, -1]] = r[[0, -1]], r[[0, -1]]
        at_target = r <= 1e-12
        low[at_target], high[at_target] = 0., 0.
        if (np.maximum.accumulate(low[::-1])[::-1] > high + 1e-10).any():
            continue
        fitted, detail = optimize(times[begin:], positions[begin:], target, config)
        attempts.append(dict(start=begin, status=detail['status']))
        if detail['accepted']:
            out = positions.copy()
            out[begin:] = fitted
            np.testing.assert_array_equal(out[[0, -1]], positions[[0, -1]])
            return out, dict(status=detail['status'], start=begin, stop=len(positions),
                             continuous_tail_start=start, attempts=attempts, optimizer=detail)
    return positions.copy(), dict(status='no_feasible_continuous_suffix', start=None,
                                  stop=len(positions), continuous_tail_start=start, attempts=attempts)


def original_rows(source):
    rows = sorted(read(source / 'replays.json'), key=lambda row: (row['role'], row['id']))
    assert len(rows) == len({r['id'] for r in rows}) == 384
    assert Counter(r['role'] for r in rows) == {'train': 320, 'validation': 64}
    assert all(r['robot'] == 'free_gripper' for r in rows)
    return rows


class ReplayBank:
    def __init__(self, source, optimizer):
        import h5py
        import mujoco
        from eval_rollout import ContactScene, Trial
        from scipy.spatial.transform import Rotation
        from settings import SCENE

        sys.path.insert(0, str(optimizer))
        from pickplace_trajectory_optimization import PickPlaceConfig, optimize_phase

        self.h5py, self.mj, self.Trial, self.Rotation = h5py, mujoco, Trial, Rotation
        self.scene = SCENE
        self.environment = ContactScene(mujoco.MjModel.from_xml_path(str(SCENE / 'scene.xml')),
                                        read(SCENE / 'reconstruction.json'))
        self.optimizer = optimize_phase
        self.optimizer_source = optimizer / 'pickplace_trajectory_optimization.py'
        self.config = PickPlaceConfig(max_change_m=BOUND_M)
        self.source = source
        self.archive_receipts = {row['episode']: row for row in read(ARCHIVE / 'summary.json')['per_episode']}
        self.canonical = {r['source_episode']: r for r in original_rows(source)
                          if r['kind'] == 'recorded_verified'}
        assert len(self.canonical) == 50
        self.initial_cache = {}

    def provenance(self, row):
        source = row['source_episode']
        if source not in self.initial_cache:
            receipt = self.archive_receipts[source]
            trace = ARCHIVE / f"trace_{receipt['trial']:02}.npz"
            with np.load(trace, allow_pickle=False) as f:
                initial_hand = f['source_T_marker_grasp'][0]
                source_ns = f['source_head_image_timestamp_ns']
                original_states = f['qpos']
                original_commands = f['commands_xyz_quat_xyzw_grasp']
            with self.h5py.File(CAPTURES / (source + '.h5'), 'r') as f:
                initial_fruit = f['T_marker_lemon_replay'][0]
                np.testing.assert_array_equal(source_ns, f['head_image_timestamp_ns'][:])
            canonical_file = self.source / 'physics' / (self.canonical[source]['id'] + '.npz')
            with np.load(canonical_file, allow_pickle=False) as original:
                canonical = original['qpos'][0]
            if receipt['success']:
                np.testing.assert_array_equal(canonical, original_states[0])
            else:
                initial_fruit = self.pose_for_fruit(original_states[0, :7])
            self.initial_cache[source] = (bool(receipt['success']), initial_hand, initial_fruit,
                                          source_ns, original_commands, canonical)
        return self.initial_cache[source]

    def pose_for_fruit(self, fruit):
        pose = np.eye(4)
        pose[:3, :3] = self.Rotation.from_quat(fruit[[4, 5, 6, 3]]).as_matrix()
        pose[:3, 3] = fruit[:3]
        return pose

    def initial_conditions(self, row, command_count):
        archived, hand, fruit, source_ns, _, canonical = self.provenance(row)
        env = self.environment
        if row['kind'] == 'physical_retarget':
            data = self.mj.MjData(env.model)
            data.qpos[:] = canonical
            self.mj.mj_forward(env.model, data)
            hand = env.hand_pose(data).copy()
            fruit = self.pose_for_fruit(canonical[:7])
            shift = np.asarray(row['shift_m'])
            hand[:2, 3] += shift
            fruit[:2, 3] += shift
        if row['kind'] != 'recorded_verified' or not archived:
            time_s = np.arange(command_count, dtype=float) / FPS
            return hand, fruit, time_s, None, None

        ticks = np.rint((source_ns - source_ns[0]) / (1e9 * env.dt)).astype(int)
        holds = command_count - len(ticks) + 1
        assert holds == 8
        steps = np.r_[np.diff(ticks), np.full(holds, round(1 / (FPS * env.dt)), int)]
        hold_ns = np.rint(np.arange(1, holds + 1) * steps[-1] * env.dt * 1e9).astype(np.int64)
        source_stamps = np.r_[source_ns[1:], source_ns[-1] + hold_ns]
        time_s = (source_stamps - source_stamps[0]) / 1e9
        return hand, fruit, time_s, steps, source_stamps

    def replay(self, row, commands, rotations, initial_hand, initial_fruit, steps):
        env = self.environment
        trial_index = int(row['id'].rsplit('_', 1)[1])
        trial = self.Trial(env, trial_index, initial_fruit[:2, 3], initial_hand, 0,
                           initial_lemon_pose=initial_fruit)
        for i, (command, rotation) in enumerate(zip(commands, rotations, strict=True)):
            trial.advance(env, command[:3], rotation, bool(command[-1]), limit_motion=False,
                          steps=None if steps is None else int(steps[i]))
        output = np.asarray(trial.pose_trace)
        np.testing.assert_array_equal(np.asarray(trial.actions)[:, -1], commands[:, -1])
        summary = trial.report(env)
        warnings = np.flatnonzero(trial.data.warning.number).tolist()
        return output, summary, warnings

    def prepare(self, row, dest):
        identity = row['id']
        baseline_file = self.source / 'physics' / (identity + '.npz')
        actual_sha = sha(baseline_file)
        assert actual_sha == row['trace_sha256'], f'{identity} original checksum mismatch'
        with np.load(baseline_file, allow_pickle=False) as f:
            original, states = f['commands'], f['qpos']
        assert original.shape == (len(states) - 1, 8) and np.isfinite(original).all()
        assert (np.isin(original[:, -1], (0., 1.))).all() and original[0, -1] == 0.
        close = int(np.flatnonzero(original[:, -1])[0])
        hand, fruit, times, steps, source_ns = self.initial_conditions(row, len(original))
        assert (np.diff(times) > 0).all()
        target = states[0, :3].copy()
        initial = original[:close, :3]
        optimized, diagnostics = smooth(initial, times[:close], target, self.config, self.optimizer)
        displacement = optimized - initial
        changed = int((np.linalg.norm(displacement, axis=1) > 1e-10).sum())
        scales = REPLAY_SCALES if changed else (0.,)
        rotations = self.Rotation.from_quat(original[:, 3:7]).as_matrix()
        baseline = distance_stats(initial, times[:close], target, self.config.max_frame_gap_s)
        npz = dest / (identity + '.npz')
        source_report = dict(row, source_trace_sha256=actual_sha, source_lift_mm=row['lift_mm'],
                             source_initial_xy_m=row['initial_xy_m'], target_marker_m=target.tolist(),
                             target_definition='settled training object center before any action',
                             original_first_close=close, optimizer_diagnostics=diagnostics,
                             proposed_changed_frames=changed, before_distance=baseline,
                             original_first_close_time_s=float(times[close]), attempted_replays=[])
        for strength in scales:
            cmd = original.copy()
            cmd[:close, :3] += strength * displacement
            np.testing.assert_array_equal(cmd[close:], original[close:])
            np.testing.assert_array_equal(cmd[:, 3:], original[:, 3:])
            np.testing.assert_array_equal(cmd[[0, close - 1]], original[[0, close - 1]])
            try:
                qpos, metrics, warnings = self.replay(row, cmd, rotations, hand, fruit, steps)
            except ValueError as error:
                if not str(error).startswith('Unstable spawn'):
                    raise
                source_report['attempted_replays'].append(dict(strength=strength, spawn_error=str(error)))
                continue
            state_ok = qpos.shape == states.shape and np.isfinite(qpos).all()
            # Verify that the archive setup was reconstructed with its original physical initial state.
            initial_error_mm = float(1000 * np.linalg.norm(qpos[0, :3] - target))
            good = metrics['success'] and not warnings and state_ok and initial_error_mm <= .1
            source_report['attempted_replays'].append(dict(strength=strength, success=bool(good),
                   placement_success=metrics['success'], lift_mm=metrics['max_lift_mm'], warnings=warnings,
                   valid_trace=bool(state_ok), initial_fruit_reconstruction_error_mm=initial_error_mm))
            if not good:
                continue
            verified = dict(commands=cmd, qpos=qpos, time_s=times)
            if source_ns is not None:
                verified['source_head_image_timestamp_ns'] = source_ns
                verified['physics_steps'] = steps
            temporary = npz.with_suffix('.npz.tmp')
            with temporary.open('wb') as stream:
                np.savez_compressed(stream, **verified)
            temporary.replace(npz)
            status = ('smoothing_verified' if strength else
                      'archived_after_physics_rejection' if changed else diagnostics['status'])
            actual = np.linalg.norm(cmd[:, :3] - original[:, :3], axis=1)
            return dict(source_report, status=status, success=True, trace_sha256=sha(npz),
                        chosen_strength=strength, smoothing_changed_frames=int((actual > 1e-10).sum()),
                        max_position_change_mm=float(1000 * actual.max(initial=0.)),
                        after_distance=distance_stats(cmd[:close, :3], times[:close], target,
                                                      self.config.max_frame_gap_s),
                        initial_xy_m=metrics['settled_xyz_m'][:2], lift_mm=metrics['max_lift_mm'],
                        stable_release_s=metrics['stable_release_s'], table_contact=metrics['gripper_table_contact'])
        return dict(source_report, status='all_physical_replays_failed', success=False,
                    trace_sha256=None, smoothing_changed_frames=0)


def prepare(args):
    if not 0 <= args.shard < args.shards:
        raise ValueError('Require 0 <= shard < shards')
    rows = original_rows(args.source)[args.shard::args.shards]
    dest = args.bank / 'physics'
    dest.mkdir(parents=True, exist_ok=True)
    protocol = ReplayBank(args.source, args.optimizer_source)
    failures = []
    for row in rows:
        stamp = dest / (row['id'] + '.json')
        if stamp.is_file():
            result = read(stamp)
            assert result['source_trace_sha256'] == row['trace_sha256']
            if result['success']:
                assert sha(stamp.with_suffix('.npz')) == result['trace_sha256']
                continue
        result = protocol.prepare(row, dest)
        write(stamp, result)
        if not result['success']:
            failures.append(row['id'])
        print(row['id'], result['status'], result['smoothing_changed_frames'], flush=True)
    if failures:
        raise ValueError(f'{len(failures)} physical replay failures: {failures}')


def finish(args):
    expected = original_rows(args.source)
    records, missing, failed = [], [], []
    for row in expected:
        path = args.bank / 'physics' / (row['id'] + '.json')
        if not path.is_file():
            missing.append(row['id'])
            continue
        result = read(path)
        assert result['id'] == row['id'] and result['source_trace_sha256'] == row['trace_sha256']
        if not result['success']:
            failed.append(row['id'])
            continue
        assert sha(path.with_suffix('.npz')) == result['trace_sha256']
        records.append(result)
    summary = dict(expected=len(expected), succeeded=len(records), missing=missing, failed=failed,
                   source_replay_manifest_sha256=sha(args.source / 'replays.json'),
                   optimizer_source_sha256=sha(args.optimizer_source / 'pickplace_trajectory_optimization.py'),
                   status_counts=dict(Counter(r['status'] for r in records)), splits={})
    for name in ('train', 'validation'):
        selected = [r for r in records if r['role'] == name]
        summary['splits'][name] = dict(
            traces=len(selected), changed_traces=sum(r['smoothing_changed_frames'] > 0 for r in selected),
            changed_frames=sum(r['smoothing_changed_frames'] for r in selected),
            before_distance_regressions=sum(r['before_distance']['increasing_pairs'] for r in selected),
            after_distance_regressions=sum(r['after_distance']['increasing_pairs'] for r in selected),
            max_position_change_mm=max((r['max_position_change_mm'] for r in selected), default=0.),
            chosen_strength=dict(Counter(str(r['chosen_strength']) for r in selected)))
    write(args.bank / 'smoothing_summary.json', summary)
    if missing or failed:
        raise ValueError(f'Bank incomplete: {len(missing)} missing and {len(failed)} failed')
    write(args.bank / 'replays.json', records)
    print(json.dumps(summary, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase', choices=('prepare', 'finish'))
    parser.add_argument('--bank', type=Path, required=True)
    parser.add_argument('--source', type=Path, default=CURRENT)
    parser.add_argument('--optimizer-source', type=Path, default=OPTIMIZER)
    parser.add_argument('--shard', type=int, default=0)
    parser.add_argument('--shards', type=int, default=1)
    args = parser.parse_args()
    if args.bank.resolve() == args.source.resolve():
        raise ValueError('Use an isolated output bank')
    (prepare if args.phase == 'prepare' else finish)(args)


if __name__ == '__main__':
    main()
