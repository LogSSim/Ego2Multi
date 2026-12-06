"""Verify common inputs, aligned camera ablations, and complete paired results."""

import argparse
import hashlib
import json
from pathlib import Path

from run_lemon_aligned_campaign import ARMS, CONDITIONS, ROOT, SPANS, VIEWS


PAIR_KEYS = ('checkpoint_sha256', 'manifest_sha256', 'placements_sha256', 'scene_sha256',
             'initial_configuration_sha256', 'profile_sha256', 'source_sha256', 'table_guard',
             'execution', 'controller', 'canonical_schema', 'native_model_sha256', 'force_threshold_n', 'force_hold_s')
METRICS = dict(successes='success', lifted='lifted', bilateral='two_finger_contact',
               table_contact='gripper_table_contact', calibrated='calibrated')


def read(path):
    return json.loads(path.read_text())


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def validate_cell(robot, condition, view):
    folder = ROOT / 'raw' / robot / condition / view
    layout = 'fix' if view == 'single' else 'fix_right'
    spans = [(first, stop, folder / f'{first:03}-{stop:03}') for first, stop in SPANS]
    if any(not (path / 'receipt.json').is_file() for _, _, path in spans):
        return None
    rows, evidence, resets, receipts = [], [], [], []
    for first, stop, path in spans:
        stamp = read(path / 'receipt.json')
        if (stamp['robot'], stamp['view'], stamp['condition'], stamp['camera_layout'], stamp['first'], stamp['stop']) != (
            robot, view, condition, layout, first, stop,
        ):
            raise ValueError(f'Incorrect inference config: {path}')
        if (stamp['table_guard'], stamp['controller'], stamp['physics_contacts_enabled'], stamp['front_depth_used_for_pose']) != (
            'native_unchanged', 'official', True, True,
        ):
            raise ValueError(f'Incompatible native controller or depth: {path}')
        expected_cameras = ['front'] if view == 'single' else ['front', 'right']
        if stamp['policy_rgb_cameras'] != expected_cameras:
            raise ValueError(f'Incorrect learned RGB view set: {path}')
        if view == 'single' and (stamp['adapter_pose_cameras'] != ['front'] or stamp['side_fruit_observations']
                                 or stamp['side_ring_observations']):
            raise ValueError(f'Leaked side-camera pose in front-only comparison: {path}')
        raw = path / 'trials.json'
        if digest(raw) != stamp['trials_sha256']:
            raise ValueError(f'Modified raw record: {raw}')
        part = read(raw)
        part_resets = read(path / 'resets.json')
        expected_ids = list(range(first, stop))
        if [r['trial'] for r in part] != expected_ids or [r['trial'] for r in part_resets] != expected_ids:
            raise ValueError(f'Shard does not match intended paired layout IDs: {raw}')
        for row in part:
            trace = path / f'trace_{row["trial"]:02}.npz'
            if not trace.is_file():
                raise FileNotFoundError(trace)
        for metric in METRICS.values():
            if sum(bool(r[metric]) for r in part) != stamp['counts'][metric]:
                raise ValueError(f'Summary count inconsistent with raw trials: {metric} {raw}')
        evidence.append(dict(path=str(raw), first=first, stop=stop, sha256=stamp['trials_sha256']))
        resets.extend(part_resets)
        rows.extend(part)
        receipts.append(stamp)
    stamp = receipts[0]
    if any(any(other[k] != stamp[k] for k in PAIR_KEYS) for other in receipts[1:]):
        raise ValueError(f'Shards do not share a checkpoint, fixture, and controller: {folder}')
    summary = dict(task='lemon', setting='free', robot=robot, condition=condition, view=view, trials=len(rows),
                   **{k: sum(bool(r[v]) for r in rows) for k, v in METRICS.items()},
                   **{key: stamp[key] for key in PAIR_KEYS}, trial_ids=[r['trial'] for r in rows], raw_shards=evidence,
                   adapter_attempts=sum(s['adapter_attempts'] for s in receipts), pinch_verified=sum(s['pinch_verified'] for s in receipts),
                   side_fruit_observations=sum(s['side_fruit_observations'] for s in receipts),
                   side_ring_observations=sum(s['side_ring_observations'] for s in receipts))
    return summary, rows, resets


def first_front(row):
    observations = row['observations']
    if not observations:
        return None
    observation = observations[0]
    if observation['frame'] != 0:
        raise ValueError(f'Expected first observation at reset for trial {row["trial"]}')
    return observation['identical_front_inputs']


def pair_cells(single, dual):
    one, a, a_reset = single
    two, b, b_reset = dual
    if any(one[key] != two[key] for key in PAIR_KEYS) or a_reset != b_reset:
        raise ValueError(f'Pair used a different fixture, reset, checkpoint, or adapter: {one["robot"]}/{one["condition"]}')
    front_match, only_single, only_dual = [], [], []
    for x, y in zip(a, b, strict=True):
        if (x['trial'] != y['trial'] or x['initial_xy_m'] != y['initial_xy_m']
                or x['settled_xyz_m'] != y['settled_xyz_m']):
            raise ValueError(f'Pair changed initial placement: {one["robot"]}/{one["condition"]}/{x["trial"]}')
        front_a, front_b = first_front(x), first_front(y)
        if front_a != front_b:
            raise ValueError(f'Pair changed front camera or pose before first action: {one["robot"]}/{one["condition"]}/{x["trial"]}')
        if front_a is not None:
            front_match.append(x['trial'])
        if x['success'] and not y['success']:
            only_single.append(x['trial'])
        if y['success'] and not x['success']:
            only_dual.append(x['trial'])
    return dict(task='lemon', robot=one['robot'], condition=one['condition'], trials=one['trials'],
                both_success=one['successes'] - len(only_single), delta_successes=two['successes'] - one['successes'],
                only_single_trial_ids=only_single, only_dual_trial_ids=only_dual,
                identical_initial_front_trial_ids=front_match)


def audit():
    cells, matches, pending = [], [], []
    for robot in ARMS:
        for condition in CONDITIONS:
            complete = {}
            for view in VIEWS:
                report = validate_cell(robot, condition, view)
                if report is None:
                    pending.append(dict(robot=robot, condition=condition, view=view))
                else:
                    complete[view] = report
                    cells.append(report[0])
            if len(complete) == 2:
                matches.append(pair_cells(complete['single'], complete['dual']))
    for key in ('checkpoint_sha256', 'manifest_sha256', 'placements_sha256', 'scene_sha256', 'execution', 'controller'):
        if len({r[key] for r in cells}) > 1:
            raise ValueError(f'Mixed across the aligned experiment: {key}')
    return dict(task='lemon', setting='free', complete=len(cells), total=32, cells=cells, pairs=matches, pending=pending)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--save', action='store_true')
    args = parser.parse_args()
    result = audit()
    if args.save:
        if result['pending']:
            raise ValueError('Wait for all 32 cells before export')
        with (ROOT / 'aligned_results.json').open('x') as file:
            json.dump(result, file, indent=2)
            file.write('\n')
    print(json.dumps(dict(complete=result['complete'], total=result['total'], pending=result['pending'],
                          cells=[{k: row[k] for k in ('robot', 'condition', 'view', 'trials', *METRICS)}
                                 for row in result['cells']],
                          matched=len(result['pairs'])), indent=2))


if __name__ == '__main__':
    main()
