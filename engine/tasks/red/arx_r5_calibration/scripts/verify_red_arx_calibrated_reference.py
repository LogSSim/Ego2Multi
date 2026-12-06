"""Validate paired original and calibrated reference results on the 100-case Red bank."""

import argparse
from collections import Counter, defaultdict
from functools import lru_cache
from hashlib import file_digest
import json
from math import dist
from pathlib import Path
from statistics import median


METRICS = ('success', 'lifted', 'two_finger_contact', 'gripper_table_contact', 'placed_stable', 'contacted_bowl')
TRACKED = ('stable_pinch', 'verified_minilift', 'released')


def read(path):
    return json.loads(path.read_text())


@lru_cache(maxsize=None)
def digest(path):
    with path.open('rb') as fh:
        return file_digest(fh, 'sha256').hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def verify_legacy(root, source):
    rows = {}
    for receipt_file in sorted(root.glob('*/reference_receipt.json')):
        receipt = read(receipt_file)
        require(receipt['variant'] == 'known_position_reference' and receipt['controller'] == 'official',
                f'Unexpected old reference at {receipt_file}')
        for key in ('placements_sha256', 'geometry_sha256', 'reset_models_sha256'):
            require(receipt[key] == source[key], f'Original {key} differs at {receipt_file}')
        path = receipt_file.with_name('trials.json')
        require(digest(path) == receipt['trials_sha256'], f'Original trial digest mismatch at {path}')
        for row in read(path):
            i = row['trial']
            require(i not in rows and not any(row['physics_warnings']), f'Invalid original row {i}')
            rows[i] = row
    require(sorted(rows) == list(range(100)), 'Expected exact 100 original physical reference rows')
    return rows


def verify_new(root, old, source):
    cols = ('task', 'robot', 'variant', 'controller', 'policy_used', 'pose_source', 'physics_contacts',
            'native_table_guard', 'mujoco', 'placements_sha256', 'geometry_sha256', 'reset_models_sha256',
            'native_models', 'runtime_controller_sha256', 'plan_source_sha256', 'runner_source_sha256',
            'episode_limit_s')
    rows = {}
    for receipt_file in sorted(root.glob('*/reference_receipt.json')):
        receipt = read(receipt_file)
        for key in cols:
            require(receipt[key] == source[key], f'Calibration provenance {key} changed at {receipt_file}')
        path = receipt_file.with_name('trials.json')
        require(digest(path) == receipt['trials_sha256'], f'Calibrated trials digest mismatch at {path}')
        batch = read(path)
        require(receipt['trial_indices'] == [r['trial'] for r in batch], f'Shard index receipt mismatch at {path}')
        require(receipt['trials'] == len(batch), f'Shard count differs at {path}')
        flags = METRICS + ('original_success', 'original_lifted')
        counts = {key: sum(r[key] for r in batch) for key in flags}
        counts.update({key: sum(r['calibrated_grasp'].get(key, False) for r in batch) for key in TRACKED})
        require(receipt['counts'] == counts, f'Shard metric counts differ at {path}')
        for row in batch:
            i = row['trial']
            episode = row['episode']
            calibration = row['calibrated_grasp']
            require(i not in rows, f'Duplicate calibrated trial index {i}')
            expected = old[i]
            for key in ('episode', 'initial_xy_m', 'settled_xyz_m', 'scene_dir'):
                require(row[key] == expected[key], f'Different model/reset/layout {key} at trial {i}')
            for key in ('success', 'lifted'):
                require(row[f'original_{key}'] == expected[key], f'Original {key} mismatch at trial {i}')
            require(not any(row['physics_warnings']) and row['frames'] <= 15 * receipt['episode_limit_s'],
                    f'Calibrated rollouts had warning or exceeded time at trial {i}')
            for filename, key in ((f'{episode}.npz', 'trace_sha256'), (f'{episode}.frames.json', 'frame_log_sha256')):
                require(digest(path.with_name(filename)) == row[key], f'Calibrated trace digest differs for {filename}')
            frames = read(path.with_name(f'{episode}.frames.json'))
            require(len(frames) == row['frames'], f'Calibrated rollout frame count differs for {episode}')
            if row['success']:
                require(all(row[k] for k in ('lifted', 'placed_stable', 'resting_in_bowl')) and
                        all(calibration[k] for k in TRACKED), f'Calibrated success failed native or contact gate at {i}')
            rows[i] = row
    return rows


def compare(original, candidate, indices):
    before = [original[i] for i in indices]
    after = [candidate[i] for i in indices]
    if not after:
        return {'count': 0}
    result = {'count': len(after), 'original': {key: sum(r[key] for r in before) for key in METRICS},
              'calibrated': {key: sum(r[key] for r in after) for key in METRICS}}
    result['stages'] = {key: sum(r['calibrated_grasp'].get(key, False) for r in after) for key in TRACKED}
    result['statuses'] = dict(Counter(r['calibrated_grasp']['status'] for r in after))
    result['success_gains'] = [y['episode'] for x, y in zip(before, after, strict=True) if y['success'] and not x['success']]
    result['success_losses'] = [y['episode'] for x, y in zip(before, after, strict=True) if x['success'] and not y['success']]
    offsets = [1000 * dist(r['calibrated_grasp']['carry_offset_correction_m'], [0, 0, 0]) for r in after
               if 'carry_offset_correction_m' in r['calibrated_grasp']]
    if offsets:
        result['median_carry_offset_correction_mm'] = round(median(offsets), 3)
    result['median_final_cube_bowl_distance_mm'] = [round(median(r['final_center_distance_mm'] for r in group), 3)
                                                   for group in (before, after)]
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--full', type=Path, required=True)
    parser.add_argument('--pilot', type=Path, required=True)
    parser.add_argument('--code', type=Path, required=True)
    parser.add_argument('--allow-partial', action='store_true')
    args = parser.parse_args()
    source = read(sorted(args.pilot.glob('*/reference_receipt.json'))[0])
    require(source['variant'] == 'calibrated_known_position_reference' and source['controller'] == 'official_native' and
            source['physics_contacts'] and source['native_table_guard'] and source['policy_used'] is False and
            source['pose_source'] == 'simulator_positions', 'Wrong calibrated physical reference settings')
    require(source['plan_source_sha256'] == digest(args.code / 'red_arx_calibrated_motion.py') and
            source['runner_source_sha256'] == digest(args.code / 'eval_red_arx_calibrated_reference.py'),
            'Frozen executable code differs from pilot receipt')
    require(digest(Path(source['bank'])) == source['placements_sha256'] and
            digest(Path(source['arx_cache'])) == source['reset_models_sha256'], 'Current frozen benchmark hash mismatch')
    require(all(digest(Path(name)) == sha for name, sha in source['native_models'].items()), 'Native MJB changed')
    original = verify_legacy(Path(source['matched_baseline']), source)
    pilot = verify_new(args.pilot, original, source)
    full = verify_new(args.full, original, source)
    require(sorted(pilot) == [6, 14, 26, 34, 46, 54, 66, 74, 86, 94], 'Unapproved pilot cohort')
    require(args.allow_partial or sorted(full) == list(range(100)), 'Expected exact 100 calibrated physical reference rows')
    for i in full.keys() & pilot.keys():
        require(full[i] == pilot[i], f'Frozen pilot result did not reproduce at layout {i}')
    captures = defaultdict(list)
    for i in sorted(full):
        captures[full[i]['source_episode']].append(i)
    result = dict(
        provenance={key: source[key] for key in ('placements_sha256', 'plan_source_sha256', 'runner_source_sha256')},
        pilot=compare(original, pilot, sorted(pilot)),
        full=compare(original, full, sorted(full)),
        after_pilot=compare(original, full, sorted(full.keys() - pilot.keys())),
        captures={source_episode: compare(original, full, group) for source_episode, group in captures.items()},
    )
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
