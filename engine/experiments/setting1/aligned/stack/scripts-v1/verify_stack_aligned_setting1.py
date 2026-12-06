"""Audit the 32 matched single-front and dual-view Stack Setting 1 cells."""

import argparse
from collections import Counter
from functools import lru_cache
from hashlib import file_digest
from itertools import product
import json
from math import dist
from pathlib import Path

from eval_stack_aligned_setting1 import ARX_DEFAULT_BANK, CONDITIONS, ROBOTS, VIEWS
from run_stack_aligned_setting1 import RANGES


PARENT = Path('/opt/ego2multi/workspace/others/humanego/paired_settings_20261202/lemon_stack_diagnosis_20261203/training_region/stack100.json')
METRICS = {
    'successes': 'success',
    'lifted': 'lifted',
    'bilateral': 'two_finger_contact',
    'table_contact': 'gripper_table_contact',
    'stable_placement': 'placed_stable',
    'calibrated': 'calibrated',
}


def read(path):
    return json.loads(path.read_text())


@lru_cache(maxsize=None)
def digest(path):
    with path.open('rb') as file:
        return file_digest(file, 'sha256').hexdigest()


def require(ok, note):
    if not ok:
        raise ValueError(note)


def receipt_counts(rows):
    return {k: sum(bool(row[k]) for row in rows) for k in METRICS.values()}


def row_evidence(row, layout, robot, condition, view, directory):
    origin = f"{robot}/{condition}/{view}/{row['episode']}"
    require(row['episode'] == layout['id'] and row['trial'] == layout['index'], f'Wrong trial at {origin}')
    reset = row['reset']
    require(reset['source_episode'] == layout['source_episode'], f'Source capture mismatch at {origin}')
    for color in ('red', 'green'):
        original = layout['initial_by_robot'][robot][f'{color}_settled_xyz_m']
        require(dist(original, reset[f'{color}_initial_xyz_m']) <= 1e-8, f'Reset {color} changed at {origin}')
    occluded = condition in ('fixed_screen', 'fixed_black')
    require(bool(reset['occluder']) == occluded, f'Wrong occlusion setup at {origin}')
    require(digest(directory / f"{row['episode']}.npz") == row['trace_sha256'], f'Trace changed at {origin}')
    observations = row['observations']
    require(bool(observations) == bool(row['calibrated']), f'Wrong observation availability at {origin}')
    counts = Counter()
    for obs in observations:
        require(obs['policy_views'] == (1 if view == 'single' else 2), f'Wrong policy input shape at {origin}')
        require(obs['front_rgb_masked'] == obs['front_depth_masked'] == occluded, f'Unequal front masking at {origin}')
        for i, color in enumerate(('green', 'red')):
            source = obs['pose_sources'][color]
            front, side = obs['view_valid']['front'][i], obs['view_valid']['side'][i]
            expected = 'front' if front else 'side' if side else 'missing'
            require(source == expected, f'Wrong front-first pose priority at {origin}')
            require(view != 'single' or not side, f'Single-front acquired side pose data at {origin}')
            counts[f'{color}_{source}'] += 1
    attempt = row['early_grasp']['attempt']
    if 'estimate_frame' in attempt:
        frame = next((obs for obs in observations if obs['frame'] == attempt['estimate_frame']), None)
        require(frame and frame['pose_sources']['red'] != 'missing', f'No camera source for adapter estimate at {origin}')
        counts[f"pickup_{frame['pose_sources']['red']}"] += 1
    if row['success']:
        require(all(row[k] for k in ('lifted', 'two_finger_contact', 'placed_stable', 'resting_on_green')) and
                row['stable_release_s'] >= .5 - 1e-8, f'Unqualified Stack success at {origin}')
    return counts


def stack_cell(root, robot, condition, view, bank_path, bank, expected, allow_partial):
    rows, receipts = {}, []
    sources = Counter()
    for first, stop in RANGES:
        shard = root / robot / condition / view / f'{first:03d}-{stop:03d}'
        receipt_path = shard / 'receipt.json'
        if allow_partial and not receipt_path.exists():
            continue
        receipt = read(receipt_path)
        required = dict(expected, task='stack', setting='free', condition=condition, view=view, robot=robot,
                        method='single_fix' if view == 'single' else 'ours', planning_views=1 if view == 'single' else 2,
                        front_rgbd=True, right_rgbd=view == 'dual', adapter='feedback_pose',
                        native_guard='official', physics_contacts_enabled=True,
                        source_protocol='front_first_visible_rgbd_cube_centers_v1',
                        front_rgb_and_depth_masked=condition in ('fixed_screen', 'fixed_black'),
                        first=first, stop=stop, placements_sha256=digest(bank_path),
                        manifest_sha256=bank['source_manifest_sha256'],
                        native_models_sha256={ep: v['native_model_sha256'] for ep, v in bank['native_models'][robot].items()})
        for key, value in required.items():
            require(receipt.get(key) == value, f'Shard {key} differs at {shard}')
        trial_path = shard / 'trials.json'
        require(receipt['trials_sha256'] == digest(trial_path), f'Shard trial file changed at {shard}')
        batch = read(trial_path)
        require(receipt['trials'] == len(batch) == stop - first, f'Incomplete aligned shard at {shard}')
        require(receipt['placement_indices'] == [r['trial'] for r in batch] == list(range(first, stop)),
                f'Shard layout order differs at {shard}')
        require(receipt['counts'] == receipt_counts(batch), f'Shard receipt counts differ at {shard}')
        for row in batch:
            i = row['trial']
            require(i not in rows, f'Duplicated layout at {shard}/{i}')
            sources.update(row_evidence(row, bank['placements'][i], robot, condition, view, shard))
            rows[i] = row
        receipts.append(dict(path=str(receipt_path), sha256=digest(receipt_path), first=first, stop=stop))
    require(allow_partial or sorted(rows) == list(range(100)), f'Incomplete cell {robot}/{condition}/{view}')
    result = dict(task='stack', robot=robot, condition=condition, view=view, trials=len(rows),
                  trial_indices=sorted(rows), receipts=receipts, placements_sha256=digest(bank_path),
                  observation_pose_sources=dict(sources),
                  force_verified=sum(r['early_grasp']['attempt']['force_verified'] for r in rows.values()), **expected)
    result.update({tag: sum(row[k] for row in rows.values()) for tag, k in METRICS.items()})
    return result, rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True, help='Stack campaign directory with cells and scripts-v1')
    parser.add_argument('--parent', type=Path, default=PARENT)
    parser.add_argument('--arx-bank', type=Path, default=ARX_DEFAULT_BANK)
    parser.add_argument('--allow-partial', action='store_true')
    args = parser.parse_args()
    parent_hash = digest(args.parent)
    parent_bank, arx_bank = read(args.parent), read(args.arx_bank)
    require(arx_bank['source_latest_placements_sha256'] == parent_hash, 'ARX bank does not derive from exact parent')
    native = ('xarm7', 'panda', 'ur5e')
    for robot in ROBOTS:
        bank = parent_bank if robot in native else arx_bank
        for config in bank['native_models'][robot].values():
            require(digest(Path(config['native_model'])) == config['native_model_sha256'], 'Native model has changed')
    archived = [r for r in read(args.parent.parent / 'final/results.json')['cells']
                if (r['task'], r['setting'], r['method'], r['condition']) == ('stack', 'free', 'ours', 'fixed')]
    approved = {r['checkpoint_sha256'] for r in archived}
    require(len(approved) == 1 and len(archived) == 4, 'Frozen Stack weight proof changed')
    expected = dict(checkpoint_sha256=approved.pop(), original_placements_sha256=parent_hash,
                    adapter_sha256=digest(args.root / 'scripts-v1/eval_stack_setting1_feedback_hold.py'),
                    runner_sha256=digest(args.root / 'scripts-v1/eval_stack_aligned_setting1.py'))
    cell_data, paired = [], []
    for robot, condition in product(ROBOTS, CONDITIONS):
        bank_path, bank = (args.parent, parent_bank) if robot in native else (args.arx_bank, arx_bank)
        left, right = (stack_cell(args.root / 'cells', robot, condition, view, bank_path, bank,
                                  expected, args.allow_partial) for view in VIEWS)
        cell_data.extend((left[0], right[0]))
        one, two = left[1], right[1]
        ids = sorted(one.keys() & two.keys())
        for i in ids:
            require(one[i]['reset'] == two[i]['reset'], f'Paired calibration/reset differs at {robot}/{condition}/{i}')
        changes = {tag: dict(
            gains=[two[i]['episode'] for i in ids if two[i][key] and not one[i][key]],
            losses=[two[i]['episode'] for i in ids if one[i][key] and not two[i][key]],
        ) for tag, key in METRICS.items()}
        paired.append(dict(task='stack', robot=robot, condition=condition, count=len(ids), indices=ids,
                           single={tag: sum(one[i][key] for i in ids) for tag, key in METRICS.items()},
                           dual={tag: sum(two[i][key] for i in ids) for tag, key in METRICS.items()}, changes=changes))
    print(json.dumps(dict(provenance=expected, cells=cell_data, matched_view_pairs=paired), indent=2))


if __name__ == '__main__':
    main()
