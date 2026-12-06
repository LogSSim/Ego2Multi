"""Validate and compare selected cells of matched Lemon Setting 1 campaigns."""

import argparse
from collections import Counter
import hashlib
import itertools
import json
from pathlib import Path


BENCHMARK = Path(
    '/opt/ego2multi/workspace/others/humanego/paired_settings_20261202/lemon_stack_diagnosis_20261203/training_region/lemon'
)
RESETS = Path('/opt/ego2multi/workspace/data/humanego/paired_settings_20261202/lemon/frozen_resets')
ROBOTS = ('xarm7', 'aloha2', 'panda', 'ur5e')
CONDITIONS = ('fixed', 'moved', 'fixed_screen', 'fixed_black')
OUTCOMES = ('success', 'lifted', 'two_finger_contact', 'gripper_table_contact', 'calibrated')
STAGES = ('success', 'lifted_not_placed', 'bilateral_no_lift', 'closed_no_bilateral', 'never_closed')


def read(path):
    return json.loads(path.read_text())


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def check(value, error):
    if not value:
        raise ValueError(error)


def parse_run(spec):
    name, separator, directory = spec.partition('=')
    if not separator or not name or not directory:
        raise argparse.ArgumentTypeError('Expected LABEL[:MODEL]=PATH')
    label, _, model = name.partition(':')
    return label, model, Path(directory)


def verify_inputs(benchmark, reset_root, robots):
    bank_file = benchmark / 'lemon100.json'
    bank = read(bank_file)
    reference = read(benchmark / 'reference.json')
    bank_sha, scene_sha = sha(bank_file), sha(benchmark / 'scene/scene.xml')
    check(len(bank['positions_m']) == 100 and reference['passed'] is True
          and bank_sha == reference['placements_sha256'] and scene_sha == bank['scene_xml_sha256'],
          'The benchmark scene or placement bank does not match its verified reference')
    resets = {robot: sha(reset_root / f'{robot}.json') for robot in robots}
    return bank['positions_m'], dict(placements_sha256=bank_sha, scene_sha256=scene_sha), resets


def check_summary(summary, trials, condition, expected_layout, where):
    expected = {
        'layout': expected_layout, 'marker': condition, 'trials': len(trials),
        'successes': sum(row['success'] for row in trials), 'lifted': sum(row['lifted'] for row in trials),
        'calibrated': sum(row['calibrated'] for row in trials),
        'stable_placements': sum(row['placed_stable'] for row in trials),
    }
    check(all(summary.get(key) == value for key, value in expected.items()), f'Invalid summary in {where}')
    occluder = summary['occluder']
    check((occluder is None) == (condition in ('fixed', 'moved')), f'Unexpected occluder state in {where}')
    if occluder is not None:
        expected_size = [34, 24] if condition == 'fixed_screen' else [68, 48]
        check(occluder['camera'] == 'FIX' and occluder['size_px'] == expected_size,
              f'Unexpected occluder setup in {where}')
    return dict(occluder=occluder, shared_source_sha256=summary['shared_source_sha256'], layout=expected_layout)


def read_cell(root, model, model_hashes, selectors, ranges, scene, expected_reset, positions):
    robot, method, condition, controller = selectors
    root_cell = root / model / controller / robot / method / condition
    rows, boards, conventions, versions = [], [], [], set()
    expected_layout = 'fix_right' if method == 'ours' else 'fix'
    for start, stop in ranges:
        folder = root_cell / f'{start:03}-{stop:03}'
        receipt_path = folder / 'receipt.json'
        receipt = read(receipt_path)
        expected = dict(model=model, robot=robot, method=method, condition=condition, controller=controller,
                        first=start, stop=stop, physics_contacts_enabled=True,
                        initial_configuration_sha256=expected_reset, **scene, **model_hashes)
        mismatches = {key: [receipt.get(key), value] for key, value in expected.items() if receipt.get(key) != value}
        check(not mismatches, f'Receipt mismatch at {receipt_path}: {mismatches}')
        check(receipt.get('policy_inference', True) is True and receipt['epoch'] > 0,
              f'Expected a learned Setting 1 policy in {receipt_path}')
        if controller == 'guard-off':
            guard = receipt['controller_counts']
            check(guard['table_lifts'] == guard['table_shortened'] == 0, f'Controller guard was active in {receipt_path}')
        filename = folder / 'trials.json'
        check(sha(filename) == receipt['trials_sha256'], f'Trial data changed after receipt: {filename}')
        trials, layouts = read(filename), read(folder / 'resets.json')
        index = list(range(start, stop))
        check([row['trial'] for row in trials] == [row['trial'] for row in layouts] == index,
              f'Shard coverage or reset order incorrect in {folder}')
        for row, layout in zip(trials, layouts, strict=True):
            i = row['trial']
            check(row['initial_xy_m'] == layout['initial_xy_m'] == positions[i],
                  f'Unmatched placement {i} in {folder}')
            check(row['calibrated'] == (layout['board_est'] is not None),
                  f'Board calibration contradicts its receipt at {folder} #{i}')
            check(all(type(row[key]) is bool for key in (*OUTCOMES, 'placed_stable', 'closed_at_least_once')),
                  f'Non-boolean physical outcome in {folder} #{i}')
            check(not row['success'] or (row['lifted'] and row['placed_stable']),
                  f'Placement without qualifying lift and release in {folder} #{i}')
        for key in OUTCOMES:
            check(receipt['counts'][key] == sum(row[key] for row in trials),
                  f'Receipt {key} count mismatch in {folder}')
        conventions.append(check_summary(read(folder / 'summary.json'), trials, condition, expected_layout, folder))
        versions.add((receipt['mujoco'], receipt['epoch']))
        rows.extend(trials)
        boards.extend(layouts)
    check(len(rows) == 100 and len(versions) == 1 and all(x == conventions[0] for x in conventions),
          f'Mixed campaign protocol or incomplete cell at {root_cell}')
    mj, epoch = versions.pop()
    return dict(rows=rows, boards=boards, conventions=conventions[0], mujoco=mj, epoch=epoch)


def read_run(spec, args, positions, scene, resets):
    label, model_name, root = spec
    plan = read(root / 'plan.json')
    options = plan['models']
    if not model_name:
        check(len(options) == 1, f'Select the model explicitly for {label}: {list(options)}')
        model_name = next(iter(options))
    model = options[model_name]
    check(plan['stop'] == 100 and plan['shard_size'] == args.shard_size,
          f'The chosen model changed the number or batching of trials in {label}: {root}')
    for key, wanted in (('robots', args.robots), ('conditions', args.conditions), ('methods', [args.method]),
                        ('controllers', [args.controller])):
        check(set(wanted) <= set(plan[key]), f'{label} plan lacks requested {key}: {wanted}')
    check(all(plan.get(key) == value for key, value in scene.items()), f'Wrong benchmark in {label} plan')
    model_hashes = {field + '_sha256': sha(Path(model[field])) for field in ('checkpoint', 'manifest')}
    check(all(model[key] == value for key, value in model_hashes.items()),
          f'The trained checkpoint or manifest differs from the plan for {label}')
    ranges = [(i, min(i + args.shard_size, 100)) for i in range(0, 100, args.shard_size)]
    cells = {}
    for robot, condition in itertools.product(args.robots, args.conditions):
        selectors = (robot, args.method, condition, args.controller)
        cells[robot, condition] = read_cell(root, model_name, model_hashes, selectors, ranges,
                                           scene, resets[robot], positions)
    versions = {(cell['mujoco'], cell['epoch']) for cell in cells.values()}
    check(len(versions) == 1, f'Mixed physics versions or epochs in {label}')
    mj, epoch = versions.pop()
    return dict(label=label, model=model_name, root=str(root), hashes=model_hashes, mujoco=mj, epoch=epoch, cells=cells)


def stage(row):
    for flag, label in zip(('success', 'lifted', 'two_finger_contact', 'closed_at_least_once'),
                           STAGES, strict=False):
        if row[flag]:
            return label
    return STAGES[-1]


def summarize_rows(rows):
    counts = Counter(stage(row) for row in rows)
    return dict(trials=len(rows), **{key: sum(row[key] for row in rows) for key in OUTCOMES},
                stages={key: counts[key] for key in STAGES})


def compare_cell(label, before, after, allow_changed_sources):
    check(before['mujoco'] == after['mujoco'] and before['epoch'] == after['epoch'],
          f'Unmatched physics version or training epochs in {label}')
    check(before['boards'] == after['boards'], f'Paired boards/calibration differ in {label}')
    source_before = before['conventions']['shared_source_sha256']
    source_after = after['conventions']['shared_source_sha256']
    check(source_before == source_after or allow_changed_sources, f'Shared evaluator sources differ in {label}')
    check(all(before['conventions'][key] == after['conventions'][key] for key in ('layout', 'occluder')),
          f'Unmatched camera layout or occluder in {label}')
    a, b = before['rows'], after['rows']
    paired = {}
    for key in OUTCOMES:
        gained = [new['trial'] for prior, new in zip(a, b, strict=True) if new[key] and not prior[key]]
        lost = [new['trial'] for prior, new in zip(a, b, strict=True) if prior[key] and not new[key]]
        paired[key] = dict(gained=len(gained), lost=len(lost), net=len(gained)-len(lost),
                           gained_ids=gained, lost_ids=lost)
    transitions = Counter((stage(prior), stage(new)) for prior, new in zip(a, b, strict=True))
    return dict(paired=paired, stages={left: {right: transitions[left, right] for right in STAGES}
                                       for left in STAGES}, shared_evaluator_code_changed=source_before != source_after)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('updated', metavar='LABEL[:MODEL]=PATH', type=parse_run)
    parser.add_argument('--baseline', metavar='LABEL[:MODEL]=PATH', type=parse_run, action='append', required=True)
    parser.add_argument('--benchmark', default=BENCHMARK, type=Path)
    parser.add_argument('--resets', default=RESETS, type=Path)
    parser.add_argument('--robots', nargs='+', choices=ROBOTS, default=list(ROBOTS))
    parser.add_argument('--conditions', nargs='+', choices=CONDITIONS, default=['fixed'])
    parser.add_argument('--method', choices=('ours', 'marker_single'), default='ours')
    parser.add_argument('--controller', choices=('guard-off', 'official'), default='guard-off')
    parser.add_argument('--shard-size', type=int, default=25)
    parser.add_argument('--allow-changed-sources', action='store_true', help='Report changed shared evaluator hashes explicitly')
    args = parser.parse_args()
    specs = [*args.baseline, args.updated]
    check(len({spec[0] for spec in specs}) == len(specs), 'Run output labels must be unique')
    check(len(set(args.robots)) == len(args.robots) and len(set(args.conditions)) == len(args.conditions)
          and 1 <= args.shard_size <= 100, 'Check for repeated filters or an invalid shard size')
    positions, scene, reset = verify_inputs(args.benchmark, args.resets, args.robots)
    runs = [read_run(spec, args, positions, scene, reset) for spec in specs]
    current = runs[-1]
    results = []
    for robot, condition in current['cells']:
        selector = (robot, condition)
        scores = {item['label']: summarize_rows(item['cells'][selector]['rows']) for item in runs}
        delta = {baseline['label']: compare_cell((baseline['label'], robot, condition), baseline['cells'][selector],
                                                 current['cells'][selector], args.allow_changed_sources)
                 for baseline in runs[:-1]}
        results.append(dict(robot=robot, condition=condition, scores=scores, current_vs=delta))
    totals = []
    for condition in args.conditions:
        subset = [x for x in results if x['condition'] == condition]
        scores = {item['label']: summarize_rows([row for robot in args.robots
                                                for row in item['cells'][robot, condition]['rows']]) for item in runs}
        paired = {item['label']: {key: {metric: sum(x['current_vs'][item['label']]['paired'][key][metric] for x in subset)
                                      for metric in ('gained', 'lost', 'net')} for key in OUTCOMES} for item in runs[:-1]}
        totals.append(dict(condition=condition, scores=scores, current_vs=paired))
    info = {item['label']: {key: value for key, value in item.items() if key not in ('cells', 'label')} for item in runs}
    print(json.dumps(dict(layout='fix_right' if args.method == 'ours' else 'fix', method=args.method,
                          controller=args.controller, shard_size=args.shard_size, updated=current['label'],
                          **scene, reset_hashes=reset, models=info, cells=results, pooled=totals),
                     ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
