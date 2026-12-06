#!/usr/bin/env python3
"""Run two marker-action variants and point-cloud review for verified captures."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time


ROOT = Path(__file__).resolve().parents[1]
STAGES = ('convert', 'geometry', 'hand', 'baseline', 'baseline_viewer', 'targets', 'optimized', 'comparison')
PHASES = {'prepare': STAGES[:2], 'cpu': STAGES[:2], 'hand': ('hand',),
          'finalize': STAGES[3:], 'all': STAGES}
DEPENDENCIES = {'convert': (), 'geometry': ('convert',), 'hand': ('convert',),
                'baseline': ('geometry', 'hand'), 'baseline_viewer': ('baseline',),
                'targets': ('baseline',), 'optimized': ('targets',), 'comparison': ('optimized', 'baseline_viewer')}
RUNTIMES = ('python', 'convert_python', 'wilor_python', 'sapiens_python')
TARGET_STAGES = ('targets', 'optimized', 'comparison')


def now():
    return datetime.now(timezone.utc).isoformat()


def digest(path):
    result = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 << 20), b''):
            result.update(block)
    return result.hexdigest()


def verify_source_digest(path, expected, passes, attempts):
    consecutive = 0
    observed = []
    for attempt in range(attempts):
        actual = digest(path)
        observed.append(actual)
        consecutive = consecutive + 1 if actual == expected else 0
        if consecutive >= passes:
            return observed
    raise RuntimeError('Source hash did not pass consecutive verification: ' + str(path)
                       + '; observed=' + repr(observed))


def read(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f'.{os.getpid()}.tmp')
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + '\n')
    temporary.replace(path)


def readiness(args, name):
    if args.ready_manifest:
        if not args.ready_manifest.is_file():
            return None
        rows = read(args.ready_manifest).get('episodes', {})
        row = rows.get(name) if isinstance(rows, dict) else next(
            (value for value in rows if value.get('episode') == name), None)
    else:
        receipt = args.raw_root / name / '.transfer_verified.json'
        row = read(receipt) if receipt.is_file() else None
    if row is None or row.get('status') not in ('passed', 'verified'):
        return None
    source_sha = row.get('sha256', row.get('source_sha256', row.get('hdf5_sha256')))
    if not isinstance(source_sha, str) or len(source_sha) != 64:
        raise ValueError('Transfer receipt must contain the HDF5 SHA256 for ' + name)
    return dict(row, sha256=source_sha)


def transfer_gate(args, inventory):
    pending = []
    for item in inventory:
        name = item['episode']
        receipt = readiness(args, name)
        source = args.raw_root / name / 'episode.hdf5'
        try:
            ready = (receipt is not None and source.is_file()
                     and source.stat().st_size == item['bytes']
                     and receipt.get('bytes', item['bytes']) == item['bytes'])
        except OSError:
            ready = False
        if not ready:
            pending.append(name)
    return dict(status='waiting_for_all_transfers' if pending else 'all_transfers_verified',
                total_episodes=len(inventory), verified_episodes=len(inventory) - len(pending),
                pending_episodes=pending)


def paths(args, name):
    episode = args.output / 'episodes' / name
    hand = episode / 'hand'
    fit = hand / 'nn_v5/episodes' / name
    variant = getattr(args, 'target_variant', None)
    target_root = episode / 'target_variants' / variant if variant else episode
    return dict(episode=episode, source=args.raw_root / name,
                converted=episode / 'converted' / name, hand=hand, fit=fit,
                geometry=episode / 'geometry', baseline=episode / 'baseline',
                targets=target_root / 'targets', optimized=target_root / 'optimized',
                baseline_viewer=args.viewer_root / 'baseline' / name,
                comparison=args.viewer_root / ('comparison_' + variant if variant else 'comparison') / name,
                receipts=episode / 'receipts', logs=episode / 'logs', target_variant=variant)


def stage_file(values, stage, directory, extension):
    variant = values.get('target_variant') if stage in TARGET_STAGES else None
    return values[directory] / (stage + ('_' + variant if variant else '') + extension)


def reference_rows(args, values):
    report = values['baseline'] / 'report.json'
    if values.get('target_variant') != 'early_reference' or not report.is_file():
        return args.reference_rows
    close_index = read(report)['metadata']['phase_selection']['close_frame_index']
    records = [json.loads(line) for line in (values['converted'] / 'frames.jsonl').read_text().splitlines()]
    close_row = next(row for row, record in enumerate(records) if record['index'] == close_index)
    if close_row <= 0:
        raise ValueError('No reference frame precedes the first closure')
    return sorted({0, min(20, close_row // 4), min(20, close_row // 2)})


def command_plan(args, name, values, stage=None):
    python = str(args.python)
    script = lambda filename: str(ROOT / 'scripts' / filename)
    geometry = values['geometry'] / 'geometry.npz'
    baseline = values['baseline']
    optimized = values['optimized']
    raw_actions = baseline / 'actions_marker_raw.npz'
    source_actions = baseline / 'actions_marker_smoothed.npz'
    targets = values['targets'] / 'targets.json'
    camera_trajectory = values['fit'] / 'grasp_center_camera_nn_v5_raw.npz'
    rows = reference_rows(args, values) if stage is None or stage in TARGET_STAGES else args.reference_rows
    conversion_verification = []
    if getattr(args, 'strict_conversion', False):
        conversion_verification = ['--verification-passes', '2', '--verification-attempts', '3', '--verify-source-hash']
    return {
        'convert': [[str(args.convert_python), script('convert_capture_hdf5.py'),
                     '--source-episode', str(values['source']), '--output', str(values['converted']), *conversion_verification]],
        'geometry': [[python, script('head_marker_geometry.py'), '--raw-episode', str(values['converted']),
                      '--output', str(values['geometry']), '--hand-camera-role', 'head',
                      '--object-camera-role', 'fix', '--dictionary', args.dictionary,
                      '--marker-id', str(args.marker_id), '--marker-size-m', str(args.marker_size_m),
                      '--size-note', args.marker_size_note]],
        'hand': [[python, script('process_head_marker_hands.py'), '--mode', 'run',
                  '--source-episode', str(values['converted']), '--batch', str(values['hand']),
                  '--camera-role', 'head', '--reference-camera-role', 'fix', '--hand', 'left',
                  '--hand-calibration', str(args.hand_calibration),
                  '--wilor-python', str(args.wilor_python), '--sapiens-python', str(args.sapiens_python),
                  '--fit-python', python]],
        'baseline': [[python, script('postprocess_head_marker.py'), '--raw-episode', str(values['converted']),
                      '--camera-trajectory', str(camera_trajectory), '--geometry', str(geometry),
                      '--output', str(baseline), '--hand-camera-role', 'head', '--object-camera-role', 'fix',
                      '--object-mode', args.object_mode, '--config', str(args.postprocess_config), '--skip-plots'],
                     [python, script('validate_marker_actions.py'), str(baseline), '--geometry', str(geometry)]],
        'baseline_viewer': [[python, str(ROOT / 'visualize/ego_head_marker/build.py'),
                             '--raw-episode', str(values['converted']), '--geometry', str(geometry),
                             '--trajectory', str(baseline / 'trajectory.npz'),
                             '--fit', str(values['fit'] / 'nn_v5_stereo_fit.npz'),
                             '--output', str(values['baseline_viewer']), '--skip-video',
                             '--local-points', str(args.local_points), '--scene-points', str(args.scene_points)]],
        'targets': [[python, script('segment_pickplace_targets.py'), '--raw-episode', str(values['converted']),
                     '--geometry', str(geometry), '--output', str(values['targets']), '--camera-role', 'fix',
                     '--pick-prompt', args.pick_prompt, '--place-prompt', args.place_prompt,
                     '--pick-reference-mode', 'surface-median', '--place-reference-mode', 'ring-plane',
                     '--frames', *map(str, rows), '--device', args.target_device]],
        'optimized': [[python, script('process_pickplace_optimization.py'),
                       '--source-actions', str(source_actions), '--raw-actions', str(raw_actions),
                       '--targets', str(targets), '--geometry', str(geometry), '--output', str(optimized),
                       '--max-change-m', str(args.max_change_m), '--smoothing-strength', str(args.smoothing_strength),
                       '--max-frame-gap-s', str(args.max_frame_gap_s), '--skip-plots'],
                      [python, script('validate_pickplace_actions.py'), str(optimized),
                       '--source-actions', str(source_actions), '--raw-actions', str(raw_actions),
                       '--targets', str(targets), '--geometry', str(geometry),
                       '--receipt', str(optimized / 'verification.json')]],
        'comparison': [[python, str(ROOT / 'visualize/pickplace_smoothing/build.py'),
                        '--baseline-viewer', str(values['baseline_viewer']),
                        '--optimized-actions', str(optimized / 'actions_marker_optimized.npz'),
                        '--targets', str(targets), '--report', str(optimized / 'optimization_report.json'),
                        '--output', str(values['comparison'])]]}


def artifacts(values):
    return {
        'convert': [values['converted'] / name for name in ('metadata.json', 'frames.jsonl', 'conversion_report.json')],
        'geometry': [values['geometry'] / name for name in ('geometry.npz', 'report.json')],
        'hand': [values['fit'] / name for name in ('grasp_center_camera_nn_v5_raw.npz', 'nn_v5_stereo_fit.npz')],
        'baseline': [values['baseline'] / name for name in
                     ('actions_marker_raw.npz', 'actions_marker_raw.csv', 'actions_marker_smoothed.npz',
                      'actions_marker_smoothed.csv', 'trajectory.npz', 'report.json', 'verification.json')],
        'baseline_viewer': [values['baseline_viewer'] / 'episode.json', values['baseline_viewer'] / 'viewer.html'],
        'targets': [values['targets'] / 'targets.json'],
        'optimized': [values['optimized'] / name for name in
                      ('actions_marker_optimized.npz', 'actions_marker_optimized.csv', 'optimization_details.npz',
                       'optimization_report.json', 'verification.json')],
        'comparison': [values['comparison'] / 'episode.json', values['comparison'] / 'viewer.html']}


def inspect_stage(values, stage):
    receipt = stage_file(values, stage, 'receipts', '.json')
    return read(receipt) if receipt.is_file() else dict(status='pending')


def source_verification(values):
    receipt = values['episode'] / 'source_read_verification.json'
    return read(receipt) if receipt.is_file() else dict(status='pending')


def upstream_failed(values, stage):
    return any(inspect_stage(values, dependency)['status'] == 'failed'
               or upstream_failed(values, dependency) for dependency in DEPENDENCIES[stage])


def run_stage(args, name, stage, values, source_sha, plan, outputs):
    dependencies = {dependency: inspect_stage(values, dependency) for dependency in DEPENDENCIES[stage]}
    if any(receipt['status'] != 'passed' for receipt in dependencies.values()):
        return False
    identity = dict(source_sha256=source_sha, commands=plan,
                    dependencies={dependency: receipt['fingerprint'] for dependency, receipt in dependencies.items()},
                    configuration_sha256=digest(args.postprocess_config),
                    hand_calibration_sha256=digest(args.hand_calibration),
                    code_sha256={command[1]: digest(command[1]) for command in plan})
    fingerprint = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    previous = inspect_stage(values, stage)
    if previous['status'] == 'failed':
        return False
    if previous['status'] == 'passed':
        if previous['fingerprint'] != fingerprint:
            raise RuntimeError('Stage inputs changed; choose a new output variant: ' + stage)
        for path, sha in previous['artifacts_sha256'].items():
            if not Path(path).is_file() or digest(path) != sha:
                raise RuntimeError('Saved stage artifact changed: ' + path)
        return False
    receipt_path = stage_file(values, stage, 'receipts', '.json')
    values['logs'].mkdir(parents=True, exist_ok=True)
    log = stage_file(values, stage, 'logs', '.log')
    receipt = dict(status='running', episode=name, stage=stage, started_utc=now(),
                   fingerprint=fingerprint, identity=identity, log=str(log))
    write(receipt_path, receipt)
    print(json.dumps(dict(episode=name, stage=stage, status='started')), flush=True)
    env = dict(os.environ, PYTHONUNBUFFERED='1', OMP_NUM_THREADS='4', OPENBLAS_NUM_THREADS='4',
               __EGL_VENDOR_LIBRARY_DIRS='/usr/share/glvnd/egl_vendor.d',
               __EGL_VENDOR_LIBRARY_FILENAMES='/usr/share/glvnd/egl_vendor.d/10_nvidia.json')
    try:
        with log.open('x') as stream:
            for command in plan:
                stream.write(json.dumps(command) + '\n')
                stream.flush()
                subprocess.run(command, cwd=ROOT, env=env, stdout=stream, stderr=subprocess.STDOUT, check=True)
        if stage == 'convert' and read(values['converted'] / 'conversion_report.json')['source_sha256'] != source_sha:
            raise RuntimeError('Converted source SHA256 differs from verified transfer')
        if stage == 'hand':
            status = read(values['hand'] / 'batch_status.json')
            if status.get('status') != 'completed':
                raise RuntimeError('Hand pipeline did not complete')
        receipt.update(status='passed', completed_utc=now(),
                       artifacts_sha256={str(path): digest(path) for path in outputs})
    except Exception as error:
        receipt.update(status='failed', completed_utc=now(), error=repr(error))
    write(receipt_path, receipt)
    print(json.dumps(dict(episode=name, stage=stage, status=receipt['status'],
                          error=receipt.get('error'))), flush=True)
    return True


def publish(args, inventory, processing_gate=None):
    rows = []
    states = {}
    status_root = getattr(args, 'status_output', None)
    page = (status_root if status_root is not None else args.viewer_root) / 'review'
    for item in inventory:
        name = item['episode']
        values = paths(args, name)
        source_check = source_verification(values)
        source_failed = source_check['status'] == 'failed'
        stages = {stage: inspect_stage(values, stage) for stage in STAGES}
        failures = [stage + ': ' + receipt.get('error', '') for stage, receipt in stages.items()
                    if receipt['status'] == 'failed']
        if source_failed:
            failures.insert(0, 'source verification: ' + source_check.get('error', 'failed'))
        baseline = not source_failed and stages['baseline_viewer']['status'] == 'passed'
        comparison = not source_failed and stages['comparison']['status'] == 'passed'
        metrics = {}
        optimization_passed = False
        if stages['baseline']['status'] == 'passed':
            report = read(values['baseline'] / 'report.json')
            metrics.update(review_frames=len(report['review_frames']),
                           unresolved_pose_frames=len(report['unresolved_pose_frames']))
        if stages['optimized']['status'] == 'passed':
            report = read(values['optimized'] / 'optimization_report.json')
            optimization_passed = report['status'] == 'passed'
            if not optimization_passed:
                failures.append('optimization: ' + report['status']
                                + ' (rejected_blocks=' + str(report['rejected_blocks']) + ')')
            metrics.update(optimization_status=report['status'], changed_frames=report['changed_frames'],
                           max_position_change_mm=report['max_position_change_mm'],
                           rejected_blocks=report['rejected_blocks'])
            for kind in ('pick', 'place'):
                metrics[kind + '_increasing_pairs'] = {variant: report['comparisons'][kind][variant]['increasing_pairs']
                                                     for variant in ('raw', 'previous', 'optimized')}
        status = ('ready' if comparison and optimization_passed else 'partial' if baseline or comparison
                  else 'failed' if failures else 'pending')
        rows.append(dict(episode=name, frames=item['committed_frames'],
                         baseline_url=Path(os.path.relpath(values['baseline_viewer'] / 'viewer.html',
                                                         page)).as_posix() if baseline else None,
                         comparison_url=Path(os.path.relpath(values['comparison'] / 'viewer.html',
                                                           page)).as_posix() if comparison else None,
                         status=status, reason='\n'.join(failures), metrics=metrics))
        states[name] = dict(status=status, stages=stages, source_verification=source_check)
    sys.path.insert(0, str(ROOT / 'visualize/marker_batch_review'))
    from build import normalize
    manifest = dict(title='Grasp Lemon · 两方案点云与轨迹筛查', episodes=rows,
                    processing_gate=processing_gate)
    page.mkdir(parents=True, exist_ok=True)
    for filename in ('index.html', 'index.js', 'index.css'):
        destination = page / filename
        if not destination.exists():
            shutil.copyfile(ROOT / 'visualize/marker_batch_review' / filename, destination)
    write(page / 'index.json', normalize(manifest))
    write((status_root if status_root is not None else args.output) / 'batch_status.json', dict(updated_utc=now(), episodes=states,
          total_episodes=len(rows), baseline_ready=sum(row['baseline_url'] is not None for row in rows),
          comparison_ready=sum(row['comparison_url'] is not None for row in rows),
          processing_gate=processing_gate,
          assumptions=dict(operator='same operator as supplied left-hand calibration',
                           marker_size_note=args.marker_size_note), robot_commands_sent=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--inventory', type=Path, required=True)
    parser.add_argument('--raw-root', type=Path, required=True)
    parser.add_argument('--ready-manifest', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--viewer-root', type=Path, required=True)
    parser.add_argument('--status-output', type=Path,
                        help='Isolate publication status for disjoint episodes sharing a processing root')
    parser.add_argument('--python', type=Path, default=ROOT / 'preours/.egoforce_env/bin/python')
    parser.add_argument('--convert-python', type=Path, default=Path(sys.executable))
    parser.add_argument('--wilor-python', type=Path, default=ROOT / 'preours/.egoforce_env/bin/python')
    parser.add_argument('--sapiens-python', type=Path, default=ROOT / 'preours/.sapiens2_runtime/bin/python')
    parser.add_argument('--hand-calibration', type=Path, required=True)
    parser.add_argument('--postprocess-config', type=Path, required=True)
    parser.add_argument('--dictionary', default='DICT_APRILTAG_36h11')
    parser.add_argument('--marker-id', type=int, default=0)
    parser.add_argument('--marker-size-m', type=float, default=.1)
    parser.add_argument('--marker-size-note', default='100 mm black square from previous print design; physical scale assumed unchanged')
    parser.add_argument('--object-mode', choices=('fix-color', 'none'), default='fix-color')
    parser.add_argument('--pick-prompt', default='yellow lemon.')
    parser.add_argument('--place-prompt', default='blue ring. blue hoop.')
    parser.add_argument('--reference-rows', nargs='+', type=int, default=[0, 10, 20])
    parser.add_argument('--target-variant', choices=('early_reference',),
                        help='Keep baseline results and write independent targets using early pre-closure frames')
    parser.add_argument('--target-device', default='cuda')
    parser.add_argument('--max-change-m', type=float, default=.015)
    parser.add_argument('--smoothing-strength', type=float, default=.3)
    parser.add_argument('--max-frame-gap-s', type=float, default=.12)
    parser.add_argument('--local-points', type=int, default=12000)
    parser.add_argument('--scene-points', type=int, default=6000)
    parser.add_argument('--stage', choices=tuple(PHASES), default='all')
    parser.add_argument('--episode', action='append')
    parser.add_argument('--watch', action='store_true')
    parser.add_argument('--require-all-transferred', action='store_true',
                        help='Wait for every source-inventory episode to pass transfer verification before processing')
    parser.add_argument('--poll-seconds', type=float, default=10.)
    parser.add_argument('--dry-run', action='store_true')
    parser.add_argument('--strict-conversion', action='store_true',
                        help='Require repeated source hashes and two full reload checks per frame; retain failed attempts')
    args = parser.parse_args()
    for key, value in vars(args).items():
        if isinstance(value, Path):
            setattr(args, key, value.absolute() if key in RUNTIMES else value.resolve())
    transfer_inventory = read(args.inventory)['episodes']
    inventory = transfer_inventory
    if args.episode:
        selected = set(args.episode)
        inventory = [item for item in inventory if item['episode'] in selected]
        if {item['episode'] for item in inventory} != selected:
            parser.error('An explicitly selected episode is absent from the inventory')
    if not inventory or args.poll_seconds <= 0:
        parser.error('Require episodes and a positive poll interval')
    source_verified = {}
    last_gate = None
    while True:
        if args.require_all_transferred and not args.dry_run:
            gate = transfer_gate(args, transfer_inventory)
            if gate != last_gate:
                print(json.dumps(dict(processing_gate=gate)), flush=True)
                last_gate = gate
            if gate['pending_episodes']:
                publish(args, inventory, processing_gate=gate)
                if not args.watch:
                    return 2
                time.sleep(min(args.poll_seconds, 30.))
                continue
        for item in inventory:
            name = item['episode']
            values = paths(args, name)
            if args.dry_run:
                deferred = bool(values['target_variant'] and not (values['baseline'] / 'report.json').is_file())
                print(json.dumps(dict(episode=name, target_reference_rows_deferred=deferred,
                                     commands={stage: command_plan(args, name, values, stage)[stage]
                                                              for stage in PHASES[args.stage]}), ensure_ascii=False))
                continue
            receipt = readiness(args, name)
            if receipt is None:
                continue
            if source_verification(values)['status'] == 'failed':
                continue
            source = values['source'] / 'episode.hdf5'
            if not source.is_file() or source.stat().st_size != item['bytes']:
                continue
            signature = (source.stat().st_size, source.stat().st_mtime_ns, receipt['sha256'])
            if source_verified.get(name) != signature:
                try:
                    observed = verify_source_digest(source, receipt['sha256'], 2 if args.strict_conversion else 1,
                                                    3 if args.strict_conversion else 1)
                except (OSError, RuntimeError) as error:
                    write(values['episode'] / 'source_read_verification.json',
                          dict(expected_sha256=receipt['sha256'], status='failed', error=repr(error),
                               episode=name, completed_utc=now()))
                    publish(args, inventory)
                    continue
                if args.strict_conversion:
                    write(values['episode'] / 'source_read_verification.json',
                          dict(expected_sha256=receipt['sha256'], observed=observed, status='passed'))
                source_verified[name] = signature
            expected = artifacts(values)
            for stage in PHASES[args.stage]:
                try:
                    plan = command_plan(args, name, values, stage)
                    changed = run_stage(args, name, stage, values, receipt['sha256'], plan[stage], expected[stage])
                except Exception as error:
                    write(stage_file(values, stage, 'receipts', '.json'),
                          dict(status='failed', episode=name, stage=stage, error=repr(error), completed_utc=now()))
                    changed = True
                if changed:
                    publish(args, inventory)
        if args.dry_run:
            return 0
        publish(args, inventory)
        terminal = all(source_verification(paths(args, item['episode']))['status'] == 'failed'
                       or all(inspect_stage(paths(args, item['episode']), stage)['status'] in ('passed', 'failed')
                           or upstream_failed(paths(args, item['episode']), stage)
                           for stage in PHASES[args.stage]) for item in inventory)
        if not args.watch or terminal:
            return 0
        time.sleep(min(args.poll_seconds, 30.))


if __name__ == '__main__':
    raise SystemExit(main())
