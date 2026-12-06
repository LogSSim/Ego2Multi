#!/usr/bin/env python3
"""Recover valid 0.85 cycles without requiring an accepted 1.0 baseline."""
from dataclasses import asdict
import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
import reprocess_lemon_gripper_close085 as variant
from best_post_process.filtering import first_grasp_cycle
from postprocess_head_marker import configuration, export_actions, load_npz
from validate_marker_actions import validate_episode
from validate_pickplace_actions import validate_export

LOCAL = ROOT / 'our_data/1110_lemon_combined/local_processing'
OUTPUT = variant.DEFAULT_OUTPUT
VIEWER = ROOT / 'visualize/lemon_close085/output'
PYTHON = ROOT / 'preours/.egoforce_env/bin/python'
CPU_PYTHON = ROOT.parents[1] / 'anaconda3/envs/robocasa/bin/python'
CONFIG = ROOT / 'our_data/1109_10_demos_processed/postprocess_config.json'
EPISODES = ('episode_20261110_112309_801889_3e841a',
            'episode_20261110_112353_546137_314b6f',
            'episode_20261110_112649_724698_49e7f7')


def command(output, stage, arguments, cpu=False):
    logs = output / 'recovery_logs'
    logs.mkdir(exist_ok=True)
    environment = dict(os.environ, CUDA_VISIBLE_DEVICES='' if cpu else '0',
        OMP_NUM_THREADS='4', OPENBLAS_NUM_THREADS='4', MKL_NUM_THREADS='4',
        HF_HOME=str(ROOT / 'preours/post_cache'), HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1',
        PYTHONUNBUFFERED='1')
    with (logs / (stage + '.log')).open('a') as stream:
        stream.write(json.dumps(list(map(str, arguments))) + '\n')
        stream.flush()
        subprocess.run(list(map(str, arguments)), cwd=ROOT, env=environment, stdout=stream,
                       stderr=subprocess.STDOUT, check=True)


def recover(name):
    original = LOCAL / 'processing/episodes' / name
    output = OUTPUT / 'episodes' / name
    if output.exists():
        raise FileExistsError('Preserve existing attempt and use a new recovery directory: ' + str(output))
    output.mkdir(parents=True)
    trusted = variant.read(ROOT / 'our_data/1110_lemon_processed/intake/ready_manifest.json')['episodes'][name]
    hdf5 = LOCAL / 'raw_cache' / name / 'episode.hdf5'
    if [variant.sha(hdf5), variant.sha(hdf5)] != [trusted['sha256']] * 2:
        raise ValueError('Original trusted source identity failed: ' + name)
    converted = original / 'converted' / name
    geometry = original / 'geometry/geometry.npz'
    camera_path = original / 'hand/nn_v5/episodes' / name / 'grasp_center_camera_nn_v5_raw.npz'
    fused_path = original / 'hand/work_v6/episodes' / name / 'sapiens2_depth_fused_actions.npz'
    camera, fused = load_npz(camera_path), load_npz(fused_path)
    labels = variant.threshold_states(fused['pinch_ratio'], fused['pinch_distance_m'],
        fused['palm_length_m'], fused['grasp_valid'])
    filter_config, _ = configuration(CONFIG)
    _, _, old_cycle = first_grasp_cycle(camera['time_s'], camera['frame_index'],
        camera['grasp_state'], camera['grasp_valid'], filter_config.max_frame_gap_s)
    _, _, new_cycle = first_grasp_cycle(camera['time_s'], camera['frame_index'],
        labels['grasp_state'], labels['grasp_valid'], filter_config.max_frame_gap_s)
    if new_cycle['status'] != 'selected_first_cycle':
        raise ValueError('No valid complete 0.85 cycle: ' + name)
    previous_states = camera['grasp_state'].copy()
    camera['grasp_state'], camera['grasp_valid'] = labels['grasp_state'], labels['grasp_valid']
    derived_camera = output / 'camera_trajectory_close085.npz'
    np.savez_compressed(derived_camera, **camera)
    original_camera = load_npz(camera_path)
    for key, values in original_camera.items():
        if key not in ('grasp_state', 'grasp_valid'):
            np.testing.assert_array_equal(values, camera[key], err_msg=key)
    baseline = output / 'baseline'
    command(output, 'baseline', [PYTHON, ROOT / 'scripts/postprocess_head_marker.py',
        '--raw-episode', converted, '--camera-trajectory', derived_camera, '--geometry', geometry,
        '--output', baseline, '--config', CONFIG, '--hand-camera-role', 'head',
        '--object-camera-role', 'fix', '--object-mode', 'fix-color', '--skip-plots'], cpu=True)
    result = load_npz(baseline / 'trajectory.npz')
    report = variant.read(baseline / 'report.json')
    metadata = report['metadata']
    metadata.update(version='ego_marker_gripper_close085_v1', gripper_threshold=dict(
        close_ratio=.85, reopen_ratio=1., fallback_close_distance_m=.105*.85,
        fallback_reopen_distance_m=.105, invalid_measurement_resets_to_open=True,
        state_source='Original WiLoR gap / wrist-to-middle-MCP palm length; not stereo fingertip depth',
        filtering='Original WiLoR two passes, size5, >0.5, runs<=5 flip'),
        gripper_definition='0=open,1=closed; close normalized WiLoR tip gap <0.85; reopen >=1.0; original two-pass filter',
        recovery=dict(reason='Valid 0.85 cycle was blocked by the failed 1.0 baseline prerequisite',
            old_cycle=old_cycle, current_cycle=new_cycle, original_raw_pose_preserved=True,
            original_failure_receipts_retained=True, original_baseline_available=False))
    metadata['source_files_sha256'].update({str(path.resolve()): variant.sha(path)
        for path in (camera_path, fused_path, Path(__file__), hdf5)})
    result['metadata_json'] = np.asarray(json.dumps(metadata, ensure_ascii=False, allow_nan=False))
    np.savez_compressed(baseline / 'trajectory.npz', **result)
    export_actions(baseline, result, metadata)
    variant.write(baseline / 'report.json', dict(report, metadata=metadata))
    independent = validate_episode(baseline, geometry)
    if independent['status'] != 'passed':
        raise ValueError('Independent baseline validation failed')
    variant.write(baseline / 'independent_validation.json', independent)
    comparison = dict(episode=name, frames=len(camera['frame_index']), old_edges=variant.edges(previous_states),
        new_edges=variant.edges(labels['grasp_state']), close_delay_frames=None, close_delay_s=None,
        old_phase_status=old_cycle['status'], new_phase_status=new_cycle['status'],
        changed_state_frames=int(np.sum(labels['grasp_state'] != previous_states)),
        raw_pose_exactly_preserved=True, old_threshold=1., close_threshold=.85, reopen_threshold=1.,
        original_baseline_available=False)
    variant.write(baseline / 'threshold_comparison.json', comparison)
    np.savez_compressed(baseline / 'gripper_threshold_signals.npz', frame_index=camera['frame_index'],
        time_s=camera['time_s'], old_grasp_state=previous_states, **labels)
    targets = output / 'targets'
    close_row = int(np.flatnonzero(camera['frame_index'] == new_cycle['close_frame_index'])[0])
    reference_rows = sorted({0, min(20, close_row//4), min(20, close_row//2)})
    command(output, 'targets', [PYTHON, ROOT / 'scripts/segment_pickplace_targets.py',
        '--raw-episode', converted, '--geometry', geometry, '--output', targets, '--camera-role', 'fix',
        '--pick-prompt', 'yellow lemon.', '--place-prompt', 'blue ring. blue hoop.',
        '--pick-reference-mode', 'surface-median', '--place-reference-mode', 'ring-plane',
        '--frames', *reference_rows, '--device', 'cuda'])
    target_data = variant.read(targets / 'targets.json')
    for kind in ('pick', 'place'):
        assert np.isfinite(target_data[kind]['position_marker_m']).all()
    optimized = output / 'optimized'
    command(output, 'optimized', [PYTHON, ROOT / 'scripts/process_pickplace_optimization.py',
        '--source-actions', baseline / 'actions_marker_smoothed.npz', '--raw-actions', baseline / 'actions_marker_raw.npz',
        '--targets', targets / 'targets.json', '--geometry', geometry, '--output', optimized,
        '--max-change-m', '.015', '--smoothing-strength', '.3', '--max-frame-gap-s', '.12', '--skip-plots'], cpu=True)
    receipt = validate_export(optimized, baseline / 'actions_marker_smoothed.npz',
        baseline / 'actions_marker_raw.npz', targets / 'targets.json', geometry)
    if receipt['status'] != 'passed':
        raise ValueError('Independent optimized-action validation failed')
    variant.write(optimized / 'verification.json', receipt)
    head = output / 'humanego/head'
    command(output, 'head_removal', [ROOT / 'scripts/run_original_humanego_head_local.sh',
        '--source-episode', converted, '--output', head])
    events = output / 'gripper_events.json'
    variant.write(events, dict(events=[dict(source_frame=int(camera['frame_index'][edge['row']]),
        command='close' if edge['state'] == 1 else 'open') for edge in comparison['new_edges']]))
    qa = output / 'head_removal_qa.json'
    command(output, 'head_qa', [CPU_PYTHON, ROOT / 'scripts/audit_original_humanego_episode.py',
        '--source-hdf5', hdf5, '--product', head, '--expected-source-sha256', trusted['sha256'],
        '--expected-frames', trusted['committed_frames'], '--receipt', qa, '--events', events], cpu=True)
    command(output, 'gripper', [PYTHON, ROOT / 'scripts/render_original_humanego_gripper.py',
        '--humanego-head', head, '--raw-actions', baseline / 'actions_marker_raw.npz',
        '--geometry', geometry, '--output', output / 'gripper/head'], cpu=True)
    variant.validate_media(output)
    manifest = output / 'recovered_source_manifest.json'
    row = dict(episode=name, source_batch='1110_lemon_close085_recovered', raw_episode=str(LOCAL / 'raw_cache' / name),
        geometry=str(geometry), trajectory=str(baseline / 'trajectory.npz'),
        raw_actions=str(baseline / 'actions_marker_raw.npz'), optimized_actions=str(optimized / 'actions_marker_optimized.npz'),
        fit=str(original / 'hand/nn_v5/episodes' / name / 'nn_v5_stereo_fit.npz'),
        humanego_head=str(head), gripper_head=str(output / 'gripper/head'))
    variant.write(manifest, dict(episodes=[row]))
    source_viewer = output / 'recovered_source_viewer'
    for script in ('build.py', 'validate.py'):
        args = [CPU_PYTHON, ROOT / 'visualize/lemon_53_head' / script,
            '--manifest', manifest, '--output', source_viewer, '--episode', name]
        if script == 'build.py':
            args.append('--portable')
        command(output, script.split('.')[0] + '_viewer', args, cpu=True)
    if variant.read(source_viewer / 'episodes' / name / 'validation.json')['status'] != 'passed':
        raise ValueError('Independent measured-cloud validation failed')
    previous_source = variant.SOURCE_VIEWER
    try:
        variant.SOURCE_VIEWER = source_viewer
        index = variant.publish(name, original, output, VIEWER)
    finally:
        variant.SOURCE_VIEWER = previous_source
    variant.write(output / 'completion.json', dict(status='passed', episode=name, index=index,
        completed_utc=variant.now(), threshold_comparison=comparison,
        artifacts_sha256={str(path.resolve()): variant.sha(path) for path in output.rglob('*') if path.is_file()},
        validation='Trusted source SHA256 checked twice; original camera pose equality; independent marker and optimized-action validators; full head RGB audit; gripper media decoding; measured point-cloud validator',
        recovery=metadata['recovery']))
    return index


def main():
    state_path = OUTPUT / 'status.json'
    state = variant.read(state_path)
    state.update(pid=os.getpid(), status='recovering_independent_close085_cycles')
    for name in EPISODES:
        state.update(current_episode=name, updated_utc=variant.now())
        variant.write(state_path, state)
        try:
            index = recover(name)
            state['episodes'][name] = dict(status='complete', index=index, completed_utc=variant.now(), recovered=True)
        except Exception as error:
            import traceback
            traceback.print_exc()
            state['episodes'][name] = dict(status='failed', error=repr(error), updated_utc=variant.now())
        completed = [row['index'] for row in state['episodes'].values() if row.get('status') == 'complete']
        variant.publish_index(VIEWER, completed)
        state.update(completed=len(completed), failed=sum(row.get('status')=='failed' for row in state['episodes'].values()),
                     updated_utc=variant.now())
        variant.write(state_path, state)
        print(json.dumps(dict(episode=name, completed=len(completed), result=state['episodes'][name]), ensure_ascii=False), flush=True)
    state.update(status='completed_with_review_items', updated_utc=variant.now())
    variant.write(state_path, state)


if __name__ == '__main__':
    main()
