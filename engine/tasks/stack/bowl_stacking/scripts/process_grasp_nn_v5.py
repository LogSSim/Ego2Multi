#!/usr/bin/env python3
"""Resume nn_v5 processing while an independently hashed raw transfer arrives.

The source collection is read-only. WiLoR and Sapiens2 are loaded once per ready
group in separate subprocesses so their large GPU allocations never overlap.
All geometry/model functions are imported unchanged from the original nn_v5.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
MPS_MAP = [4, 8, 12, 16, 20, 0, 2, 3, 5, 6, 7, 9, 10, 11, 13, 14, 15, 17, 18, 19]
METHOD_FILES = ['estimate_hand_pose_wilor_official.py', 'estimate_hand_pose_sapiens2.py',
                'estimate_stereo_sapiens2.py', 'fit_nn_v5_stereo_kinematics.py',
                'extract_oct22_n_v5.py', 'convert_wilor_to_robot_actions.py']


def now():
    return datetime.now(timezone.utc).isoformat()


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + '.tmp')
    tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + '\n')
    tmp.replace(path)


def load(path):
    with np.load(path, allow_pickle=False) as z:
        return {k: z[k].copy() for k in z.files}


def update(batch, name=None, **values):
    p = batch / 'batch_status.json'
    data = json.loads(p.read_text()) if p.exists() else {}
    if name is None:
        data.update(values)
    else:
        data['episodes'][name].update(values, updated_utc=now())
        data['active_episode'] = name
    episodes = data.get('episodes', {})
    data['completed_episodes'] = sum(e.get('stage') == 'completed' for e in episodes.values())
    data['completed_frames'] = sum(e['frames'] for e in episodes.values() if e.get('stage') == 'completed')
    data['failed_episodes'] = sum(e.get('stage') == 'failed' for e in episodes.values())
    data['updated_utc'] = now()
    write(p, data)


def identity(batch, name):
    ep = batch / 'grasp' / name
    records = [json.loads(line) for line in (ep / 'frames.jsonl').read_text().splitlines() if line.strip()]
    return records, np.asarray([r['index'] for r in records], np.int32), np.asarray(
        [r['zed']['image_timestamp_ns'] for r in records], np.int64)


def prediction_ok(path, ids, times, key, hand_field=None):
    if not path.is_file():
        return False
    try:
        z = load(path)
        if not np.array_equal(z['frame_index'], ids) or not np.array_equal(z['zed_image_timestamp_ns'], times):
            return False
        if key not in z:
            return False
        if hand_field and str(z[hand_field]) != 'left':
            return False
        return True
    except Exception:
        return False


def source_ready(batch, rows):
    return all((batch / 'grasp' / r['path']).is_file() and
               (batch / 'grasp' / r['path']).stat().st_size == r['bytes'] and
               # rsync --partial can leave a full-size but unfinished file.
               # Only its successful final rename/time restoration certifies
               # arrival; content is still independently SHA256-audited below.
               (batch / 'grasp' / r['path']).stat().st_mtime_ns == r['mtime_ns'] for r in rows)


def audit_episode(batch, name, rows):
    """Every source file is hashed; reading every NPZ array validates ZIP CRCs."""
    audit_path = batch / 'source_audits' / (name + '.json')
    signature = hashlib.sha256(json.dumps(rows, sort_keys=True).encode()).hexdigest()
    if audit_path.exists():
        old = json.loads(audit_path.read_text())
        if old.get('status') == 'passed' and old.get('manifest_signature') == signature and all(
                (batch / 'grasp' / r['path']).stat().st_mtime_ns == r['local_mtime_ns'] and
                (batch / 'grasp' / r['path']).stat().st_size == r['bytes'] for r in old['files']):
            return old
    ep = batch / 'grasp' / name
    meta = json.loads((ep / 'metadata.json').read_text())
    records, ids, times = identity(batch, name)
    if meta.get('status') != 'completed' or len(records) != meta['saved_pairs']:
        raise ValueError('Capture not complete or saved_pairs disagrees with manifest')
    if not np.array_equal(ids, np.arange(len(records))) or not np.all(np.diff(times) > 0):
        raise ValueError('Non-contiguous source frames or non-monotonic image timestamps')
    cam = meta['cameras']['zed']
    if not (cam['left']['rectified'] and cam['right']['rectified'] and float(cam['stereo_baseline_m']) > 0):
        raise ValueError('Missing positive calibrated rectified stereo geometry')
    width, height = cam['left']['image_size']
    expected = {str(Path(name) / 'metadata.json'), str(Path(name) / 'frames.jsonl')}
    expected.update(str(Path(name) / r['file']) for r in records)
    # Entire-folder transfer may include auxiliary files; all are hashed too.
    if not expected <= {r['path'] for r in rows}:
        raise ValueError('Remote hash manifest does not cover every recorded frame')
    checked = []
    for row in rows:
        p = batch / 'grasp' / row['path']
        before = p.stat()
        actual = digest(p)
        if actual != row['sha256']:
            raise ValueError('SHA256 differs from remote: ' + row['path'])
        if p.suffix == '.npz' and p.parent.name == 'frames':
            with np.load(p, allow_pickle=False) as z:
                arrays = {k: z[k] for k in z.files}
            for eye in ('left', 'right'):
                image = arrays['zed_' + eye + '_rgb']
                if image.shape != (height, width, 3) or image.dtype != np.uint8:
                    raise ValueError('Unexpected image schema: ' + str(p))
            depth = arrays['zed_depth_m']
            if depth.shape != (height, width) or depth.dtype != np.float32:
                raise ValueError('Unexpected optical-Z depth schema: ' + str(p))
        after = p.stat()
        if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
            raise ValueError('Source modified while hashing: ' + str(p))
        checked.append(dict(row, local_mtime_ns=after.st_mtime_ns))
    result = dict(status='passed', episode=name, frames=len(records), files=checked,
                  manifest_signature=signature, checked_utc=now(), source_unchanged=True,
                  npz_all_arrays_read_crc_checked=True, camera_serial=str(cam['serial']))
    write(audit_path, result)
    return result


def stage(batch, name):
    target = batch / 'work_v6/episodes' / name
    target.mkdir(parents=True, exist_ok=True)
    for filename in ('metadata.json', 'frames.jsonl', 'frames'):
        link = target / filename
        source = batch / 'grasp' / name / filename
        if link.is_symlink() and link.resolve() == source.resolve():
            continue
        if filename != 'frames' and link.is_file() and digest(link) == digest(source):
            # Existing copied Oct23 caches retain their byte-identical metadata.
            continue
        if link.exists() or link.is_symlink():
            raise FileExistsError('Unexpected staging path: ' + str(link))
        link.symlink_to(os.path.relpath(source, target), target_is_directory=filename == 'frames')


def export_camera(batch, name):
    from export_nn_v5_robot import weights_for_sources
    from extract_oct22_n_v3_n_v4 import signals, write_points
    from extract_oct22_n_v5 import geometry_rotations
    from make_continuous_gripper_trajectories import smooth_pose
    from prepare_oct19_robot_trajectories import checked_transform, encodings, pose_steps
    out = batch / 'nn_v5/episodes' / name
    fit = load(out / 'nn_v5_stereo_fit.npz')
    cached = load(batch / 'work_v6/episodes' / name / 'sapiens2_depth_fused_actions.npz')
    records, ids, times = identity(batch, name)
    for data in (fit, cached):
        np.testing.assert_array_equal(data['frame_index'], ids)
        np.testing.assert_array_equal(data['zed_image_timestamp_ns'], times)
    np.testing.assert_array_equal(fit['grasp_state'], cached['grasp_state'])
    n = len(records)
    t = (times - times[0]) * 1e-9
    xyz = fit['keypoints_camera_m_standard21'].astype(float)
    mps = np.empty_like(xyz)
    mps[:, :20] = xyz[:, MPS_MAP]
    mps[:, 20] = xyz[:, [0, 5, 9]].mean(1)
    rotation, rvalid, fallback, flips = geometry_rotations(mps, t, fit['valid'])
    valid = fit['valid'] & rvalid & np.isfinite(fit['grasp_center_camera_m']).all(1)
    pose = np.full((n, 4, 4), np.nan)
    pose[valid] = np.eye(4)
    pose[valid, :3, :3] = rotation[valid]
    pose[valid, :3, 3] = fit['grasp_center_camera_m'][valid]
    checked_transform(pose[valid])
    signals(out, dict(frame_index=ids, zed_image_timestamp_ns=times, time_s=t,
                     grasp_state=fit['grasp_state'], aperture_valid=cached['grasp_valid']))
    variants = {}
    for label, poses in [('raw', pose), ('smoothed', smooth_pose(t, pose, valid, .1, .2))]:
        quat, rpy, unwrapped = encodings(poses, valid, t)
        pair, step, angle = pose_steps(poses, valid, t)
        classes, weights = weights_for_sources(t, valid, fit['frame_source'], label)
        meta = dict(schema_version=1, trajectory_version='nn_v5', episode=name, stage=label,
            coordinate_frame='zed_left_rectified_optical', controlled_frame='grasp_center_not_flange',
            position_definition='Mean of saved nn_v5 standard21 thumb_tip4/index_tip8',
            orientation_definition='Exact HumanEgo MidpointFrameBuilder; MCP bases and wrist; sign continuity',
            gripper_definition='Unchanged WiLoR/HumanEgo binary state:0=open,1=closed,-1=invalid',
            position_smoothing='nn_v5 full-sequence fit' + (' plus Gaussian sigma=.1s' if label == 'smoothed' else '; no exporter averaging'),
            orientation_smoothing='none after HumanEgo builder' if label == 'raw' else 'Gaussian SO(3) sigma=.1s, support=.3s, gap=.2s',
            offline_future_frames_used=True, camera_extrinsics_applied=False,
            flange_targets_exported=False, gripper_changes_pose=False, switch_pose_replacement=False,
            recorded_depth_used_in_nn_v5_skeleton=False,
            depth_anchor_count_raw_semantics='Legacy field means number of accepted stereo joint observations',
            all_source_frames_retained=True, robot_commands_sent=False,
            source_fit_sha256=digest(out / 'nn_v5_stereo_fit.npz'))
        data = {k: fit[k] for k in ('frame_index', 'timestamp_unix_ns', 'zed_image_timestamp_ns', 'camera_matrix')}
        data.update(time_s=t, grasp_center_position_m=poses[:, :3, 3],
            grasp_center_rotation_matrix=poses[:, :3, :3], T_reference_grasp_center=poses,
            position_valid=fit['valid'], orientation_valid=rvalid, pose_valid=valid,
            quaternion_xyzw=quat, rpy_xyz_rad=rpy, rpy_xyz_unwrapped_rad=unwrapped,
            position_source_raw=fit['frame_source'], position_source_weight_classes=classes,
            position_source_weights=weights, depth_anchor_count_raw=fit['stereo_measurement_valid'].sum(1),
            pose_source_index=np.arange(n, dtype=np.int32), step_valid=pair,
            translation_step_mm=step, rotation_step_deg=angle, grasp_state=fit['grasp_state'],
            grasp_valid=cached['grasp_valid'], gripper_pose_replaced=np.zeros(n, bool),
            orientation_previous_frame_fallback=fallback, orientation_sign_consistency_flip=flips,
            metadata_json=np.asarray(json.dumps(meta, allow_nan=False)))
        stem = out / ('grasp_center_camera_nn_v5_' + label)
        write_points(stem, data)
        reloaded = load(stem.with_suffix('.npz'))
        np.testing.assert_array_equal(reloaded['T_reference_grasp_center'], poses)
        np.testing.assert_array_equal(reloaded['grasp_state'], fit['grasp_state'])
        variants[label] = dict(valid_frames=int(valid.sum()), max_step_mm=float(np.nanmax(step)),
                               max_rotation_deg=float(np.nanmax(angle)))
    result = dict(episode=name, frames=n, camera_frame_only=True, variants=variants,
                  raw_source_fit_sha256=digest(out / 'nn_v5_stereo_fit.npz'), completed_utc=now())
    write(out / 'trajectory_report.json', result)
    return result


def worker(args):
    batch = args.batch.resolve()
    names = args.episode
    if args.worker == 'wilor':
        from estimate_hand_pose_wilor_official import load_model, process_episode
        runtime = load_model()
    elif args.worker == 'sapiens':
        from estimate_hand_pose_sapiens2 import load_runtime
        runtime = load_runtime('left')
    elif args.worker == 'fit':
        import fit_nn_v5_stereo_kinematics as fitting
        import torch
        torch.set_num_threads(4)
        model = fitting.mano_model('cuda')
        calibration = json.loads(args.hand_calibration.read_text())
        write(batch / 'nn_v5/hand_calibration.json', calibration)
    for name in names:
        try:
            target = batch / 'work_v6/episodes' / name
            records, ids, times = identity(batch, name)
            if args.worker == 'wilor':
                update(batch, name, stage='wilor', processing_state='processing')
                p = target / 'hand_pose_wilor_official.npz'
                if not prediction_ok(p, ids, times, 'mano_betas', 'operation_hand'):
                    process_episode(target, runtime, .3, None, 'left', (0., 0., 1., 1.),
                                    write_overlay=not getattr(args, 'skip_visualization', False))
                z = load(p)
                present = z['output_present'][:, 0] & np.isfinite(z['mano_betas'][:, 0]).all(1)
                if not present.all():
                    raise ValueError('WiLoR has missing actual detections; no synthetic prediction is allowed. Frames: ' +
                                     str(ids[~present].tolist()))
                update(batch, name, stage='wilor_completed', processing_state='ready',
                       wilor_frames=len(ids), active_region_normalized=[0, 0, 1, 1])
            elif args.worker == 'sapiens':
                import estimate_hand_pose_sapiens2 as left
                import estimate_stereo_sapiens2 as stereo
                from convert_wilor_to_robot_actions import build_episode, write_episode
                from fuse_external_hand_2d_depth import fuse
                update(batch, name, stage='sapiens_left', processing_state='processing')
                p = target / 'hand_pose_sapiens2.npz'
                if not prediction_ok(p, ids, times, 'keypoints_2d_px', 'hand'):
                    la = SimpleNamespace(sample_indices='', roi='full', expansion=1.5, threshold=.3,
                                         validate_hand_bbox=True, correspondence_expansion=2.)
                    left.process_episode(target, runtime, la)
                update(batch, name, stage='stereo_right', processing_state='processing')
                out = batch / 'nn_v5/episodes' / name / 'stereo_observations.npz'
                if not prediction_ok(out, ids, times, 'stereo_valid', 'hand'):
                    sa = SimpleNamespace(cache_root=batch/'work_v6/episodes', output_root=batch/'nn_v5',
                        hand='left', sample_indices='', reuse_right=False, score_threshold=.3,
                        min_depth_m=.2, max_depth_m=2., max_epipolar_px=3., max_reprojection_px=2.,
                        keypoint_sigma_px=1.5, max_depth_sigma_m=.1, roi_expansion=1.5,
                        patch_radius=7, patch_search=2, min_patch_ncc=.35, min_patch_std=3.)
                    stereo.process_episode(batch/'grasp'/name, runtime, sa)
                update(batch, name, stage='binary_gripper', processing_state='processing')
                fused = target / 'sapiens2_depth_fused_actions.npz'
                if not prediction_ok(fused, ids, times, 'grasp_state', 'hand'):
                    data, meta = build_episode(target, None)
                    write_episode(target, data, meta)
                    fuse(target, 'sapiens2')
                observations = load(out)
                update(batch, name, stage='stereo_completed', processing_state='ready',
                       stereo_supported_joint_frames=int(observations['stereo_valid'].sum()))
            else:
                update(batch, name, stage='kinematic_fit', processing_state='processing')
                output = batch / 'nn_v5/episodes' / name
                p = output / 'nn_v5_stereo_fit.npz'
                if not prediction_ok(p, ids, times, 'keypoints_camera_m_standard21'):
                    obs = fitting.normalize_stereo(fitting.read(output/'stereo_observations.npz'))
                    source = fitting.read(target/'hand_pose_wilor_official.npz')
                    original = fitting.original_joints(source, model, 'cuda')
                    if not np.isfinite(original).all():
                        raise ValueError('Missing WiLoR prior; not fabricated or interpolated')
                    d = dict(name=name, source=source, stereo=obs, original=original,
                             rotation0=fitting.palm_frames(original), hand='left')
                    fa = SimpleNamespace(device='cuda', steps=1000, pixel_sigma=2.5,
                        acceleration_scale=4., data_root=batch, cache_root=batch/'work_v6/episodes',
                        output_root=batch/'nn_v5')
                    fitting.fit(d, calibration, fa)
                report = export_camera(batch, name)
                update(batch, name, stage='completed', processing_state='completed',
                       trajectory_report=report, completed_utc=now())
            print(json.dumps({'episode': name, 'worker': args.worker, 'status': 'passed'}), flush=True)
        except Exception as error:
            traceback.print_exc()
            update(batch, name, stage='failed', processing_state='failed',
                   failed_worker=args.worker, error=repr(error))
    if args.worker == 'fit':
        # Publish the original full invariant/quality audit as each ready group
        # finishes, rather than withholding review diagnostics until transfer ends.
        subprocess.run([sys.executable, str(ROOT/'scripts/check_nn_v5_stereo.py'),
                        '--data-root', str(batch)], cwd=ROOT, check=True)
    return 0


def orchestrate(args):
    batch = args.batch.resolve()
    transfer = json.loads((batch/'remote_transfer_manifest.json').read_text())
    inventory = json.loads((batch/'remote_inventory.json').read_text())
    grouped = defaultdict(list)
    for row in transfer['files']:
        grouped[Path(row['path']).parts[0]].append(row)
    names = [e['name'] for e in inventory]
    if args.episode:
        names = [name for name in names if name in args.episode]
    old = json.loads((batch/'batch_status.json').read_text()) if (batch/'batch_status.json').exists() else {}
    if isinstance(old.get('episodes'), list):
        old['episodes'] = {e['episode']: dict(e, stage='awaiting_transfer', processing_state='waiting')
                           for e in old['episodes']}
    episodes = {}
    for e in inventory:
        name = e['name']
        if name not in names:
            continue
        episodes[name] = dict(episode=name, frames=e['metadata']['saved_pairs'], stage='awaiting_transfer',
                             processing_state='waiting', **{})
        episodes[name].update(old.get('episodes', {}).get(name, {}))
        if episodes[name]['stage'] == 'source_audit':
            # A stopped audit never authorizes processing; verify it again.
            episodes[name].update(stage='awaiting_transfer', processing_state='waiting')
        if args.retry_failed and episodes[name]['stage'] == 'failed':
            episodes[name].update(stage='awaiting_transfer', processing_state='waiting', error=None)
    write(batch/'batch_status.json', dict(status='running', started_utc=old.get('started_utc', now()),
        total_episodes=len(episodes), total_frames=sum(e['frames'] for e in episodes.values()),
        episodes=episodes, active_episode=None, completed_episodes=0, completed_frames=0,
        method='Unchanged nn_v5 stereo/kinematic method; HumanEgo geometric pose; binary gripper',
        operating_hand='left', source_folder='grasp', source_mutations=False,
        active_region_normalized=[0,0,1,1],
        active_region_reason='Full-image temporal detector association prevents long-motion ROI clipping; no geometry changes',
        method_source_sha256={name:digest(ROOT/'scripts'/name) for name in METHOD_FILES}))
    (batch/'logs').mkdir(exist_ok=True)
    raw_alias = batch/'raw/policy_data'
    raw_alias.parent.mkdir(exist_ok=True)
    if not raw_alias.exists():
        raw_alias.symlink_to('../grasp', target_is_directory=True)
    if raw_alias.resolve() != (batch/'grasp').resolve():
        raise ValueError('Unexpected raw/policy_data source alias')
    env = os.environ.copy()
    env.update(PYTHONUNBUFFERED='1', OMP_NUM_THREADS='4', OPENBLAS_NUM_THREADS='4',
        __EGL_VENDOR_LIBRARY_DIRS='/usr/share/glvnd/egl_vendor.d',
        __EGL_VENDOR_LIBRARY_FILENAMES='/usr/share/glvnd/egl_vendor.d/10_nvidia.json')
    runtimes = {'wilor':ROOT/'preours/.egoforce_env/bin/python',
                'sapiens':ROOT/'preours/.sapiens2_runtime/bin/python',
                'fit':Path('/home/operator/anaconda3/envs/humanego/bin/python')}
    def run_worker(kind, selected, calibration=None):
        if not selected:
            return
        cmd = [str(runtimes[kind]), str(Path(__file__).resolve()), '--batch', str(batch), '--worker', kind]
        for name in selected:
            cmd.extend(['--episode', name])
        if calibration:
            cmd.extend(['--hand-calibration', str(calibration)])
        log = batch/'logs'/('batch_'+kind+'_'+str(time.time_ns())+'.log')
        update(batch, state=kind, active_group=selected, active_log=str(log))
        print('Starting', kind, len(selected), 'episodes;', log, flush=True)
        with log.open('w') as stream:
            proc = subprocess.run(cmd, cwd=ROOT, env=env, stdout=stream, stderr=subprocess.STDOUT)
        if proc.returncode:
            # Worker-level initialization errors leave each episode retryable on resume.
            raise RuntimeError(f'{kind} worker failed before completion ({proc.returncode}); see {log}')
    while True:
        current = json.loads((batch/'batch_status.json').read_text())['episodes']
        pending = [n for n in names if current[n]['stage'] not in ('completed', 'failed')]
        if not pending:
            break
        for name in pending:
            if current[name]['stage'] == 'awaiting_transfer' and source_ready(batch, grouped[name]):
                update(batch, name, stage='source_audit', processing_state='processing')
                try:
                    report = audit_episode(batch, name, grouped[name])
                    stage(batch, name)
                    update(batch, name, stage='ready', processing_state='ready', source_audit='passed',
                           source_files=len(report['files']))
                except Exception as error:
                    traceback.print_exc()
                    update(batch, name, stage='failed', processing_state='failed',
                           failed_worker='source_audit', error=repr(error))
        current = json.loads((batch/'batch_status.json').read_text())['episodes']
        selected = [n for n in names if current[n]['stage'] in ('ready', 'wilor')]
        run_worker('wilor', selected)
        current = json.loads((batch/'batch_status.json').read_text())['episodes']
        selected = [n for n in names if current[n]['stage'] in
                    ('wilor_completed', 'sapiens_left', 'stereo_right', 'binary_gripper')]
        run_worker('sapiens', selected)
        confirmation = args.hand_calibration
        flag = batch/'hand_calibration_confirmation.json'
        if confirmation is None and flag.exists():
            document = json.loads(flag.read_text())
            if document.get('status') == 'confirmed':
                confirmation = Path(document['hand_calibration'])
                if not confirmation.is_absolute():
                    confirmation = batch/confirmation
        current = json.loads((batch/'batch_status.json').read_text())['episodes']
        selected = [n for n in names if current[n]['stage'] in ('stereo_completed', 'kinematic_fit')]
        if confirmation and confirmation.is_file():
            run_worker('fit', selected, confirmation.resolve())
        current = json.loads((batch/'batch_status.json').read_text())['episodes']
        if any(e['stage'] not in ('completed', 'failed') for e in current.values()):
            state = 'awaiting_hand_calibration_confirmation' if selected and not confirmation else 'awaiting_transfer'
            update(batch, state=state, active_episode=None)
            if not args.watch:
                print('Incomplete:', state, flush=True)
                return 2
            time.sleep(10)
    current = json.loads((batch/'batch_status.json').read_text())['episodes']
    complete = [n for n in names if current[n]['stage'] == 'completed']
    if complete:
        cmd = [sys.executable, str(ROOT/'scripts/check_nn_v5_stereo.py'), '--data-root', str(batch)]
        with (batch/'logs/batch_invariant_checks.log').open('w') as stream:
            subprocess.run(cmd, cwd=ROOT, env=env, stdout=stream, stderr=subprocess.STDOUT, check=True)
        reports = [json.loads((batch/'nn_v5/episodes'/name/'fit_report.json').read_text()) for name in complete]
        write(batch/'nn_v5/processing_report.json', dict(version='nn_v5', episodes=reports,
            total_frames=sum(r['frames'] for r in reports), completed_episodes=len(reports),
            requested_episodes=len(names), status='complete' if len(complete)==len(names) else 'partial_with_isolated_failures'))
    status = 'completed' if len(complete) == len(names) else 'completed_with_failures'
    update(batch, status=status, state='finished', active_episode=None, completed_utc=now())
    print('Finished:', status, len(complete), '/', len(names), flush=True)
    return 0 if len(complete) == len(names) else 1


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--batch', type=Path, default=ROOT/'our_data/policy_data')
    p.add_argument('--watch', action='store_true', help='Wait for transferred episodes and calibration confirmation')
    p.add_argument('--retry-failed', action='store_true')
    p.add_argument('--episode', action='append', default=[])
    p.add_argument('--worker', choices=['wilor','sapiens','fit'])
    p.add_argument('--hand-calibration', type=Path)
    args = p.parse_args()
    try:
        return worker(args) if args.worker else orchestrate(args)
    except Exception as error:
        if not args.worker:
            update(args.batch.resolve(), status='interrupted', state='resumable_error', error=repr(error))
        raise


if __name__ == '__main__':
    raise SystemExit(main())
