#!/usr/bin/env python3
"""Publish scalar ACT history through a sidecar, without touching training.

Authentication belongs to the normal SwanLab login store. This script never
accepts or reads an API key. Only explicitly selected scalars and configuration
fields enter the cloud payload; images, source, checkpoints, paths and machine
probes do not. A durable receipt distinguishes SDK submission from upload.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import signal
import sys
import time
import uuid


CONFIG_FIELDS = (
    'policy_type', 'model', 'seed', 'fps', 'horizon', 'sample_stride',
    'max_delta_time_s', 'image_size', 'embed_dim', 'latent_dim', 'heads',
    'encoder_layers', 'decoder_layers', 'epochs', 'batch_size', 'lr',
    'backbone_lr', 'use_depth', 'position_weight', 'rotation_weight',
    'grasp_weight', 'kl_weight', 'done_weight', 'done_supervised',
    'input_reference_frame', 'output_reference_frame', 'pose_point',
    'current_state', 'target', 'rotation_encoding', 'grasp_convention',
    'image_augmentation', 'future_indices', 'checkpoint_selection',
    'camera_names', 'state_dim', 'action_dim', 'dim_feedforward',
    'feedforward_dim', 'hidden_dim', 'enc_layers', 'dec_layers', 'nheads',
    'num_queries', 'backbone', 'position_embedding', 'pre_norm',
    'dropout', 'optimizer', 'weight_decay', 'lr_backbone',
    'learning_rate_schedule', 'action_loss', 'padding_supervised', 'state_layout',
    'official_repository', 'official_commit',
    'state_token_shape', 'input_images_shape', 'state_encoding',
    'implementation', 'architecture', 'train_from_scratch',
    'dataset_variant', 'split_counts',
    'action_encoding', 'action_anchor', 'delta_translation_frame',
    'delta_rotation_definition', 'delta_decode', 'action_normalization',
    'action_translation_frame', 'action_rotation_definition', 'action_decode',
    'metrics_reference_frame',
    'use_camera_extrinsics',
    'visual_preprocessing_id', 'visual_input', 'visual_alignment',
    'visual_variant', 'humanego_scope', 'visual_alignment_required_at_deployment',
    'close_threshold', 'reopen_threshold', 'camera_pose_equation',
    'current_state_uses_future_frames', 'allow_offline_observations', 'observation_limitation',
    'depth_input', 'depth_preprocessing', 'depth_fusion', 'depth_encoder_pretrained',
    'extra_state_dim', 'object_reference_frame', 'object_positions_same_frame',
    'object_positions_use_future_frames', 'object_position_definition', 'object_missing_encoding',
    'training_camera_role', 'deployment_camera_role', 'deployment_zed_serial',
    'ours_goal_distance_repair_applied',
)
SUMMARY_FIELDS = (
    'position_mm_mean', 'position_mm_median', 'position_mm_p95',
    'position_mm_max', 'rotation_deg_mean', 'rotation_deg_median',
    'rotation_deg_p95', 'rotation_deg_max', 'future_samples',
)
GRASP_FIELDS = ('accuracy', 'f1', 'precision', 'recall', 'positives', 'tp', 'fp', 'fn')
TRAIN_FIELDS = ('loss', 'position', 'rotation', 'grasp', 'kl')


def now():
    return datetime.now(timezone.utc).isoformat()


def load_json(path):
    return json.loads(Path(path).read_text())


def atomic_json(path, value):
    path = Path(path)
    temporary = path.with_name(path.name + '.partial')
    with temporary.open('w') as stream:
        json.dump(value, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write('\n')
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)


def scalar(value):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError('Expected a numeric metric')
    if not math.isfinite(value):
        raise ValueError('Nonfinite metric')
    return value


def cloud_config(run_dir):
    source = load_json(run_dir / 'config.json')
    config = {key: source[key] for key in CONFIG_FIELDS if key in source}
    pretrained = source.get('pretrained_backbone')
    # Some older configurations store a local weight path in this field.
    # Only human-readable model/weight descriptions are suitable for upload.
    if isinstance(pretrained, str) and not any(char in pretrained for char in ('/', '\\', '~')):
        config['pretrained_backbone'] = pretrained
    continuation = source.get('continuation_schedule')
    if continuation:
        config['continuation_schedule'] = {
            key: continuation[key] for key in ('start_epoch', 'end_epoch', 'initial_lrs')
        }
    dataset = load_json(run_dir / 'dataset.json')
    config['dataset_counts'] = {
        split: {key: int(dataset[split][key]) for key in ('episodes', 'frames', 'windows')}
        for split in ('train', 'validation', 'test')
    }
    image_size = [int(value) for value in source['image_size']]
    config['input_schema'] = {
        'rgb': 'current ZED left RGB, resized then normalized',
        'image_size_hw': image_size,
        'state': 'current causal estimated Cartesian flange xyz + rotation6d + binary grasp',
        'camera': 'robot-base camera xyz + rotation6d',
    }
    if source.get('visual_preprocessing_id') or source.get('visual_variant'):
        config['input_schema']['rgb'] = source.get(
            'visual_input', 'current RGB: embodiment inpainted out and current-state virtual gripper rendered')
    if source.get('use_depth', False):
        config['input_schema']['depth'] = 'aligned current ZED metric depth, same image size, missing pixels zero'
    if source.get('state_dim') is not None:
        config['input_schema']['state_shape'] = [int(source['state_dim'])]
        config['input_schema']['state_fields'] = 'action10 + camera9' if source['state_dim'] == 19 else source.get('state_encoding', 'configured state vector')
        config['input_schema']['images_shape_without_batch'] = source.get('input_images_shape', [len(source.get('camera_names', ['zed_left'])), 3, *image_size])
    else:
        config['input_schema']['state_token_shape'] = source.get('state_token_shape', [2, 20])
        config['input_schema']['images_shape_without_batch'] = [3, *image_size]
    config['output_schema'] = {
        'shape': [int(source['horizon']), int(source.get('action_dim', 10))],
        'fields': 'future flange xyz(3), rotation6d(6), grasp score(1)',
        'target': source.get('target', 'offline V6 smoothed labels at t+1 through t+8'),
        'grasp_threshold': 0.5,
        'done': 'not supervised or used',
    }
    if source.get('action_encoding') == 'current_flange_relative_delta':
        if not source.get('use_camera_extrinsics', True):
            config['input_schema'].pop('camera', None)
        if source.get('state_dim') == 9:
            config['input_schema']['state'] = 'current flange xyz + rotation6d'
            config['input_schema']['state_fields'] = 'flange pose9'
        elif source.get('state_dim') == 10:
            config['input_schema']['state'] = 'current flange xyz + rotation6d + binary grasp'
            config['input_schema']['state_fields'] = 'flange pose9 + grasp1'
        config['output_schema'].update(
            fields='base-frame delta XYZ(3), current-flange relative rotation6d(6), absolute grasp score(1)',
            anchor='same current observed flange for every future step, no chained integration',
            decode='p_future=p_current+delta_p; R_future=R_current@R_delta',
            metrics='decoded absolute robot-base flange position and rotation',
        )
    elif source.get('action_encoding') == 'absolute_base_flange':
        if not source.get('use_camera_extrinsics', True):
            config['input_schema'].pop('camera', None)
        if source.get('state_dim') == 10:
            config['input_schema']['state'] = 'current flange xyz + absolute rotation6d + binary grasp'
            config['input_schema']['state_fields'] = 'flange pose9 + grasp1'
        config['output_schema'].update(
            fields='absolute robot-base flange XYZ(3), absolute rotation6d(6), absolute grasp score(1)',
            anchor='none; future poses are directly in the robot-base reference frame',
            decode='XYZ denormalization only; orthogonalize absolute rotation6d; no current-pose composition',
            metrics='direct absolute robot-base flange position and rotation',
        )
    if source.get('dataset_variant') in ('lemon_close090_marker', 'skill_marker_normal_v1'):
        config['input_schema'].update(
            rgb='same-frame head-left HumanEgo RGB without synthetic gripper',
            depth='same-frame measured head optical-Z metres; matched removal mask; missing pixels zero',
            state='same-frame estimated marker grasp XYZ + rotation6d + unfiltered hysteresis grasp; offline temporally regularized demonstration proxy',
            camera='T_marker_head=inverse(T_head_marker), marker-frame XYZ metres + interleaved rotation6d',
            state_fields='marker grasp action10 + marker-frame camera pose9',
            offline_observation_temporal_context=True,
        )
        if source.get('source_multiview_pipeline'):
            names = source['camera_names']
            config['input_schema'].update(
                rgb='same-frame '+', '.join(names)+' RGB; arm removed and current-state virtual gripper rendered',
                depth='per-camera optical-Z metres; recorded left depth and calibrated native stereo right reprojection; matched removal masks, missing pixels zero',
                camera='Per-camera T_marker_camera XYZ metres + interleaved rotation6d; right pose composed with the stereo baseline',
                camera_names=names,
                state_fields='marker grasp action10 + left camera pose9 + right camera pose9',
            )
        config['output_schema'].update(
            fields='future absolute marker grasp XYZ(3), rotation6d(6), grasp score(1)',
            metrics='absolute desk-marker grasp-centre position and rotation',
        )
        batches=math.ceil(dataset['train']['windows']/source['batch_size'])
        config['training_schedule']=dict(swanlab_step_unit='epoch',target_steps=source['epochs'],
                                        optimizer_updates_per_epoch=batches,
                                        planned_optimizer_updates=batches*source['epochs'])
    if source.get('dataset_variant') in ('lemon_close090_robot', 'skill_fix_robot_normal_v1'):
        config['input_schema'].update(
            rgb='same-frame fixed left/right RGB; arm removed and current-state virtual gripper rendered',
            depth='measured left optical-Z and calibrated native stereo right reprojection; per-eye removal masks; zero holes',
            state='same-frame estimated robot-base flange XYZ + rotation6d + raw hysteresis grasp; offline demonstration proxy',
            camera='per-camera fixed T_base_camera XYZ metres + interleaved rotation6d',
            camera_names=source['camera_names'],
            state_fields='base flange action10 + left camera pose9 + right camera pose9',
            offline_observation_temporal_context=True)
        config['output_schema'].update(
            fields='future absolute robot-base flange XYZ(3), rotation6d(6), grasp score(1)',
            metrics='absolute robot-base flange position and rotation',
            decode='XYZ denormalization and absolute rotation6d orthogonalization; no marker or current-pose composition')
        batches = math.ceil(dataset['train']['windows'] / source['batch_size'])
        config['training_schedule'] = dict(swanlab_step_unit='epoch', target_steps=source['epochs'],
            optimizer_updates_per_epoch=batches, planned_optimizer_updates=batches * source['epochs'])
    if source.get('dataset_variant') in ('skill_marker_normal_v1', 'skill_fix_robot_normal_v1'):
        config['input_schema'].update(state=source['current_state'],rgb=source['visual_input'],
            state_fields='current normal action10 + left camera pose9 + right camera pose9',
            offline_observation_temporal_context=True)
        config['normal_labels_only']=True
        config['dataset_source']='1112_50'
    if source.get('dataset_variant') in ('skill_marker_ours_targets_v1', 'skill_fix_robot_ours_targets_v1'):
        marker = source['output_reference_frame'] == 'desk_marker'
        config['input_schema'].update(
            state=source['current_state'], rgb=source['visual_input'],
            depth='measured left optical Z and calibrated stereo right reprojection; per-eye removal masks; zero holes',
            camera='per-camera T_marker_camera XYZ3/rotation6d' if marker else 'per-camera T_base_camera XYZ3/rotation6d',
            camera_names=source['camera_names'],
            state_fields='current ours action10 + camera18 + marker-frame lemon XYZ3 + ring XYZ3 + validity2',
            objects='same-frame raw-camera detections, marker-frame metric XYZ; no future frames or held positions',
            missing_objects='normalized position zero and corresponding validity=0',
            offline_observation_temporal_context=True)
        config['output_schema'].update(
            fields='future absolute '+('marker grasp centre' if marker else 'robot-base flange')+' XYZ3 + rotation6d + grasp1',
            metrics='absolute '+('desk-marker grasp-centre' if marker else 'robot-base flange')+' position and rotation',
            decode='XYZ denormalization and absolute rotation6d orthogonalization')
        config.update(normal_labels_only=False, dataset_source='1112_50',
                      ours_goal_distance_repair_applied=True)
        batches=math.ceil(dataset['train']['windows']/source['batch_size'])
        config['training_schedule']=dict(swanlab_step_unit='epoch',target_steps=source['epochs'],
            optimizer_updates_per_epoch=batches,planned_optimizer_updates=batches*source['epochs'])
    # These fields are drawn from known structured files, never from the
    # environment or arbitrary checkpoint/config dictionaries.
    encoded = json.dumps(config, allow_nan=False)
    if any(token in encoded for token in ('/home/', '/tmp/', 'api_key', 'API_KEY')):
        raise ValueError('Cloud configuration contains a forbidden path or credential field')
    return config


def add_metrics(payload, prefix, metric):
    for group in ('all', 'first', 'last'):
        if group not in metric:
            continue
        summary = metric[group]
        for key in SUMMARY_FIELDS:
            if key in summary:
                payload[f'{prefix}/{group}/{key}'] = scalar(summary[key])
        for key in GRASP_FIELDS:
            if key in summary.get('grasp', {}):
                payload[f'{prefix}/{group}/grasp_{key}'] = scalar(summary['grasp'][key])
    for h, summary in enumerate(metric.get('per_horizon', []), 1):
        for key in ('position_mm_mean', 'rotation_deg_mean'):
            payload[f'{prefix}/h{h}/{key}'] = scalar(summary[key])
        for key in ('accuracy', 'f1'):
            payload[f'{prefix}/h{h}/grasp_{key}'] = scalar(summary['grasp'][key])
    if 'windows' in metric:
        payload[f'{prefix}/windows'] = scalar(metric['windows'])


def epoch_payload(row):
    epoch = row['epoch']
    if isinstance(epoch, bool) or not isinstance(epoch, int) or epoch < 1:
        raise ValueError('Invalid epoch')
    payload = {'epoch': epoch}
    for key in TRAIN_FIELDS:
        payload[f'train/{key}'] = scalar(row['train'][key])
    if 'l1' in row['train']:
        payload['train/l1'] = scalar(row['train']['l1'])
    if 'gradient_norm_last_batch' in row:
        payload['train/gradient_norm_last_batch'] = scalar(row['gradient_norm_last_batch'])
    rates = row['learning_rates']
    if len(rates) != 2:
        raise ValueError('Expected two optimizer learning rates')
    payload['learning_rate/main'] = scalar(rates[0])
    payload['learning_rate/backbone'] = scalar(rates[1])
    payload['timing/training_elapsed_seconds'] = scalar(row['elapsed_seconds'])
    if 'validation' in row:
        add_metrics(payload, 'validation', row['validation'])
        add_metrics(payload, 'hold_current', row['hold_current'])
        payload['validation/selection_score'] = scalar(row['selection_score'])
    return payload


def final_payload(metrics):
    payload = {'final/best_epoch': scalar(metrics['best_epoch'])}
    add_metrics(payload, 'best_validation', metrics['validation'])
    add_metrics(payload, 'test', metrics['test'])
    add_metrics(payload, 'hold_current_test', metrics['hold_current_test'])
    payload['final/test_evaluations_this_run'] = scalar(metrics['test_evaluations_this_run'])
    return payload


class HistoryTail:
    """Only commit complete JSONL lines; a partially written line stays pending."""
    def __init__(self, path):
        self.path, self.offset, self.last_epoch = path, 0, 0

    def new_rows(self):
        if not self.path.is_file():
            return []
        if self.path.stat().st_size < self.offset:
            raise RuntimeError('Training history was truncated; refusing ambiguous continuation')
        rows = []
        with self.path.open('rb') as stream:
            stream.seek(self.offset)
            while True:
                start = stream.tell()
                line = stream.readline()
                if not line or not line.endswith(b'\n'):
                    self.offset = start
                    break
                row = json.loads(line)
                if row['epoch'] != self.last_epoch + 1:
                    raise ValueError('Training history must contain contiguous unique epochs')
                epoch_payload(row)
                self.last_epoch = row['epoch']
                self.offset = stream.tell()
                rows.append(row)
        return rows


def upload_snapshot(run):
    """Read numeric SDK counters only; they do not prove any particular step."""
    try:
        response = run._core.get_operation_stats()
        if not response.success:
            return {'available': False}
        return {'available': True, **{
            key: int(getattr(response.stats, key))
            for key in ('total_records', 'uploaded_records', 'total_number', 'uploaded_number')
        }}
    except Exception:
        return {'available': False}


def finish_with_receipt(run, receipt, path, state='success', error=None):
    # SwanLab 0.10.2 finish() returns None even if its confirmation failed.
    # Observe those response booleans so a returned function is not mistaken
    # for server confirmation. No response text or credential is recorded.
    observed = {'deliver_success': None, 'confirm_success': None}
    core = run._core
    deliver, confirm = core.deliver_run_finish, core.confirm_run_finish

    def capture_deliver(request):
        response = deliver(request)
        observed['deliver_success'] = bool(response.success)
        return response

    def capture_confirm():
        response = confirm()
        observed['confirm_success'] = bool(response.success)
        return response

    core.deliver_run_finish = capture_deliver
    core.confirm_run_finish = capture_confirm
    try:
        run.finish(state=state, error=error)
        receipt['sdk_finish_returned'] = True
    finally:
        core.deliver_run_finish, core.confirm_run_finish = deliver, confirm
        receipt['sdk_finish_confirmation'] = observed
        receipt['sdk_finish_confirmed'] = all(value is True for value in observed.values())
        receipt['updated_utc'] = now()
        atomic_json(path, receipt)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', required=True, type=Path)
    parser.add_argument('--workspace')
    parser.add_argument('--project', default='HumanEgo')
    parser.add_argument('--name', default='ACT-V6-RGBD-2000-20261014')
    parser.add_argument('--segment', help='Separate cloud receipt namespace for a changed training configuration')
    parser.add_argument('--start-epoch', type=int, default=1,
                        help='First epoch to publish in this continuation segment')
    parser.add_argument('--poll-seconds', type=float, default=10)
    parser.add_argument('--once', action='store_true', help='Flush history and exit; later resume same cloud run')
    parser.add_argument('--inspect', action='store_true', help='Validate payloads without SDK/auth/network')
    args = parser.parse_args()
    if args.poll_seconds < 1 or args.poll_seconds > 60:
        parser.error('poll-seconds must be between 1 and 60')
    if args.start_epoch < 1:
        parser.error('start-epoch must be positive')
    if args.segment and (not args.segment or any(c not in 'abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-' for c in args.segment)):
        parser.error('segment must use letters, digits, underscores or hyphens')
    if args.start_epoch != 1 and not args.segment:
        parser.error('A continuation start epoch requires a separate segment')
    run_dir = args.run.resolve()
    config = cloud_config(run_dir)
    if args.segment:
        config['logging_segment'] = dict(name=args.segment,first_epoch=args.start_epoch,
            resumed_from_checkpoint_epoch=args.start_epoch-1)
        schedule=config.get('training_schedule')
        if schedule:
            remaining=int(config['epochs'])-args.start_epoch+1
            if remaining<1:parser.error('start-epoch exceeds the training schedule')
            schedule.update(first_epoch=args.start_epoch,epochs_in_segment=remaining,
                optimizer_counter_scope='this continuation segment only',
                planned_optimizer_updates=remaining*schedule['optimizer_updates_per_epoch'])
    tail = HistoryTail(run_dir / 'epochs.jsonl')
    initial = tail.new_rows()
    if args.inspect:
        print(json.dumps({'epochs': len(initial), 'last_epoch': tail.last_epoch,
                          'metric_keys_first': sorted(epoch_payload(initial[0])) if initial else [],
                          'metric_keys_latest': sorted(epoch_payload(initial[-1])) if initial else [],
                          'cloud_config': config}, indent=2, allow_nan=False))
        return 0

    log_root = run_dir.parent / 'swanlab_logging' / 'runs' / run_dir.name
    if args.segment:
        log_root = log_root / 'segments' / args.segment
    log_root.mkdir(parents=True, exist_ok=True)
    receipt_path = log_root / 'sync_receipt.json'
    lock = (log_root / 'sync.lock').open('a')
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        raise RuntimeError('A logger already owns this run')
    config_hash = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()
    receipt = load_json(receipt_path) if receipt_path.is_file() else {
        'cloud_run_id': uuid.uuid4().hex,
        'created_utc': now(),
        'last_epoch': 0,
        'cursor_semantics': 'last_epoch is submitted to SDK, not a per-step cloud acknowledgement',
    }
    if receipt.get('cloud_config_sha256') not in (None, config_hash):
        previous_description = dict(config)
        previous_description.pop('pretrained_backbone', None)
        previous_hash = hashlib.sha256(json.dumps(previous_description, sort_keys=True).encode()).hexdigest()
        if receipt['cloud_config_sha256'] == previous_hash:
            # The logger gained a safe model-weight description after this run
            # started. This is metadata only; its training configuration and
            # fixed cloud identity remain the same.
            receipt['cloud_config_sha256_before_description'] = previous_hash
            receipt['cloud_config_sha256'] = config_hash
            receipt['logger_metadata_upgrade'] = 'safe pretrained_backbone description added'
    identity = {'project': args.project, 'workspace_requested': args.workspace,
                'name': args.name, 'local_run': str(run_dir), 'cloud_config_sha256': config_hash}
    for key, value in identity.items():
        if key in receipt and receipt[key] != value:
            raise ValueError('Receipt identity differs; refusing to create a duplicate run')
    if receipt.get('status') == 'complete' and receipt.get('sdk_finish_confirmed'):
        print(json.dumps({'status': 'already_complete', 'url': receipt.get('url')}))
        return 0
    receipt.update(identity, status='starting', updated_utc=now(), pid=os.getpid(),
                   sdk_finish_returned=False, sdk_finish_confirmed=False)
    atomic_json(receipt_path, receipt)

    import swanlab
    settings = swanlab.Settings(
        interactive=False, _env_file=None,
        probe={key: False for key in ('hardware', 'runtime', 'requirements', 'conda', 'git', 'swanlab', 'monitor')},
        terminal={'proxy_type': 'none'},
    )
    cloud_run = swanlab.init(
        mode='online', workspace=args.workspace, project=args.project, public=False,
        name=args.name, id=receipt['cloud_run_id'], resume='allow',
        config=config, settings=settings, log_dir=str(log_root / 'logs'),
        description='Local ACT training: epoch scalars, validation, hold baseline and final held-out evaluation.',
    )
    receipt.update(cloud_run_id=cloud_run.id, url=cloud_run.url, status='running',
                   sdk_version=swanlab.__version__, sdk_log_dir=str(cloud_run.dir),
                   updated_utc=now())
    atomic_json(receipt_path, receipt)
    print(json.dumps({'status': 'running', 'run_id': cloud_run.id, 'url': cloud_run.url}), flush=True)

    stop = {'requested': False}
    def request_stop(_signum, _frame):
        stop['requested'] = True
    signal.signal(signal.SIGINT, request_stop)
    signal.signal(signal.SIGTERM, request_stop)
    rows = initial
    try:
        while True:
            # On restart replay from epoch 1 into the same run. SwanLab resumes
            # per-metric cloud steps and drops older duplicates. The receipt's
            # submitted cursor alone cannot establish that queued logs arrived.
            rows = [row for row in rows if row['epoch'] >= args.start_epoch]
            for row in rows:
                payload=epoch_payload(row)
                if config.get('training_schedule'):
                    payload['optimizer/updates_completed']=(row['epoch']-args.start_epoch+1)*config['training_schedule']['optimizer_updates_per_epoch']
                cloud_run.log(payload, step=row['epoch'])
                receipt.update(last_epoch=row['epoch'], history_complete_bytes=tail.offset,
                               status='running', updated_utc=now())
                atomic_json(receipt_path, receipt)
            receipt.update(upload_stats=upload_snapshot(cloud_run), updated_utc=now())
            atomic_json(receipt_path, receipt)
            if rows:
                print(json.dumps({'submitted_epoch': tail.last_epoch, 'url': cloud_run.url}), flush=True)
            status = load_json(run_dir / 'status.json') if (run_dir / 'status.json').is_file() else {}
            job = load_json(run_dir / 'job.json') if (run_dir / 'job.json').is_file() else {}
            target = int(config['epochs'])
            complete = status.get('status') == 'complete' and status.get('epoch') == target
            if complete and tail.last_epoch == target:
                metrics = load_json(run_dir / 'metrics.json')
                cloud_run.log(final_payload(metrics), step=target)
                receipt.update(final_metrics_submitted=True, final_metrics_epoch=target,
                               best_epoch=metrics['best_epoch'], status='finishing')
                atomic_json(receipt_path, receipt)
                finish_with_receipt(cloud_run, receipt, receipt_path)
                receipt['status'] = 'complete' if receipt['sdk_finish_confirmed'] else 'finish_unconfirmed'
                atomic_json(receipt_path, receipt)
                print(json.dumps({'status': receipt['status'], 'last_epoch': target,
                                  'url': cloud_run.url}), flush=True)
                return 0 if receipt['sdk_finish_confirmed'] else 2
            if job.get('phase') == 'failed' and not job.get('training_completed'):
                receipt['status'] = 'training_failed'
                finish_with_receipt(cloud_run, receipt, receipt_path, state='crashed',
                                    error='Training supervisor reported failure')
                return 3
            if args.once or stop['requested']:
                receipt['status'] = 'paused_after_history_sync'
                finish_with_receipt(cloud_run, receipt, receipt_path, state='aborted')
                return 0 if receipt['sdk_finish_confirmed'] else 2
            time.sleep(args.poll_seconds)
            rows = tail.new_rows()
    except BaseException as error:
        receipt.update(status='logger_failed', error_type=type(error).__name__, updated_utc=now())
        atomic_json(receipt_path, receipt)
        if cloud_run.alive:
            finish_with_receipt(cloud_run, receipt, receipt_path, state='crashed',
                                error='ACT metric sidecar failed')
        raise


if __name__ == '__main__':
    try:
        sys.exit(main())
    except Exception as error:
        # SDK diagnostics are kept in its local log. Do not print arbitrary
        # exception strings that might contain URLs or authentication details.
        print(f'ACT SwanLab logger failed ({type(error).__name__})', file=sys.stderr)
        sys.exit(1)
