#!/usr/bin/env python3
"""Supervise HumanEgo-aligned RGB ACT with direct absolute flange actions.

Strictly reuses the completed visual dataset and starts no preprocessing.
Runs only local training; opens no camera and sends no robot commands.
All outputs, locks, checkpoints and SwanLab identities are independent.
"""
from __future__ import annotations

from datetime import datetime, timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / 'our_data/policy_data/act_training'
DATA = BASE / 'prepared_humanego_object_rgb'
RUN = BASE / 'nn_v5_humanego_rgb_absolute_clean_2000'
PREFLIGHT = BASE / 'preflight_humanego_rgb_absolute_clean'
PYTHON = Path('/home/operator/anaconda3/envs/humanego/bin/python')
LOGGER_PYTHON = ROOT / 'our_data/robot_act_20261014/swanlab_logging/.venv/bin/python'
TRAINER = ROOT / 'scripts/train_our_data_act_humanego_rgb_absolute.py'
LOGGER = ROOT / 'scripts/sync_our_data_act_swanlab.py'
WEIGHTS = Path('/home/operator/.cache/torch/hub/checkpoints/resnet18-f37072fd.pth')
TARGET = 2000


def now():
    return datetime.now(timezone.utc).isoformat()


def read(path):
    try:
        return json.loads(path.read_text())
    except (FileNotFoundError, json.JSONDecodeError):
        return {}


def write(path, value):
    temporary = path.with_name(path.name + '.tmp')
    temporary.write_text(json.dumps(dict(value, updated_utc=now()), indent=2,
                                    ensure_ascii=False, allow_nan=False) + '\n')
    temporary.replace(path)


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def launch(command, log, env):
    with log.open('ab') as stream:
        return subprocess.Popen(command, cwd=ROOT, env=env, stdin=subprocess.DEVNULL,
                                stdout=stream, stderr=subprocess.STDOUT)


def command(output, *, check=False, resume=False):
    result = [str(PYTHON), '-u', str(TRAINER), '--source', str(DATA/'episodes'),
              '--reference-source', str(BASE/'prepared_act/episodes'),
              '--output', str(output), '--epochs', str(TARGET), '--batch-size', '64',
              '--workers', '2', '--device', 'cuda:0', '--target-version', 'nn_v5',
              '--split-counts', '48', '1', '1', '--checkpoint-every', '20',
              '--backbone-weights', str(WEIGHTS), '--visual-code', str(Path(__file__).resolve())]
    if check:
        result += ['--check-only', '--benchmark-batches', '64']
    if resume:
        result.append('--resume')
    return result


def active_writer():
    names = {str(TRAINER).encode()}
    for proc in Path('/proc').iterdir():
        if not proc.name.isdigit():
            continue
        try:
            argv = (proc/'cmdline').read_bytes().split(b'\0')
            if names.intersection(argv):
                return True
        except (OSError, ProcessLookupError):
            continue
    return False


def completed():
    status = read(RUN/'status.json')
    return (status.get('status') == 'complete' and status.get('epoch') == TARGET
            and all((RUN/name).is_file() for name in ['metrics.json', 'last.pt', 'best.pt'])
            and read(RUN/'metrics.json').get('test_evaluations_this_run') == 1)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def verify_preprocessing():
    """Read-only validation of completed DATA; never create/reprocess images."""
    report, qa = read(DATA/'preparation_report.json'), read(DATA/'contract_qa.json')
    require(report.get('status') == qa.get('status') == 'passed',
            'Completed HumanEgo visual dataset is required; this launcher never preprocesses')
    require(report['identifier'] == qa['identifier'] == 'humanego_lama_virtual_gripper_v1',
            'Wrong HumanEgo visual preprocessing version')
    require(report['episodes_count'] == qa['episodes_count'] == 50, 'Expected 50 processed episodes')
    require(report['frames_total'] == qa['frames_total'] == 5799, 'Expected 5799 processed frames')
    for key in ('all_episode_payloads_bitwise_verified','all_rgb_arrays_saved_and_reread_exact',
                'all_comparison_videos_fully_decoded','labels_and_state_never_modified',
                'future_labels_never_passed_to_visual_engine',
                'protected_object_pixels_all_frames_exactly_unchanged',
                'exact_original_episode_partition_verified','split_unchanged'):
        require(qa.get(key) is True,f'Missing preprocessing QA gate {key}')
    require(report['all_labels_current_state_timestamps_validity_bitwise_equal'] is True,
            'Original states/labels were not verified')
    require(qa['depth_arrays_deserialized'] is False and report['depth_arrays_deserialized'] is False,
            'Depth is excluded from this RGB experiment')
    contract, manifest = read(DATA/'runtime_contract.json'), read(DATA/'source_manifest.json')
    require(contract == report['runtime_contract'] == qa['runtime_contract'], 'Visual contract mismatch')
    require(contract['uses_future'] is False and contract['uses_depth'] is False,
            'Visual engine must use only current RGB/state')
    require(manifest == report['source_manifest'] == qa['source_manifest'] and bool(manifest),
            'Preprocessing source manifest mismatch')
    for row in manifest:
        require(digest(Path(row['path'])) == row['sha256'],
                f'Preprocessing code changed since dataset generation: {row["path"]}')
    names={path.stem for path in (DATA/'episodes').glob('episode_*.npz')}
    original={path.stem for path in (BASE/'prepared_act/episodes').glob('episode_*.npz')}
    require(len(names)==50 and names==original, 'Processed episodes differ from original data')
    require({row['episode'] for row in report['episodes']}==names and len(report['episodes'])==50,
            'Preprocessing report episode set differs')
    split=read(DATA/'split.json')
    require(split==read(BASE/'nn_v5_zed_rgb_delta_official_2000/split.json'),
            'Fixed 48/1/1 split changed')
    for row in report['episodes']:
        path=DATA/'episodes'/(row['episode']+'.npz')
        require(digest(path)==row['output_sha256'],f'Processed episode modified: {path.name}')
        require(digest(BASE/'prepared_act/episodes'/path.name)==row['source_sha256'],
                f'Original prepared episode modified: {path.name}')
    return dict(passed=True,directory=str(DATA),episodes=50,frames=5799,
                no_preprocessing_started=True,report_sha256=digest(DATA/'preparation_report.json'),
                visual_qa=report.get('visual_qa_warnings'))


def verify_preflight():
    verified,config=read(PREFLIGHT/'verification.json'),read(PREFLIGHT/'config.json')
    model=read(PREFLIGHT/'model_config.json')
    require(verified.get('passed') and verified.get('depth_loaded') is False,
            'Absolute ACT GPU preflight failed')
    require(verified.get('absolute_contract',{}).get('passed') is True,
            'Direct absolute action contract failed')
    require(verified['absolute_contract']['current_pose_used_for_decoding'] is False and
            verified['absolute_contract']['translation_subtracted_from_current'] is False and
            verified['absolute_contract']['rotation_relative_to_current'] is False,
            'Absolute outputs must not depend on current-pose composition')
    require(verified['benchmarks'] and all(row['passed'] for row in verified['benchmarks']),
            'Absolute ACT batch benchmarks failed')
    for value in (config,model):
        require(value['state_dim']==10 and value['action_dim']==10 and value['horizon']==8,
                'Expected state10 and future8 action10')
        require(value['use_camera_extrinsics'] is False and value['use_depth'] is False,
                'Camera extrinsics and depth are excluded')
        require(value['action_encoding']=='absolute_base_flange' and
                value['output_reference_frame']=='robot_base',
                'Model/checkpoint configuration must declare direct absolute base-flange actions')
    require(config['temporal_aggregation'] is False,'Unexpected temporal aggregation setting')
    baseline=BASE/'nn_v5_zed_rgb_delta_official_2000'
    require(read(PREFLIGHT/'split.json')==read(baseline/'split.json'),'Preflight split changed')
    stats,prior=read(PREFLIGHT/'normalization.json'),read(baseline/'normalization.json')
    require(set(stats)=={'pos_mean','pos_std','policy','state_policy'},
            'Absolute statistics must not contain delta/camera normalization')
    require(stats['pos_mean']==prior['pos_mean'] and stats['pos_std']==prior['pos_std'],
            'Train-only absolute XYZ statistics changed')
    require({k:v['windows'] for k,v in read(PREFLIGHT/'dataset.json').items()}==
            {'train':5179,'validation':109,'test':111},'Window counts changed')
    provenance=read(PREFLIGHT/'provenance.json')['source_sha256']
    for source in (TRAINER,ROOT/'scripts/act_rgb_absolute_policy.py',ROOT/'scripts/train_our_data_act.py'):
        require(digest(source)==provenance[source.name],
                f'Preflight source changed: {source.name}; run a new preflight')
    fingerprints={row['episode']:row['output_sha256']
                  for row in read(DATA/'preparation_report.json')['episodes']}
    require(read(PREFLIGHT/'input_sha256.json')==fingerprints,
            'Preflight data differs from the validated prepared episodes')
    require(config['batch_size']==64 and config['epochs']==TARGET,
            'Preflight schedule or batch size differs')
    require(any(row['batch_size']==64 for row in verified['benchmarks']),
            'Requested batch size was not benchmarked')
    return dict(passed=True,directory=str(PREFLIGHT),action_encoding='absolute_base_flange',
                split_and_absolute_xyz_normalization_identical_to_baseline=True)


def main():
    BASE.mkdir(parents=True, exist_ok=True)
    lock = (BASE/'humanego_rgb_absolute_supervisor.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    if active_writer():
        raise RuntimeError('An absolute ACT trainer/preflight is already active; refusing concurrent training')
    RUN.mkdir(parents=True, exist_ok=True)
    (RUN/'supervisor.pid').write_text(str(os.getpid())+'\n')
    env = dict(os.environ, PYTHONUNBUFFERED='1', OMP_NUM_THREADS='4', OPENBLAS_NUM_THREADS='1')
    job = dict(phase='validating_prepared_data', supervisor_pid=os.getpid(), directory=str(RUN),
               target_epochs=TARGET, use_depth=False, use_camera_extrinsics=False,
               state_dim=10, horizon=8, action_encoding='absolute_base_flange',
               recoveries=[], humanego_scope='visual alignment adapted to absolute ACT; no ICT', no_preprocessing_started=True)
    write(RUN/'job.json', job)
    if not completed():
        job['reused_preprocessed_data'] = verify_preprocessing()
        job['phase'] = 'preflight'
        write(RUN/'job.json', job)
        if not (PREFLIGHT/'verification.json').is_file():
            PREFLIGHT.mkdir(exist_ok=True)
            with (PREFLIGHT/'preflight.log').open('w') as stream:
                result = subprocess.run(command(PREFLIGHT, check=True), cwd=ROOT, env=env,
                                        stdout=stream, stderr=subprocess.STDOUT)
            if result.returncode:
                raise RuntimeError('Clean RGB absolute GPU preflight failed; inspect preflight.log')
        job['preflight'] = verify_preflight()

    training = None
    if not completed():
        train_command = command(RUN, resume=(RUN/'last.pt').is_file())
        training = launch(train_command, RUN/'training.log', env)
        job.update(phase='training', training_pid=training.pid, command=train_command)
        (RUN/'training.pid').write_text(str(training.pid)+'\n')
        write(RUN/'job.json', job)
    logger, logger_attempts, last_logger_launch = None, 0, -1000.
    receipt_path = BASE/'swanlab_logging/runs'/RUN.name/'sync_receipt.json'
    training_done, plots_done, finished_at = completed(), False, None
    while True:
        status = read(RUN/'status.json')
        job['training_status'] = status
        if training is not None and training.poll() is not None:
            code = training.returncode
            if code == 0 and completed():
                training_done = True
                job.update(phase='complete', training_completed=True, training_exit_code=code)
                training = None
            else:
                tail = (RUN/'training.log').read_text(errors='replace')[-65536:]
                if ('CUDA error: an illegal memory access was encountered' in tail
                        and len(job['recoveries']) < 2 and (RUN/'last.pt').is_file()):
                    recovery = dict(attempt=len(job['recoveries'])+1, utc=now(),
                                    reason='CUDA illegal memory access', prior_exit_code=code,
                                    prior_status=status)
                    job['recoveries'].append(recovery)
                    write(RUN/f'recovery_{recovery["attempt"]}.json', recovery)
                    if logger is not None and logger.poll() is None:
                        logger.terminate()
                        try:
                            logger.wait(timeout=30)
                        except subprocess.TimeoutExpired:
                            logger.kill()
                            logger.wait(timeout=10)
                    logger = None
                    training = launch(command(RUN, resume=True), RUN/'training.log',
                                      dict(env, CUDA_LAUNCH_BLOCKING='1'))
                    job.update(phase='recovering', training_pid=training.pid)
                    (RUN/'training.pid').write_text(str(training.pid)+'\n')
                    job['logger_after_status_mtime_ns'] = (RUN/'status.json').stat().st_mtime_ns
                else:
                    job.update(phase='failed', training_completed=False, training_exit_code=code)
                    write(RUN/'job.json', job)
                    return 1
        receipt = read(receipt_path)
        logger_complete = receipt.get('status') == 'complete' and receipt.get('sdk_finish_confirmed')
        logger_ready = all((RUN/name).is_file() for name in ['epochs.jsonl', 'config.json', 'dataset.json'])
        if 'logger_after_status_mtime_ns' in job:
            logger_ready &= (RUN/'status.json').stat().st_mtime_ns > job['logger_after_status_mtime_ns']
        if (logger_ready and not logger_complete and (logger is None or logger.poll() is not None)
                and logger_attempts < 3 and time.monotonic()-last_logger_launch >= 60):
            log_command = [str(LOGGER_PYTHON), '-u', str(LOGGER), '--run', str(RUN),
                           '--project', 'HumanEgo', '--name',
                           'ACT-grasp-nn_v5-ZED-RGB-HumanEgoClean-ABSOLUTE-2000-20261028']
            logger = launch(log_command, RUN/'swanlab.log', env)
            logger_attempts += 1
            last_logger_launch = time.monotonic()
            (RUN/'swanlab.pid').write_text(str(logger.pid)+'\n')
        job['logger'] = dict(pid=logger.pid if logger else None, attempts=logger_attempts,
                             status=receipt.get('status'), url=receipt.get('url'))
        write(RUN/'job.json', job)
        if training_done:
            if not plots_done:
                with (RUN/'plots.log').open('ab') as stream:
                    result = subprocess.run([str(PYTHON), str(ROOT/'scripts/plot_our_data_act_results.py'),
                                             '--run', str(RUN), '--require-complete'],
                                            cwd=ROOT, env=env, stdout=stream, stderr=subprocess.STDOUT)
                job['plots_exit_code'] = result.returncode
                plots_done, finished_at = True, time.monotonic()
            if logger_complete or time.monotonic()-finished_at >= 600:
                write(RUN/'job.json', job)
                return 0
        time.sleep(15)


if __name__ == '__main__':
    try:
        raise SystemExit(main())
    except Exception as error:
        RUN.mkdir(parents=True, exist_ok=True)
        prior = read(RUN/'job.json')
        prior.update(phase='supervisor_failed', error_type=type(error).__name__, message=str(error))
        write(RUN/'job.json', prior)
        raise
