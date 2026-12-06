#!/usr/bin/env python3
"""Supervise the separate HumanEgo visual-alignment RGB delta ACT run.

Runs only offline preprocessing and local training. It never opens a camera
or sends robot commands. All artifacts have their own experiment directory.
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
RUN = BASE / 'nn_v5_humanego_rgb_delta_clean_2000'
PREFLIGHT = BASE / 'preflight_humanego_rgb_delta_clean'
PYTHON = Path('/home/operator/anaconda3/envs/humanego/bin/python')
LOGGER_PYTHON = ROOT / 'our_data/robot_act_20261014/swanlab_logging/.venv/bin/python'
TRAINER = ROOT / 'scripts/train_our_data_act_humanego_rgb.py'
PREPROCESSOR = ROOT / 'scripts/preprocess_humanego_object_rgb.py'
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
              '--backbone-weights', str(WEIGHTS), '--visual-code',
              str(ROOT/'scripts/merge_humanego_rgb_shards.py'), str(Path(__file__).resolve())]
    if check:
        result += ['--check-only', '--benchmark-batches', '64']
    if resume:
        result.append('--resume')
    return result


def active_writer():
    names = {str(TRAINER).encode(), str(PREPROCESSOR).encode()}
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


def verify_preprocessing():
    report, qa = read(DATA/'preparation_report.json'), read(DATA/'contract_qa.json')
    assert report.get('status') == qa.get('status') == 'passed'
    assert report['episodes_count'] == qa['episodes_count'] == 50
    assert report['frames_total'] == qa['frames_total'] == 5799
    assert report['all_labels_current_state_timestamps_validity_bitwise_equal']
    assert qa['future_labels_never_passed_to_visual_engine']
    assert qa['depth_arrays_deserialized'] is False
    assert len(list((DATA/'episodes').glob('episode_*.npz'))) == 50
    # Fail if code changed midway through a resumable preprocessing run.
    for row in read(DATA/'source_manifest.json'):
        assert digest(Path(row['path'])) == row['sha256'], row['path']
    return dict(passed=True, directory=str(DATA), episodes=50, frames=5799,
                report_sha256=digest(DATA/'preparation_report.json'),
                visual_qa=report.get('visual_qa_warnings'))


def preprocess_shards(job, env):
    """Independent writers with separate reports; merge after all have passed."""
    review = read(BASE/'preflight_humanego_preprocessing_protected/visual_review.json')
    engine_path = ROOT/'preprocess/EmbodimentCleanRGB.py'
    assert review.get('passed') and review['engine_sha256'] == digest(engine_path), (
        'Inspect real raw/mask/clean/render images and record current engine review first')
    if read(DATA/'contract_qa.json').get('status') == 'passed':
        return verify_preprocessing()
    names = sorted(p.stem for p in (BASE/'prepared_act/episodes').glob('episode_*.npz'))
    assert len(names) == 50
    shards, children = [], []
    for index in range(3):
        shard = BASE/'humanego_preprocess_shards'/f'part_{index+1}'
        shards.append(shard)
        process_command = [str(PYTHON), '-u', str(PREPROCESSOR), '--output', str(shard),
                           '--device', 'cuda', '--resume', '--check-determinism']
        for name in names[index::3]:
            process_command += ['--episode', name]
        children.append(launch(process_command, RUN/f'preprocessing_{index+1}.log', env))
    job['preprocessing_pids'] = [child.pid for child in children]
    write(RUN/'job.json', job)
    try:
        while any(child.poll() is None for child in children):
            for index, child in enumerate(children):
                if child.poll() not in (None, 0):
                    raise RuntimeError(f'Preprocessing shard {index+1} failed; inspect its log')
            job['preprocessing_progress'] = [read(shard/'progress.json') for shard in shards]
            write(RUN/'job.json', job)
            time.sleep(15)
        assert all(child.returncode == 0 for child in children)
    except BaseException:
        for child in children:
            if child.poll() is None:
                child.terminate()
        for child in children:
            try:
                child.wait(timeout=30)
            except subprocess.TimeoutExpired:
                child.kill()
        raise
    merge_command = [str(PYTHON), '-u', str(ROOT/'scripts/merge_humanego_rgb_shards.py'),
                     '--shards', *map(str, shards), '--output', str(DATA)]
    with (RUN/'preprocessing_merge.log').open('ab') as stream:
        result = subprocess.run(merge_command, cwd=ROOT, env=env,
                                stdout=stream, stderr=subprocess.STDOUT)
    if result.returncode:
        raise RuntimeError('Preprocessed shard merge failed; inspect preprocessing_merge.log')
    return verify_preprocessing()


def main():
    BASE.mkdir(parents=True, exist_ok=True)
    lock = (BASE/'humanego_rgb_supervisor.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    if active_writer():
        raise RuntimeError('A clean-image writer is already active; refusing a second writer')
    RUN.mkdir(parents=True, exist_ok=True)
    (RUN/'supervisor.pid').write_text(str(os.getpid())+'\n')
    env = dict(os.environ, PYTHONUNBUFFERED='1', OMP_NUM_THREADS='4', OPENBLAS_NUM_THREADS='1')
    job = dict(phase='preprocessing', supervisor_pid=os.getpid(), directory=str(RUN),
               target_epochs=TARGET, use_depth=False, use_camera_extrinsics=False,
               state_dim=10, horizon=8, action_encoding='current_flange_relative_delta',
               recoveries=[], humanego_scope='visual alignment adapted to ACT; no ICT')
    write(RUN/'job.json', job)
    if not completed():
        job['preprocessing'] = preprocess_shards(job, env)
        job['phase'] = 'preflight'
        write(RUN/'job.json', job)
        PREFLIGHT.mkdir(exist_ok=True)
        with (PREFLIGHT/'preflight.log').open('w') as stream:
            result = subprocess.run(command(PREFLIGHT, check=True), cwd=ROOT, env=env,
                                    stdout=stream, stderr=subprocess.STDOUT)
        if result.returncode:
            raise RuntimeError('Clean RGB delta GPU preflight failed; inspect preflight.log')
        verified, config = read(PREFLIGHT/'verification.json'), read(PREFLIGHT/'config.json')
        assert verified['passed'] and verified['depth_loaded'] is False
        assert verified['benchmarks'] and all(row['passed'] for row in verified['benchmarks'])
        assert config['state_dim'] == 10 and config['use_camera_extrinsics'] is False
        assert config['temporal_aggregation'] is False
        baseline = BASE/'nn_v5_zed_rgb_delta_official_2000'
        assert read(PREFLIGHT/'split.json') == read(baseline/'split.json')
        assert read(PREFLIGHT/'normalization.json') == read(baseline/'normalization.json')
        assert {k:v['windows'] for k,v in read(PREFLIGHT/'dataset.json').items()} == {
            'train':5179, 'validation':109, 'test':111}
        job['preflight'] = dict(passed=True, directory=str(PREFLIGHT),
                               split_and_normalization_identical_to_baseline=True)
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
                           'ACT-grasp-nn_v5-ZED-RGB-HumanEgoClean-DELTA-2000-20261027']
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
