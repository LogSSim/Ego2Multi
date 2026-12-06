#!/usr/bin/env python3
"""Validate incremental stereo deliveries and publish immutable training reports."""
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback

from lemon_multiview_data import ROOT, OUT, PRIOR, VERSION, HW, sha, write_json
from validate_lemon_multiview import validate


def now():
    return datetime.now(timezone.utc).isoformat()


def read(path):
    return json.loads(path.read_text())


def alive(pid, needle):
    try:
        return needle in (Path('/proc')/str(pid)/'cmdline').read_text()
    except (OSError, ValueError):
        return False


def validate_one(row, role):
    name = row['episode']
    receipt = read(OUT/'data'/role/'diagnostics'/(name+'.json'))
    result = validate(row, role, OUT/'data'/role/'episodes'/(name+'.npz'), receipt)
    write_json(OUT/'validation'/role/(name+'.json'), result)
    return result


def recover_local_workers(rows):
    """Restart interrupted local jobs; failed episodes get at most two retries."""
    history = OUT/'failure_history'
    history.mkdir(exist_ok=True)
    for failure in (OUT/'failures').glob('*.json'):
        previous = list(history.glob(failure.stem+'.attempt*.json'))
        if len(previous) < 2:
            failure.replace(history/(failure.stem+'.attempt'+str(len(previous)+1)+'.json'))
    pending = [(r['episode'], role) for r in rows if r['processing_host'] == 'local'
               for role in ('head', 'fix')
               if not (OUT/'data'/role/'diagnostics'/(r['episode']+'.json')).exists()
               and not (OUT/'failures'/(role+'_'+r['episode']+'.json')).exists()]
    jobs_path = OUT/'local_workers.json'
    jobs = read(jobs_path) if jobs_path.exists() else []
    for worker in range(2):
        job = next((j for j in jobs if j['worker'] == worker), None)
        if not pending or (job and alive(job['pid'], 'prepare_lemon_multiview.py')):
            continue
        command = [sys.executable, '-u', str(ROOT/'scripts/prepare_lemon_multiview.py'),
                   '--worker-id', str(worker), '--host', 'local']
        environment = dict(os.environ, OMP_NUM_THREADS='2', OPENBLAS_NUM_THREADS='1',
                           HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1')
        with (OUT/f'worker{worker}.log').open('a') as log:
            process = subprocess.Popen(command, cwd=ROOT, env=environment,
                                       stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        jobs = [j for j in jobs if j['worker'] != worker]
        jobs.append(dict(worker=worker, pid=process.pid, command=command))
    write_json(jobs_path, jobs)
    return jobs


def publish_training_report(role, rows, receipts, validations):
    path = OUT/'train'/role/'preparation_report.json'
    if path.exists():
        return read(path)
    eligible = [r for r in rows if r['training_eligible']]
    if any((role, r['episode']) not in validations for r in eligible):
        return None
    assert len(eligible) == 48 and sum(r['frames'] for r in eligible) == 7579
    split = read(PRIOR/'split.json')
    names = {r['episode'] for r in eligible}
    assert set(sum(split.values(), [])) == names
    assert sum(map(len, split.values())) == len(names)
    assert [len(split[k]) for k in ('train', 'validation', 'test')] == [38, 5, 5]
    directory = OUT/'train'/role/'episodes'
    assert {p.stem for p in directory.glob('*.npz')} == names
    episodes = []
    for row in sorted(eligible, key=lambda r: r['episode']):
        name = row['episode']
        receipt = receipts[role, name]
        validation = validations[role, name]
        assert validation['status'] == 'passed'
        assert validation['prepared_npz_sha256'] == receipt['prepared_npz_sha256']
        assert validation['source_raw_sha256'] == row['sha256']
        target = directory/(name+'.npz')
        published = OUT/'data'/role/'episodes'/target.name
        assert target.stat().st_ino == published.stat().st_ino
        episodes.append({k: v for k, v in receipt.items() if k != 'frame_diagnostics'})
    contract = read(OUT/'runtime/worker0_visual_contract.json')
    assert contract['id'] == 'humanego_lama_virtual_gripper_v1'
    report = dict(status='passed', created_utc=now(), target_version=VERSION,
                  camera_names=[role+'_left', role+'_right'], stereo_multiview=True,
                  image_size=list(HW), state_dim=28, action_dim=10,
                  coordinate_frame='desk_marker', controlled_frame='grasp_center_not_flange',
                  close_threshold=.90, reopen_threshold=1.,
                  episodes=episodes, total_frames=sum(r['frames'] for r in eligible),
                  valid_frames=sum(e['valid_frames'] for e in episodes),
                  visual_preprocessing_id=contract['id'], visual_preprocessing_contract=contract,
                  all_independent_validations_passed=True,
                  source_intake=str(OUT/'intake/sources.json'),
                  source_prior_split=str(PRIOR/'split.json'), source_prior_split_sha256=sha(PRIOR/'split.json'),
                  split_counts={k: len(v) for k, v in split.items()},
                  excluded_episodes=[r['episode'] for r in rows if not r['training_eligible']],
                  excluded_episode_reasons=read(ROOT/'visualize/lemon_close090/output/review_exclusions.json'),
                  left_depth_source='recorded optical Z aligned to left RGB',
                  right_depth_source='native stereo reprojection with calibrated right intrinsics and baseline; z-buffer, zero holes',
                  current_state_causal=False, state_uses_future_frames=True,
                  observation_limitation='Same-frame observations are temporally fitted offline demonstration proxies; online robot rollout is not evaluated.')
    write_json(OUT/'train'/role/'split.json', split)
    write_json(path, report)
    return report


def main():
    handle = (OUT/'pipeline.lock').open('a')
    fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
    state = dict(phase='processing_and_validating', pid=os.getpid(), started_utc=now(),
                 expected_episodes_per_role=53, expected_frames_per_role=8314,
                 training_episodes_per_role=48, excluded_episodes_per_role=5)
    pending = {}
    failures = {}
    with ThreadPoolExecutor(max_workers=2) as pool:
        while True:
            rows = read(OUT/'intake/sources.json')['episodes']
            assert len(rows) == 53 and sum(r['frames'] for r in rows) == 8314
            sources = {r['episode']: r for r in rows}
            jobs = recover_local_workers(rows)
            for key, future in list(pending.items()):
                if not future.done():
                    continue
                del pending[key]
                try:
                    future.result()
                except Exception as error:
                    traceback.print_exc()
                    failures[key] = dict(role=key[0], episode=key[1], error=repr(error), updated_utc=now())
                    write_json(OUT/'validation_failures'/key[0]/(key[1]+'.json'), failures[key])
            receipts = {}
            validations = {}
            progress = {}
            for role in ('head', 'fix'):
                for path in sorted((OUT/'data'/role/'diagnostics').glob('*.json')):
                    if path.stem not in sources:
                        continue
                    key = role, path.stem
                    receipts[key] = read(path)
                    result_path = OUT/'validation'/role/path.name
                    if result_path.exists():
                        result = read(result_path)
                        if (result['status'] == 'passed' and
                                result['prepared_npz_sha256'] == receipts[key]['prepared_npz_sha256']):
                            validations[key] = result
                            continue
                    if key not in pending and key not in failures:
                        pending[key] = pool.submit(validate_one, sources[path.stem], role)
                published = [v for (r, _), v in receipts.items() if r == role]
                passed = [v for (r, _), v in validations.items() if r == role]
                report = publish_training_report(role, rows, receipts, validations)
                progress[role] = dict(processed_episodes=len(published),
                                      processed_frames=sum(v['frames'] for v in published),
                                      independently_validated_episodes=len(passed),
                                      validated_frames=sum(v['frames'] for v in passed),
                                      training_report_ready=report is not None)
            state.update(progress=progress, pending_validations=len(pending),
                         validation_failures=list(failures.values()), updated_utc=now())
            if len(validations) == 106:
                # Release preprocessing models before either ACT preflight allocates GPU memory.
                if any(alive(j['pid'], 'prepare_lemon_multiview.py') for j in jobs):
                    state['phase'] = 'waiting_for_preprocessing_workers_to_exit'
                else:
                    state.update(phase='data_complete', completed_utc=now(),
                                 total_role_episodes=106, total_role_frames=16628)
                    write_json(OUT/'data_complete.json', state)
                    write_json(OUT/'pipeline_status.json', state)
                    return
            write_json(OUT/'pipeline_status.json', state)
            time.sleep(8)


if __name__ == '__main__':
    main()
