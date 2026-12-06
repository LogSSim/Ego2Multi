#!/usr/bin/env python3
"""Verify and atomically assemble independently processed HumanEgo RGB shards.

Processed artifacts are hard-linked on the same filesystem, so each shard's
verified files remain usable and no second copy of its RGB arrays is needed.
Cross-filesystem output uses atomic copies. Source recordings/prepared baseline
episodes are always read-only, and NPZ depth arrays are never deserialized.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import errno
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
import time

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from preprocess.HumanEgoZED import (IDENTIFIER, UNCHANGED_FIELDS, array_sha,
    read_episode, sha, verify_unchanged, write_json)


def now():
    return datetime.now(timezone.utc).isoformat()


def load_json(path):
    return json.loads(Path(path).read_text())


def require(condition, message):
    if not condition:
        raise ValueError(message)


def verify_source_manifest(manifest):
    require(bool(manifest), 'Source manifest must not be empty')
    require(len({r['path'] for r in manifest}) == len(manifest), 'Duplicate source paths')
    for row in manifest:
        path = Path(row['path'])
        require(path.is_file(), f'Missing preprocessing source: {path}')
        require(path.stat().st_size == row['bytes'] and sha(path) == row['sha256'],
                f'Preprocessing source changed: {path}')


def verify_model_manifest(contract):
    """Resolve only existing local weights; this check cannot fetch models."""
    from huggingface_hub import hf_hub_download, snapshot_download
    cfg = contract['config']
    cache = ROOT/'preours/post_cache/hub'
    dino = Path(snapshot_download(cfg['dino_model_id'], cache_dir=str(cache), local_files_only=True))/'model.safetensors'
    paths = dict(dino_model_sha256=dino,
        sam2_sha256=Path(hf_hub_download(cfg['sam2_repo_id'], cfg['sam2_filename'],
                                      cache_dir=str(cache), local_files_only=True)),
        lama_sha256=Path(hf_hub_download(cfg['lama_repo_id'], cfg['lama_filename'],
                                      cache_dir=str(cache), local_files_only=True)))
    for key, path in paths.items():
        require(sha(path) == contract['provenance'][key], f'Current cached model differs: {path}')
    return {key:dict(path=str(path), sha256=contract['provenance'][key]) for key,path in paths.items()}


def verify_video(path, expected_frames):
    capture = cv2.VideoCapture(str(path))
    require(capture.isOpened(), f'Cannot open comparison video: {path}')
    count = 0
    try:
        while capture.read()[0]:
            count += 1
    finally:
        capture.release()
    require(count == expected_frames, f'{path}: decoded {count}, expected {expected_frames}')


def atomic_artifact(source, destination):
    """Never overwrite a different artifact during retries or partial merges."""
    source, destination = Path(source), Path(destination)
    require(source.is_file() and not source.is_symlink(), f'Expected regular artifact: {source}')
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        require(destination.is_file() and source.stat().st_size == destination.stat().st_size
                and sha(source) == sha(destination), f'Existing artifact differs: {destination}')
        return 'reused'
    temporary = destination.with_name(destination.name + f'.merge-{os.getpid()}.tmp')
    if temporary.exists():
        temporary.unlink()
    method = 'hardlink'
    try:
        try:
            os.link(source, temporary)
        except OSError as error:
            if error.errno != errno.EXDEV:
                raise
            shutil.copy2(source, temporary)
            method = 'atomic_copy'
        # Verify before the visible name is created; concurrent different runs
        # are unsupported, but an interrupted single merge is fully rerunnable.
        require(temporary.stat().st_size == source.stat().st_size and sha(temporary) == sha(source),
                f'Artifact transfer mismatch: {destination}')
        os.replace(temporary, destination)
    finally:
        if temporary.exists():
            temporary.unlink()
    return method


def inspect_shards(shard_paths, expected_episodes=50, expected_frames=5799,
                   verify_cached_models=True):
    require(len(shard_paths) == len(set(shard_paths)), 'Shard paths must be unique')
    rows, reference = [], None
    names = set()
    for shard in shard_paths:
        report = load_json(shard/'preparation_report.json')
        qa = load_json(shard/'contract_qa.json')
        contract = load_json(shard/'runtime_contract.json')
        manifest = load_json(shard/'source_manifest.json')
        split = load_json(shard/'split.json')
        require(report['status'] == qa['status'] == 'passed', f'Incomplete shard: {shard}')
        require(report['identifier'] == qa['identifier'] == IDENTIFIER, f'Wrong visual variant: {shard}')
        require(report['runtime_contract'] == qa['runtime_contract'] == contract, f'Contract mismatch: {shard}')
        require(report['source_manifest'] == qa['source_manifest'] == manifest, f'Manifest mismatch: {shard}')
        require(report['depth_arrays_deserialized'] is False and qa['depth_arrays_deserialized'] is False,
                f'Depth was deserialized: {shard}')
        for gate in ('all_episode_payloads_bitwise_verified', 'all_rgb_arrays_saved_and_reread_exact',
                     'all_comparison_videos_fully_decoded', 'labels_and_state_never_modified',
                     'future_labels_never_passed_to_visual_engine',
                     'protected_object_pixels_all_frames_exactly_unchanged'):
            require(qa.get(gate) is True, f'Missing QA gate {gate}: {shard}')
        require(report.get('all_labels_current_state_timestamps_validity_bitwise_equal') is True,
                f'Labels/state were not verified: {shard}')
        require(contract.get('uses_future') is False and contract.get('uses_depth') is False,
                'The shared visual contract must be RGB/current-state only')
        verify_source_manifest(manifest)
        source_code_sha = hashlib.sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest()
        require(report['source_code_manifest_sha256'] == source_code_sha,
                f'Source manifest fingerprint mismatch: {shard}')
        require(report['episodes_count'] == qa['episodes_count'] == len(report['episodes']),
                f'Episode count mismatch: {shard}')
        require(report['frames_total'] == qa['frames_total'] == sum(r['frames'] for r in report['episodes']),
                f'Frame count mismatch: {shard}')
        expected_keys = {'source_root': report['source_root'], 'contract': contract,
                         'manifest': manifest, 'source_code_sha': source_code_sha, 'split': split,
                         'original_split_sha256': sha(shard/'split.json')}
        if reference is None:
            reference = expected_keys
            if verify_cached_models:
                reference['cached_model_verification'] = verify_model_manifest(contract)
        else:
            for key,value in expected_keys.items():
                require(reference[key] == value, f'Shards disagree on {key}: {shard}')
        shard_names = {r['episode'] for r in report['episodes']}
        require(len(shard_names) == len(report['episodes']), f'Duplicate episodes in {shard}')
        require(not names.intersection(shard_names), f'Episodes overlap across shards: {names.intersection(shard_names)}')
        require({p.stem for p in (shard/'episodes').glob('episode_*.npz')} == shard_names,
                f'Unexpected/missing NPZ episodes: {shard}')
        require({p.stem for p in (shard/'diagnostics').glob('episode_*.json')} == shard_names,
                f'Unexpected/missing diagnostics: {shard}')
        names.update(shard_names)
        rows.extend((shard,row) for row in report['episodes'])
    require(reference is not None, 'No shards supplied')
    source = Path(reference['source_root'])
    require({p.stem for p in source.glob('episode_*.npz')} == names,
            'Shard union is not exactly the original prepared episode set')
    split = reference['split']
    split_names = sum([split[k] for k in ('train','validation','test')], [])
    require(len(split_names) == len(set(split_names)) and set(split_names) == names,
            'The fixed split is not an exact non-overlapping episode partition')
    require(len(rows) == expected_episodes, f'Expected {expected_episodes} episodes, got {len(rows)}')
    require(sum(row['frames'] for _,row in rows) == expected_frames,
            f'Expected {expected_frames} frames')
    return sorted(rows, key=lambda pair:pair[1]['episode']), reference


def verify_episode(shard, row, source_root, contract, source_code_sha):
    name = row['episode']
    original_path, processed_path = source_root/(name+'.npz'), shard/'episodes'/(name+'.npz')
    require(sha(original_path) == row['source_sha256'], f'Original prepared episode changed: {name}')
    require(sha(processed_path) == row['output_sha256'], f'Processed episode changed: {name}')
    original, original_meta = read_episode(original_path)
    processed, metadata = read_episode(processed_path)
    verify_unchanged(original, processed)
    require(len(original['rgb']) == row['frames'], f'Frame mismatch: {name}')
    require(array_sha(original['rgb']) == row['source_rgb_sha256'], f'Original RGB hash mismatch: {name}')
    require(array_sha(processed['rgb']) == row['output_rgb_sha256'], f'Processed RGB hash mismatch: {name}')
    require({k:array_sha(original[k]) for k in UNCHANGED_FIELDS} == row['preserved_payload_sha256'],
            f'Preserved payload hash mismatch: {name}')
    visual = metadata['visual_preprocessing']
    require(visual['id'] == IDENTIFIER and visual['runtime_contract'] == contract,
            f'Episode visual contract differs: {name}')
    require(visual['source_code_manifest_sha256'] == source_code_sha,
            f'Episode source code differs: {name}')
    require(visual['source_prepared_sha256'] == row['source_sha256'] and
            visual['source_rgb_sha256'] == row['source_rgb_sha256'], f'Episode provenance differs: {name}')
    for gate in ('render_uses_future_target', 'target_state_labels_modified', 'depth_deserialized'):
        require(visual[gate] is False, f'Episode forbidden input/change {gate}: {name}')
    with np.load(processed_path, allow_pickle=False) as saved:
        require('depth' not in saved.files, f'Depth was written: {name}')
        mask, protected = saved['arm_removal_mask'], saved['protected_object_mask']
    require(mask.shape == protected.shape == original['rgb'].shape[:3], f'Mask shape mismatch: {name}')
    require(mask.dtype == protected.dtype == np.uint8 and np.isin(mask,[0,255]).all()
            and np.isin(protected,[0,255]).all(), f'Mask encoding mismatch: {name}')
    require(not ((mask>0)&(protected>0)).any(), f'Protected object included in removal mask: {name}')
    diagnostics = load_json(shard/'diagnostics'/(name+'.json'))
    require(diagnostics['status'] == 'passed' and diagnostics['summary'] == row,
            f'Diagnostics/report mismatch: {name}')
    require(diagnostics['source_sha256'] == row['source_sha256'] and
            diagnostics['output_sha256'] == row['output_sha256'], f'Diagnostic hash mismatch: {name}')
    require(len(diagnostics['frames']) == row['frames'], f'Diagnostic frame mismatch: {name}')
    for i, frame in enumerate(diagnostics['frames']):
        engine = frame['engine']
        require(frame['frame_row'] == i and frame['frame_index'] == int(original['frame_index'][i])
                and frame['time_s'] == float(original['time_s'][i]), f'Diagnostic alignment mismatch: {name}/{i}')
        require(frame.get('protected_object_pixels_exactly_unchanged') is True and
                engine.get('protected_object_pixels_unchanged') is True and
                engine.get('outside_mask_unchanged') is True,
                f'Protected/outside pixel QA failed: {name}/{i}')
        require(engine['mask_pixels'] == int((mask[i]>0).sum()) and
                engine['protected_object_pixels'] == int((protected[i]>0).sum()),
                f'Diagnostic mask count differs: {name}/{i}')
    verify_video(shard/'comparisons'/(name+'.mp4'), row['frames'])
    for frame in row['comparison_png_rows']:
        require((shard/'comparisons'/name/f'{frame:06d}.png').is_file(), f'Missing comparison PNG: {name}/{frame}')
    return diagnostics


def run(args):
    started = time.monotonic()
    shards = [p.resolve() for p in args.shards]
    output = args.output.resolve()
    require(output not in shards, 'Final output must be separate from every shard')
    rows, reference = inspect_shards(shards, args.expected_episodes, args.expected_frames)
    source = Path(reference['source_root'])
    require((output/'episodes').resolve() != source.resolve(), 'Refusing to overwrite original prepared episodes')
    expected_names = {r['episode'] for _,r in rows}
    existing = {p.stem for p in (output/'episodes').glob('episode_*.npz')}
    require(existing.issubset(expected_names), f'Unexpected episodes already in merge output: {existing-expected_names}')
    summaries, transfer_methods = [], {}
    report = dict(schema_version=1, status='running', identifier=IDENTIFIER, started_utc=now(),
        source_root=str(source), output_root=str(output), shard_roots=list(map(str,shards)),
        runtime_contract=reference['contract'], source_manifest=reference['manifest'],
        source_code_manifest_sha256=reference['source_code_sha'],
        merge_source_path=str(Path(__file__).resolve()), merge_source_sha256=sha(__file__),
        cached_model_verification=reference.get('cached_model_verification'),
        depth_arrays_deserialized=False, depth_arrays_written=False,
        all_labels_current_state_timestamps_validity_bitwise_equal=True,
        no_future_pose_in_render=True, target_version='nn_v5', episodes=[])
    if not args.verify_only:
        output.mkdir(parents=True, exist_ok=True)
        write_json(output/'preparation_report.json', report)
    for index,(shard,row) in enumerate(rows):
        diagnostics = verify_episode(shard,row,source,reference['contract'],reference['source_code_sha'])
        summary = dict(row)
        summary.update(prepared_path=str(output/'episodes'/(row['episode']+'.npz')),
                       comparison_video=str(output/'comparisons'/(row['episode']+'.mp4')),
                       preprocessing_shard_root=str(shard))
        summaries.append(summary)
        if not args.verify_only:
            name = row['episode']
            artifacts = [(shard/'episodes'/(name+'.npz'), output/'episodes'/(name+'.npz')),
                         (shard/'comparisons'/(name+'.mp4'), output/'comparisons'/(name+'.mp4'))]
            sample_root = shard/'comparisons'/name
            artifacts.extend((p,output/'comparisons'/name/p.relative_to(sample_root))
                             for p in sample_root.rglob('*') if p.is_file())
            for before,after in artifacts:
                method = atomic_artifact(before,after)
                transfer_methods[method] = transfer_methods.get(method,0)+1
            diagnostics['summary'] = summary
            write_json(output/'diagnostics'/(name+'.json'),diagnostics)
            report.update(episodes=summaries)
            write_json(output/'preparation_report.json',report)
            write_json(output/'progress.json',dict(status='merging',verified_episodes=index+1,
                       episodes_total=len(rows),updated_utc=now()))
        print(f'[{index+1}/{len(rows)}] verified {row["episode"]}: {row["frames"]} frames',flush=True)
    # No partial dataset is marked passed. Recheck code once more after all I/O.
    verify_source_manifest(reference['manifest'])
    warnings = dict(
        mask_absent_frames=sum(len(r['no_mask_frame_rows']) for r in summaries),
        mask_above_45_percent_frames=sum(len(r['large_mask_frame_rows']) for r in summaries),
        object_protection_missing_frames=sum(len(r['object_protection_missing_frame_rows']) for r in summaries),
        valid_current_state_but_virtual_gripper_not_in_image_frames=sum(len(r['virtual_gripper_not_rendered_frame_rows']) for r in summaries),
        warning_policy='Warnings require visual inspection; mechanical contract QA does not certify segmentation quality.')
    report.update(status='passed',completed_utc=now(),episodes_count=len(summaries),
        frames_total=sum(r['frames'] for r in summaries),elapsed_s=round(time.monotonic()-started,2),
        protected_object_pixels_all_frames_exactly_unchanged=True,visual_qa_warnings=warnings,
        transfer_methods=transfer_methods,episodes=summaries,verify_only=args.verify_only,
        split_sha256=reference['original_split_sha256'],
        split_semantic_sha256=hashlib.sha256(json.dumps(reference['split'],sort_keys=True).encode()).hexdigest())
    if not args.verify_only:
        require({p.stem for p in (output/'episodes').glob('episode_*.npz')} == expected_names,
                'Final episode directory is incomplete')
        qa = dict(status='passed',created_utc=now(),identifier=IDENTIFIER,
            episodes_count=len(summaries),frames_total=report['frames_total'],
            all_episode_payloads_bitwise_verified=True,all_rgb_arrays_saved_and_reread_exact=True,
            all_comparison_videos_fully_decoded=True,labels_and_state_never_modified=True,
            future_labels_never_passed_to_visual_engine=True,depth_arrays_deserialized=False,
            protected_object_pixels_all_frames_exactly_unchanged=True,
            outside_mask_pixels_all_frames_verified_by_preprocessing_diagnostics=True,
            exact_original_episode_partition_verified=True,split_unchanged=True,
            runtime_contract=reference['contract'],source_manifest=reference['manifest'],
            visual_qa_warnings=warnings)
        write_json(output/'runtime_contract.json',reference['contract'])
        write_json(output/'source_manifest.json',reference['manifest'])
        atomic_artifact(shards[0]/'split.json',output/'split.json')
        write_json(output/'contract_qa.json',qa)
        write_json(output/'preparation_report.json',report)
        write_json(output/'progress.json',dict(status='complete',completed_utc=now(),
            episodes_count=len(summaries),frames_total=report['frames_total']))
    print(json.dumps({k:report[k] for k in ('status','episodes_count','frames_total','elapsed_s','verify_only')}),flush=True)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--shards',type=Path,nargs='+',required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--expected-episodes',type=int,default=50)
    parser.add_argument('--expected-frames',type=int,default=5799)
    parser.add_argument('--verify-only',action='store_true')
    args = parser.parse_args()
    try:
        run(args)
    except Exception as error:
        if not args.verify_only:
            output = args.output.resolve()
            # Keep a failed merge out of the trainer, including failed retries.
            report_path = output/'preparation_report.json'
            if report_path.is_file():
                report = load_json(report_path)
                report.update(status='failed',error=f'{type(error).__name__}: {error}',failed_utc=now())
                write_json(report_path,report)
            write_json(output/'progress.json',dict(status='failed',updated_utc=now(),
                       error=f'{type(error).__name__}: {error}'))
        raise


if __name__ == '__main__':
    main()
