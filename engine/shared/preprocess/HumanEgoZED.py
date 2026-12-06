#!/usr/bin/env python3
"""Create an independent HumanEgo-style visual ACT ablation from prepared ZED data.

This adaptation reuses the released visual idea (remove the real embodiment with
Grounding DINO/SAM2 + LaMa and render a common virtual gripper). It is not a full
reimplementation of HumanEgo's object-centric ICT/flow-matching policy. Existing
current-state estimates and nn_v5 future labels remain bitwise unchanged.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import time

import cv2
import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
IDENTIFIER = 'humanego_lama_virtual_gripper_v1'
# This whitelist is deliberate: accessing an NPZ's files does not load depth.
FIELDS = ('rgb', 'state_action10', 'target_action10', 'camera_state9',
          'frame_index', 'time_s', 'zed_image_timestamp_ns', 'valid',
          'state_valid', 'target_valid', 'camera_matrix',
          'original_camera_matrix', 'T_base_zed', 'T_flange_pinch_open',
          'metadata_json')
UNCHANGED_FIELDS = tuple(k for k in FIELDS if k not in ('rgb', 'metadata_json'))


def now():
    return datetime.now(timezone.utc).isoformat()


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def array_sha(array):
    return hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()


def write_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
    tmp.replace(path)


def read_episode(path):
    with np.load(path, allow_pickle=False) as archive:
        missing = set(FIELDS) - set(archive.files)
        if missing:
            raise ValueError(f'{path}: missing {sorted(missing)}')
        result = {key: archive[key].copy() for key in FIELDS}
    n, height, width, channels = result['rgb'].shape
    assert channels == 3 and result['rgb'].dtype == np.uint8
    assert result['state_action10'].shape == result['target_action10'].shape == (n, 10)
    assert result['valid'].shape == (n,)
    metadata = json.loads(str(result['metadata_json']))
    assert metadata['target_version'] == 'nn_v5'
    assert metadata['current_state_causal'] and not metadata['state_uses_future_frames']
    return result, metadata


def verify_unchanged(source, destination):
    for key in UNCHANGED_FIELDS:
        # Bytes, rather than allclose, also preserve NaN and invalid-row payloads.
        a, b = source[key], destination[key]
        assert a.shape == b.shape and a.dtype == b.dtype, key
        assert a.tobytes() == b.tobytes(), key


def put_label(image, label):
    image = image.copy()
    cv2.rectangle(image, (0, 0), (image.shape[1], 21), (25, 25, 25), -1)
    cv2.putText(image, label, (6, 15), cv2.FONT_HERSHEY_SIMPLEX, .42,
                (245, 245, 245), 1, cv2.LINE_AA)
    return image


def comparison(source, clean, rendered, mask, frame, grasp):
    tint = source.copy()
    active = mask > 0
    tint[active] = (tint[active].astype(np.float32) * .35 + np.array([255, 40, 40]) * .65).astype(np.uint8)
    panels = [put_label(source, f'Original RGB | frame {frame}'),
              put_label(tint, 'DINO + SAM2 removal mask'),
              put_label(clean, 'LaMa arm-free RGB'),
              put_label(rendered, f'ACT input | current grasp {grasp}')]
    return np.concatenate((np.concatenate(panels[:2], axis=1),
                           np.concatenate(panels[2:], axis=1)), axis=0)


def source_manifest():
    paths = [Path(__file__), REPO/'scripts/preprocess_humanego_object_rgb.py',
             REPO/'preprocess/EmbodimentCleanRGB.py', REPO/'preprocess/Lama.py',
             REPO/'preprocess/VisualKpts.py', REPO/'cfg/preprocess/base/Lama.yaml',
             REPO/'cfg/preprocess/base/VisualKpts.yaml',
             REPO/'preprocess/HumanEgoZED_README.md',
             REPO/'preprocess/README.md', REPO/'README.md']
    return [dict(path=str(p), sha256=sha(p), bytes=p.stat().st_size) for p in paths if p.is_file()]


def get_contract(engine):
    value = getattr(engine, 'runtime_contract', None)
    if callable(value):
        value = value()
    if value is None:
        value = getattr(engine, 'contract', None)
        if callable(value):
            value = value()
    if not isinstance(value, dict):
        raise TypeError('CleanImageEngine must expose JSON-serializable runtime_contract or contract')
    # Test before doing any expensive processing.
    json.dumps(value, allow_nan=False)
    return value


def run(args):
    from preprocess.EmbodimentCleanRGB import CleanImageEngine
    started = time.monotonic()
    cv2.setNumThreads(4)
    source, output = args.source.resolve(), args.output.resolve()
    if (output/'episodes').resolve() == source:
        raise ValueError('The visual ablation must use a separate output; refusing to overwrite source episodes')
    paths = sorted(source.glob('episode_*.npz'))
    if args.episode:
        requested = set(args.episode)
        paths = [p for p in paths if p.stem in requested]
        assert {p.stem for p in paths} == requested
    assert paths
    if args.limit_episodes:
        paths = paths[:args.limit_episodes]
    output.mkdir(parents=True, exist_ok=True)
    destination = output/'episodes'
    destination.mkdir(exist_ok=True)
    visual = output/'comparisons'
    visual.mkdir(exist_ok=True)
    diagnostics_dir = output/'diagnostics'
    diagnostics_dir.mkdir(exist_ok=True)
    report = dict(schema_version=1, status='running', started_utc=now(),
        identifier=IDENTIFIER, source_root=str(source), output_root=str(output),
        depth_arrays_deserialized=False, depth_arrays_written=False,
        target_version='nn_v5', state_labels_bitwise_unchanged=True,
        policy_ablation='HumanEgo-style arm removal + virtual gripper; ACT RGB/state10; no object ICT',
        current_state_semantics='existing same-frame causal EGO estimated flange proxy; not robot feedback',
        future_labels='unchanged nn_v5 offline-stereo + 100ms smoothed flange labels',
        no_future_pose_in_render=True, no_model_training_or_robot_commands=True,
        limitations=[
            'Only the released visual preprocessing idea is adapted; object-centric ICT and flow matching are not implemented.',
            'LaMa cannot recover an object hidden by the hand reliably and can alter its appearance inside the mask.',
            'DINO/SAM2 segmentation can leave embodiment pixels or include adjacent objects; inspect comparison videos.',
            'Deployment must also remove the real robot arm and render this same virtual gripper from synchronized current robot feedback.',
            'Current-state and target-estimator distribution differences from the original preparation remain unchanged.'
        ], episodes=[], source_manifest=source_manifest())
    source_code_manifest_sha = hashlib.sha256(json.dumps(report['source_manifest'], sort_keys=True).encode()).hexdigest()
    report['source_code_manifest_sha256'] = source_code_manifest_sha
    write_json(output/'preparation_report.json', report)
    engine = CleanImageEngine.from_default(device=args.device)
    contract = get_contract(engine)
    report['runtime_contract'] = contract
    write_json(output/'runtime_contract.json', contract)
    write_json(output/'source_manifest.json', report['source_manifest'])
    split_source = source.parent.parent/'split.json'
    if split_source.is_file():
        split = json.loads(split_source.read_text())
        assert set(sum([split[k] for k in ('train', 'validation', 'test')], [])) == {p.stem for p in source.glob('episode_*.npz')}
        shutil.copyfile(split_source, output/'split.json')
        report['split_source'] = str(split_source)
        report['split_sha256'] = sha(split_source)
    for index, path in enumerate(paths):
        episode_started = time.monotonic()
        target = destination/path.name
        diag_path = diagnostics_dir/(path.stem+'.json')
        input_hash = sha(path)
        original, metadata = read_episode(path)
        n = len(original['rgb'])
        if args.resume and target.is_file() and diag_path.is_file():
            saved, saved_meta = read_episode(target)
            diag = json.loads(diag_path.read_text())
            if (saved_meta.get('visual_preprocessing', {}).get('id') == IDENTIFIER
                and saved_meta['visual_preprocessing']['runtime_contract'] == contract
                and saved_meta['visual_preprocessing'].get('source_code_manifest_sha256') == source_code_manifest_sha
                and diag['source_sha256'] == input_hash
                and diag['output_sha256'] == sha(target)
                and diag.get('status') == 'passed'):
                verify_unchanged(original, saved)
                report['episodes'].append(diag['summary'])
                write_json(output/'preparation_report.json', report)
                print(f'[{index+1}/{len(paths)}] reused verified {path.stem}', flush=True)
                continue
        rendered_all = np.empty_like(original['rgb'])
        mask_all = np.empty(original['rgb'].shape[:3], np.uint8)
        protected_all = np.zeros_like(mask_all)
        frame_diagnostics = []
        sample_rows = sorted({0, n//4, n//2, 3*n//4, n-1})
        transitions = np.flatnonzero(np.diff(original['state_action10'][:, 9]) != 0) + 1
        sample_rows = sorted(set(sample_rows + transitions.tolist()))
        writer = cv2.VideoWriter(str(visual/(path.stem+'.mp4')), cv2.VideoWriter_fourcc(*'mp4v'),
                                15., (original['rgb'].shape[2]*2, original['rgb'].shape[1]*2))
        if not writer.isOpened():
            raise RuntimeError('Could not create comparison video')
        repeat_checked = False
        try:
            for frame in range(n):
                call = dict(rgb=original['rgb'][frame], current_state10=original['state_action10'][frame],
                            camera_matrix=original['camera_matrix'], T_base_zed=original['T_base_zed'],
                            T_flange_pinch_open=original['T_flange_pinch_open'], domain='human')
                result = engine.process(**call)
                clean = np.asarray(result['cleaned_rgb'])
                rendered = np.asarray(result['rendered_rgb'])
                mask = np.asarray(result['mask'])
                assert clean.shape == rendered.shape == original['rgb'][frame].shape
                assert clean.dtype == rendered.dtype == np.uint8
                assert mask.shape == original['rgb'][frame].shape[:2]
                assert np.isin(mask, [0, 1, 255]).all()
                assert np.array_equal(clean[mask == 0], original['rgb'][frame][mask == 0])
                protected = np.asarray(result['protected_object_mask'])
                assert protected.shape == mask.shape and np.isin(protected, [0,1,255]).all()
                assert np.array_equal(clean[protected > 0], original['rgb'][frame][protected > 0])
                assert not ((mask > 0) & (protected > 0)).any()
                if args.check_determinism and not repeat_checked:
                    second = engine.process(**call)
                    # GPU kernels can round LaMa output by 1 LSB; record exact bound.
                    delta = np.abs(second['rendered_rgb'].astype(int)-rendered.astype(int))
                    assert int(delta.max()) <= 1, int(delta.max())
                    assert np.array_equal(second['mask'], mask)
                    report['determinism_check'] = dict(episode=path.stem, frame=frame,
                        mask_exact=True, maximum_rgb_rounding_difference=int(delta.max()))
                    repeat_checked = True
                rendered_all[frame] = rendered
                mask_all[frame] = (mask > 0).astype(np.uint8)*255
                protected_all[frame] = (protected > 0).astype(np.uint8)*255
                diag = dict(frame_row=frame, frame_index=int(original['frame_index'][frame]),
                    time_s=float(original['time_s'][frame]), mask_fraction=float((mask>0).mean()),
                    changed_rgb_fraction=float(np.any(rendered != original['rgb'][frame], axis=-1).mean()),
                    protected_object_fraction=float((protected > 0).mean()),
                    protected_object_pixels_exactly_unchanged=True,
                    current_state_valid=bool(original['state_valid'][frame]),
                    engine=result['diagnostics'])
                json.dumps(diag, allow_nan=False)
                frame_diagnostics.append(diag)
                image = comparison(original['rgb'][frame], clean, rendered, mask,
                                   int(original['frame_index'][frame]), original['state_action10'][frame,9])
                writer.write(cv2.cvtColor(image, cv2.COLOR_RGB2BGR))
                if frame in sample_rows:
                    frame_dir = visual/path.stem
                    frame_dir.mkdir(exist_ok=True)
                    cv2.imwrite(str(frame_dir/f'{frame:06d}.png'), cv2.cvtColor(image, cv2.COLOR_RGB2BGR))
                if frame % 30 == 0:
                    write_json(output/'progress.json', dict(status='running', episode=path.stem,
                        episode_number=index+1, episodes_total=len(paths), frame_row=frame,
                        episode_frames=n, elapsed_s=round(time.monotonic()-started, 2), updated_utc=now()))
                    print(f'[{index+1}/{len(paths)}] {path.stem} frame {frame}/{n}', flush=True)
        finally:
            writer.release()
        metadata['visual_preprocessing'] = dict(id=IDENTIFIER, runtime_contract=contract,
            source_prepared_episode=str(path), source_prepared_sha256=input_hash,
            source_code_manifest_sha256=source_code_manifest_sha,
            source_rgb_sha256=array_sha(original['rgb']), render_uses='same-frame state_action10 only',
            render_uses_future_target=False, target_state_labels_modified=False,
            depth_deserialized=False, original_rgb_hw=list(original['rgb'].shape[1:3]),
            embodiment_training_domain='human', embodiment_deployment_domain='robot',
            object_ICT_included=False, full_HumanEgo_policy_reproduction=False)
        metadata['rgb_policy'] = dict(order='RGB', field='rgb', dtype='uint8',
            processing='DINO+SAM2 arm removal, LaMa inpainting, shared current-state virtual gripper')
        metadata['depth_optional_input'] = False
        metadata['depth_policy'] = dict(field=None, included_in_this_version=False,
                                       arrays_deserialized=False)
        metadata['depth_arrays_deserialized'] = False
        # Metadata is documentary; the action/state/validity payloads are untouched.
        prepared = {k: v for k,v in original.items() if k not in ('rgb','metadata_json')}
        prepared.update(rgb=rendered_all, arm_removal_mask=mask_all,
                        protected_object_mask=protected_all,
                        metadata_json=np.array(json.dumps(metadata, ensure_ascii=False)))
        temporary = target.with_suffix('.npz.tmp')
        with temporary.open('wb') as stream:
            np.savez_compressed(stream, **prepared)
        temporary.replace(target)
        with np.load(target, allow_pickle=False) as saved:
            assert 'depth' not in saved.files
            verify_unchanged(original, saved)
            np.testing.assert_array_equal(saved['rgb'], rendered_all)
            np.testing.assert_array_equal(saved['arm_removal_mask'], mask_all)
            np.testing.assert_array_equal(saved['protected_object_mask'], protected_all)
        capture = cv2.VideoCapture(str(visual/(path.stem+'.mp4')))
        video_frames = 0
        while capture.read()[0]:
            video_frames += 1
        capture.release()
        assert video_frames == n
        fractions = np.array([r['mask_fraction'] for r in frame_diagnostics])
        summary = dict(episode=path.stem, frames=n, prepared_path=str(target),
            source_sha256=input_hash, output_sha256=sha(target),
            source_rgb_sha256=array_sha(original['rgb']), output_rgb_sha256=array_sha(rendered_all),
            preserved_payload_sha256={k:array_sha(original[k]) for k in UNCHANGED_FIELDS},
            mask_fraction_mean=float(fractions.mean()), mask_fraction_min=float(fractions.min()),
            mask_fraction_max=float(fractions.max()), no_mask_frame_rows=np.flatnonzero(fractions==0).tolist(),
            large_mask_frame_rows=np.flatnonzero(fractions>.45).tolist(),
            object_protection_missing_frame_rows=[r['frame_row'] for r in frame_diagnostics
                if r['engine'].get('object_preservation', {}).get('box_count', 0) == 0],
            virtual_gripper_not_rendered_frame_rows=[r['frame_row'] for r in frame_diagnostics
                if r['current_state_valid'] and not r['engine'].get('gripper_rendered', False)],
            protected_object_pixels_all_frames_exactly_unchanged=True,
            protected_object_fraction_mean=float((protected_all>0).mean()),
            comparison_video=str(visual/(path.stem+'.mp4')), comparison_video_frames=video_frames,
            comparison_png_rows=sample_rows, elapsed_s=round(time.monotonic()-episode_started, 3),
            all_labels_current_state_timestamps_validity_bitwise_equal=True,
            depth_arrays_deserialized=False)
        diag = dict(status='passed', source_sha256=input_hash, output_sha256=summary['output_sha256'],
                    summary=summary, frames=frame_diagnostics)
        write_json(diag_path, diag)
        report['episodes'].append(summary)
        write_json(output/'preparation_report.json', report)
        print(f'[{index+1}/{len(paths)}] completed {path.stem}: {n} frames, mask={fractions.mean():.3f}', flush=True)
    assert source_manifest() == report['source_manifest'], 'Preprocessing source changed during generation; rerun using frozen code'
    report.update(status='passed', completed_utc=now(), episodes_count=len(report['episodes']),
        frames_total=sum(r['frames'] for r in report['episodes']),
        elapsed_s=round(time.monotonic()-started, 2),
        all_labels_current_state_timestamps_validity_bitwise_equal=True,
        source_manifest=source_manifest())
    report['visual_qa_warnings'] = dict(
        mask_absent_frames=sum(len(r['no_mask_frame_rows']) for r in report['episodes']),
        mask_above_45_percent_frames=sum(len(r['large_mask_frame_rows']) for r in report['episodes']),
        object_protection_missing_frames=sum(len(r['object_protection_missing_frame_rows']) for r in report['episodes']),
        valid_current_state_but_virtual_gripper_not_in_image_frames=sum(len(r['virtual_gripper_not_rendered_frame_rows']) for r in report['episodes']),
        warning_policy='Warnings require visual inspection; mechanical contract QA does not certify segmentation quality.')
    write_json(output/'source_manifest.json', report['source_manifest'])
    write_json(output/'preparation_report.json', report)
    write_json(output/'contract_qa.json', dict(status='passed', created_utc=now(),
        identifier=IDENTIFIER, episodes_count=report['episodes_count'], frames_total=report['frames_total'],
        all_episode_payloads_bitwise_verified=True, all_rgb_arrays_saved_and_reread_exact=True,
        all_comparison_videos_fully_decoded=True, labels_and_state_never_modified=True,
        future_labels_never_passed_to_visual_engine=True, depth_arrays_deserialized=False,
        protected_object_pixels_all_frames_exactly_unchanged=True,
        visual_qa_warnings=report['visual_qa_warnings'],
        runtime_contract=contract, source_manifest=report['source_manifest']))
    write_json(output/'progress.json', dict(status='complete', completed_utc=now(),
        episodes_count=report['episodes_count'], frames_total=report['frames_total']))
    print(json.dumps({k:report[k] for k in ['status','episodes_count','frames_total','elapsed_s']}), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, default=REPO/'our_data/policy_data/act_training/prepared_act/episodes')
    parser.add_argument('--output', type=Path, default=REPO/'our_data/policy_data/act_training/prepared_humanego_object_rgb')
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--check-determinism', action='store_true')
    parser.add_argument('--episode', action='append')
    parser.add_argument('--limit-episodes', type=int)
    args = parser.parse_args()
    if args.device.startswith('cuda'):
        # ORT resolves CUDA shared libraries at process startup; reuse the
        # project's existing isolated runtime bootstrap before model imports.
        sys.path.insert(0, str(REPO/'preours'))
        from post_process import prepare_cuda_runtime
        prepare_cuda_runtime()
    try:
        run(args)
    except Exception as error:
        write_json(args.output/'progress.json', dict(status='failed', updated_utc=now(),
                                                   error=f'{type(error).__name__}: {error}'))
        report_path = args.output/'preparation_report.json'
        if report_path.is_file():
            report = json.loads(report_path.read_text())
            report.update(status='failed', error=f'{type(error).__name__}: {error}', failed_utc=now())
            write_json(report_path, report)
        raise


if __name__ == '__main__':
    main()
