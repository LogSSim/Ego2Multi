#!/usr/bin/env python3
"""Prepare HumanEgo-clean RGB ACT episodes from marker-frame actions.

The reviewed marker trajectory is the label source.  RGB is cleaned once per
episode with the HumanEgo DINO/SAM2/LaMa adapter, using only the causal
same-frame baseline action to render the virtual gripper.  The resulting RGB
and current state are shared by the baseline and pick/place target variants;
only future action labels differ.  The failed no-grasp-cycle episode is
explicitly excluded rather than filled with invented smoothing.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
H, W = 180, 320


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def write_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2,
                              allow_nan=False) + '\n')
    tmp.replace(path)


def load_npz(path: Path) -> dict:
    with np.load(path, allow_pickle=False) as a:
        return {k: a[k].copy() for k in a.files}


def episode_paths(processed: Path, name: str) -> tuple[Path, Path, Path]:
    root = processed / 'episodes' / name
    baseline = root / 'baseline' / 'actions_marker_smoothed.npz'
    target = root / 'target_variants' / 'early_reference' / 'optimized' / 'actions_marker_optimized.npz'
    # The baseline optimized result is present for every eligible episode;
    # retain this check so an interrupted batch cannot enter training.
    return root, baseline, target


def prepare_one(name: str, processed: Path, raw_root: Path, output: Path, engine, contract: dict,
                overwrite: bool = False) -> dict:
    root, baseline_path, target_path = episode_paths(processed, name)
    if not baseline_path.is_file() or not target_path.is_file():
        raise FileNotFoundError(f'{name}: missing baseline or early_reference optimized action')
    base = load_npz(baseline_path)
    opt = load_npz(target_path)
    raw_path = root / 'baseline' / 'actions_marker_raw.npz'
    raw = load_npz(raw_path)
    frame_index = np.asarray(base['frame_index'])
    for key in ('frame_index', 'time_s', 'action_valid', 'grasp_state'):
        if not np.array_equal(base[key], opt[key]):
            raise ValueError(f'{name}: variant frame/grasp identity differs for {key}')
    for key in ('frame_index', 'time_s', 'grasp_state', 'grasp_valid'):
        if not np.array_equal(base[key], raw[key]):
            raise ValueError(f'{name}: raw/smoothed frame or gripper identity differs for {key}')
    n = len(frame_index)
    converted = root / 'converted' / name
    records_path = converted / 'frames.jsonl'
    if records_path.is_file():
        records = [json.loads(s) for s in records_path.read_text().splitlines() if s.strip()]
        if len(records) != n:
            raise ValueError(f'{name}: action/frame count mismatch ({n} vs {len(records)})')
        video = None
    else:
        # Remote deployment stores the original capture as MP4 beside HDF5;
        # use the synchronized head-left stream when converted frame NPZs are
        # not copied to the GPU host.
        video = raw_root / name / 'head_left_rgb.mp4'
        if not video.is_file():
            raise FileNotFoundError(f'{name}: missing converted frames and head_left_rgb.mp4')
        records = [{} for _ in range(n)]
    geometry = load_npz(root / 'geometry' / 'geometry.npz')
    if not np.array_equal(geometry['frame_index'], frame_index):
        raise ValueError(f'{name}: geometry frame indices differ')
    k = np.asarray(geometry['K_head'], np.float64)
    k_small = np.diag([W / 1280., H / 720., 1.]) @ k
    identity = np.eye(4, dtype=np.float64)
    # Both policies see the same raw same-frame state and cleaned RGB. The
    # smoothed targets are offline/future-aware and must not be observations.
    state = np.asarray(raw['action'], np.float32)
    target_base = np.asarray(base['action'], np.float32)
    target_opt = np.asarray(opt['action'], np.float32)
    valid = (np.asarray(raw['action_valid'], bool) &
             np.asarray(base['action_valid'], bool) &
             np.asarray(opt['action_valid'], bool) &
             np.isfinite(state).all(axis=1) & np.isfinite(target_opt).all(axis=1))
    out_dirs = {
        'baseline': output / 'baseline' / 'episodes',
        'pickplace': output / 'pickplace' / 'episodes',
    }
    targets = {'baseline': target_base, 'pickplace': target_opt}
    clean = np.empty((n, H, W, 3), np.uint8)
    masks = np.empty((n, H, W), np.uint8)
    protected = np.empty((n, H, W), np.uint8)
    diagnostics = []
    capture = cv2.VideoCapture(str(video)) if video is not None else None
    for i, row in enumerate(records):
        if video is None:
            frame = load_npz(converted / row['file'])
            rgb = np.asarray(frame['head_left_rgb'])
        else:
            ok, rgb = capture.read()
            if not ok:
                raise ValueError(f'{name}: head_left_rgb.mp4 ended at frame {i}/{n}')
            # OpenCV decodes BGR; HumanEgo's public API is RGB.
            rgb = cv2.cvtColor(rgb, cv2.COLOR_BGR2RGB)
        if rgb.shape != (720, 1280, 3) or rgb.dtype != np.uint8:
            raise ValueError(f'{name}/{i}: unexpected head RGB shape/dtype')
        resized = cv2.resize(rgb, (W, H), interpolation=cv2.INTER_AREA)
        # T_marker_head maps head-camera coordinates into marker coordinates.
        # The renderer expects T_base_zed and computes inv(T_base_zed) @ pose,
        # therefore base=marker and T_marker_head give T_head_grasp exactly.
        if not bool(geometry['head_marker_valid'][i]) or not valid[i]:
            # Keep the frame aligned and leave the virtual overlay absent when
            # marker/action geometry is invalid; the training mask excludes it.
            clean[i], masks[i], protected[i] = resized, 0, 0
            diagnostics.append(dict(frame=i, frame_index=int(frame_index[i]), valid=False,
                                    skipped='marker_or_action_invalid'))
            continue
        t_marker_head = np.linalg.inv(np.asarray(geometry['T_head_marker'][i], np.float64))
        result = engine.process(resized, state[i], k_small, t_marker_head, identity,
                                domain='human')
        clean[i] = result['rendered_rgb']
        masks[i] = (np.asarray(result['mask']) > 0).astype(np.uint8) * 255
        protected[i] = (np.asarray(result['protected_object_mask']) > 0).astype(np.uint8) * 255
        diagnostics.append(dict(frame=i, frame_index=int(frame_index[i]), valid=True,
                                mask_fraction=float((masks[i] > 0).mean()),
                                protected_fraction=float((protected[i] > 0).mean()),
                                engine=result['diagnostics']))
    if capture is not None:
        capture.release()
    metadata_common = dict(
        schema_version=1, target_version='nn_v5', current_state_causal=True,
        current_state_source='baseline_marker_raw_action_same_frame; upstream nn_v5 fit may be temporally regularized',
        coordinate_frame='desk_marker', action_encoding='absolute_marker_grasp',
        input_reference_frame='desk_marker', output_reference_frame='desk_marker',
        marker_actions_are_not_robot_base=True, uses_depth=False,
        visual_preprocessing=dict(
            id=contract['id'], runtime_contract=contract,
            render_uses_future_target=False, target_state_labels_modified=False,
            depth_deserialized=False, visual_domain='human',
            shared_clean_rgb_for_label_ablation=True),
        source_processed_episode=str(root), source_baseline_sha256=sha(baseline_path),
        source_optimized_sha256=sha(target_path), generated_utc=datetime.now(timezone.utc).isoformat())
    reports = []
    for variant, directory in out_dirs.items():
        destination = directory / f'{name}.npz'
        if destination.exists() and not overwrite:
            reports.append(dict(variant=variant, episode=name, path=str(destination), reused=True))
            continue
        directory.mkdir(parents=True, exist_ok=True)
        meta = dict(metadata_common, target_variant=variant,
                    target_source='actions_marker_smoothed.npz' if variant == 'baseline'
                    else 'target_variants/early_reference/optimized/actions_marker_optimized.npz')
        np.savez_compressed(destination, rgb=clean, state_action10=state,
                            target_action10=targets[variant], frame_index=frame_index,
                            time_s=base['time_s'], valid=valid,
                            arm_removal_mask=masks, protected_object_mask=protected,
                            metadata_json=np.asarray(json.dumps(meta, ensure_ascii=False,
                                                               allow_nan=False)))
        reports.append(dict(variant=variant, episode=name, path=str(destination),
                            frames=n, valid_frames=int(valid.sum()),
                            output_sha256=sha(destination)))
    diag_path = output / 'diagnostics' / f'{name}.json'
    write_json(diag_path, dict(status='passed', episode=name, frames=n,
                               valid_frames=int(valid.sum()), diagnostics=diagnostics,
                               source_baseline_sha256=sha(baseline_path),
                               source_optimized_sha256=sha(target_path)))
    return dict(episode=name, frames=n, valid_frames=int(valid.sum()), reports=reports,
                diagnostics=str(diag_path))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--processed-root', type=Path,
                    default=ROOT/'our_data/grasp_lemon_20261106/processed_v2')
    ap.add_argument('--raw-root', type=Path,
                    default=ROOT/'our_data/policy_data/grasp_lemon')
    ap.add_argument('--output', type=Path,
                    default=ROOT/'our_data/policy_data/act_training/grasp_lemon_marker_humanego')
    ap.add_argument('--device', default='cuda:0')
    ap.add_argument('--visual-root', type=Path, default=None,
                    help='HumanEgo visual source snapshot containing preprocess/EmbodimentCleanRGB.py')
    ap.add_argument('--cache-dir', type=Path, default=None,
                    help='HumanEgo preours/post_cache/hub model cache')
    ap.add_argument('--episode', action='append', default=[])
    ap.add_argument('--overwrite', action='store_true')
    args = ap.parse_args()
    processed, raw_root, output = args.processed_root.resolve(), args.raw_root.resolve(), args.output.resolve()
    # Configure the known CUDA/ORT runtime before importing the clean engine.
    if str(args.device).startswith('cuda'):
        sys.path.insert(0, str(ROOT/'preours'))
        try:
            from post_process import prepare_cuda_runtime
        except ModuleNotFoundError:
            # The deployment bundle exports CUDA/ORT libraries through its
            # runtime_setup/env.sh and does not ship the training preours tree.
            prepare_cuda_runtime = None
        if prepare_cuda_runtime is not None:
            prepare_cuda_runtime()
    if args.visual_root:
        sys.path.insert(0, str(args.visual_root.resolve()))
    from preprocess.EmbodimentCleanRGB import CleanImageEngine
    engine_kwargs = {}
    if args.cache_dir:
        engine_kwargs['cache_dir'] = str(args.cache_dir.resolve())
    engine = CleanImageEngine.from_default(device=args.device, **engine_kwargs)
    contract = engine.runtime_contract()
    candidates = []
    for p in sorted((processed/'episodes').iterdir()):
        if not p.is_dir():
            continue
        # A batch entry may have completed conversion/hand fitting but lack a
        # valid open→closed→open phase.  Keep it out of the ACT set explicitly;
        # never invent labels for a failed marker stage.
        _, baseline_path, target_path = episode_paths(processed, p.name)
        if baseline_path.is_file() and target_path.is_file():
            candidates.append(p.name)
    names = args.episode or candidates
    names = sorted(set(names))
    missing = [name for name in names if not (processed/'episodes'/name).is_dir()]
    if missing:
        raise ValueError(f'unknown episodes: {missing}')
    output.mkdir(parents=True, exist_ok=True)
    write_json(output/'runtime_contract.json', contract)
    report = dict(status='running', variant_set=['baseline','pickplace'],
                  coordinate_frame='desk_marker', source_root=str(processed),
                  visual_preprocessing_id=contract['id'], episodes=[],
                  excluded_episode='episode_20261106_165140_098294_2ab905',
                  exclusion_reason='no complete open-closed-open cycle; marker stage refused smoothing')
    write_json(output/'preparation_report.partial.json', report)
    for i, name in enumerate(names, 1):
        result = prepare_one(name, processed, raw_root, output, engine, contract, args.overwrite)
        report['episodes'].append(result)
        report['completed'] = i
        write_json(output/'preparation_report.partial.json', report)
        print(json.dumps(dict(done=i, total=len(names), episode=name), ensure_ascii=False), flush=True)
    report.update(status='passed', episodes_count=len(report['episodes']),
                  frames_total=sum(x['frames'] for x in report['episodes']),
                  valid_frames_total=sum(x['valid_frames'] for x in report['episodes']),
                  completed_utc=datetime.now(timezone.utc).isoformat())
    write_json(output/'preparation_report.json', report)
    (output/'README.md').write_text(
        '# Marker HumanEgo RGB ACT inputs\n\n'
        'RGB is HumanEgo DINO/SAM2/LaMa cleaned with a causal same-frame marker action. '
        'The two variants share RGB/current state and differ only in future labels: '
        'baseline stage smoothing vs early_reference pick/place constrained smoothing.\n')
    print(json.dumps(dict(status='passed', episodes=len(names),
                          frames=report['frames_total'], output=str(output)), ensure_ascii=False))


if __name__ == '__main__':
    main()
