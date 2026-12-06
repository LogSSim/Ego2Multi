#!/usr/bin/env python3
"""Plot ACT training and held-out demonstration predictions, without RGB reads.

Evaluation curves compare estimates to a processed human-demonstration proxy;
they are not robot execution measurements or physical ground truth.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

WORKSPACE = Path(__file__).resolve().parents[1]
COLORS = dict(prediction='#1874bd', label='#202832', hold='#c37627')


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save_figure(figure, base):
    figure.savefig(base.with_suffix('.png'), dpi=170, bbox_inches='tight')
    figure.savefig(base.with_suffix('.pdf'), bbox_inches='tight')
    plt.close(figure)


def history_read(path):
    raw = path.read_text()
    rows = []
    for i, line in enumerate(raw.splitlines()):
        if not line.strip():
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            # A concurrently appended final line may not yet be fully flushed.
            if i == len(raw.splitlines()) - 1 and not raw.endswith('\n'):
                break
            raise
    if not rows:
        raise ValueError('No complete epoch records available')
    if [row['epoch'] for row in rows] != sorted(set(row['epoch'] for row in rows)):
        raise ValueError('Epoch records are duplicated or out of order')
    return rows


def training_plot(history, output, complete_metrics=None, input_modality='RGB-D'):
    plt.rcParams.update({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False})
    figure, axes = plt.subplots(2, 2, figsize=(12, 8))
    epochs = [row['epoch'] for row in history]
    axes[0, 0].plot(epochs, [row['train']['loss'] for row in history], color='#202832', label='Total training loss')
    for key, label in [('position', 'XYZ L1'), ('rotation', 'Rotation-6D L1'), ('grasp', 'Grasp L1'), ('kl', 'CVAE KL')]:
        axes[0, 0].plot(epochs, [max(row['train'][key], 1e-8) for row in history], alpha=.7, linewidth=1, label=label)
    axes[0, 0].set(xlabel='Epoch', ylabel='Loss (normalized action units)', yscale='log', title='Training objective and components')
    axes[0, 0].legend(fontsize=8)
    validation = [row for row in history if 'validation' in row]
    if validation:
        x = [row['epoch'] for row in validation]
        for ax, field, ylabel, title in [
                (axes[0, 1], 'position_mm_mean', 'Mean position error (mm)', 'Held-out validation: future XYZ'),
                (axes[1, 0], 'rotation_deg_mean', 'Mean SO(3) error (deg)', 'Held-out validation: future orientation')]:
            ax.plot(x, [row['validation']['all'][field] for row in validation], label='ACT', color=COLORS['prediction'])
            ax.plot(x, [row['hold_current']['all'][field] for row in validation], label='Hold-current baseline',
                    color=COLORS['hold'], linestyle='--')
            ax.set(xlabel='Epoch', ylabel=ylabel, title=title)
            ax.legend(fontsize=8)
        axes[1, 1].plot(x, [row['validation']['all']['grasp']['f1'] for row in validation],
                        color=COLORS['prediction'], label='ACT')
        axes[1, 1].plot(x, [row['hold_current']['all']['grasp']['f1'] for row in validation],
                        color=COLORS['hold'], linestyle='--', label='Hold-current baseline')
        axes[1, 1].set(xlabel='Epoch', ylabel='Grasp F1', ylim=(0, 1.03), title='Held-out validation: binary grasp')
        axes[1, 1].legend(fontsize=8)
        best_epoch = (complete_metrics['best_epoch'] if complete_metrics else
                      min(validation, key=lambda row: row['selection_score'])['epoch'])
        for ax in axes.flat:
            ax.axvline(best_epoch, color='#558756', alpha=.55, linestyle=':', linewidth=1)
    else:
        best_epoch = None
    for ax in axes.flat:
        ax.grid(alpha=.2)
    ending = 'complete' if complete_metrics else f'in progress: {epochs[-1]} epochs'
    figure.suptitle(f'ACT {input_modality} training ({ending}) | 15 Hz, horizon 8', fontsize=14)
    figure.text(.5, .012, 'Held-out demonstration proxy labels; these curves do not measure robot rollouts.',
                ha='center', fontsize=10, color='#5a6066')
    figure.tight_layout(rect=[0, .035, 1, .96])
    save_figure(figure, output / 'training_curves')
    return dict(epochs_plotted=epochs[-1], validation_epochs=len(validation), best_epoch=best_epoch)


def sample_lookup(dataset, config):
    samples = []
    horizon, stride = config['horizon'], config['sample_stride']
    for entry in dataset['test']['segments']:
        before = len(samples)
        for start, end in entry['segments']:
            samples.extend((entry['episode'], frame) for frame in range(start, max(start, end - horizon), stride))
        if len(samples) - before != entry['windows']:
            raise ValueError(f'{entry["episode"]}: saved segment/window count disagreement')
    if len(samples) != dataset['test']['windows']:
        raise ValueError('Test sample inventory does not match dataset.json')
    return samples


def rotations(actions):
    columns = np.asarray(actions[..., 3:9], np.float64).reshape(-1, 3, 2)
    b1 = columns[..., 0]
    b1 = b1 / np.maximum(np.linalg.norm(b1, axis=-1, keepdims=True), 1e-8)
    a2 = columns[..., 1] - np.sum(b1 * columns[..., 1], axis=-1, keepdims=True) * b1
    b2 = a2 / np.maximum(np.linalg.norm(a2, axis=-1, keepdims=True), 1e-8)
    return np.stack((b1, b2, np.cross(b1, b2)), axis=-1).reshape(*actions.shape[:-1], 3, 3)


def decoded_xyz(actions, stats):
    return actions[..., :3] * np.asarray(stats['pos_std']) + np.asarray(stats['pos_mean'])


def rotation_error(prediction, label):
    relative = np.swapaxes(rotations(prediction), -1, -2) @ rotations(label)
    cosine = np.clip((np.trace(relative, axis1=-2, axis2=-1) - 1) / 2, -1, 1)
    return np.degrees(np.arccos(cosine))


def first_episode_plot(run, output, config, dataset, stats):
    lookup = sample_lookup(dataset, config)
    with np.load(run / 'test_predictions.npz', allow_pickle=False) as archive:
        prediction, label, hold = archive['pred'], archive['target'], archive['hold']
        indices = archive['sample_index']
    expected_shape = (len(lookup), config['horizon'], 10)
    if prediction.shape != expected_shape or label.shape != expected_shape or hold.shape != expected_shape:
        raise ValueError(f'Unexpected prediction shapes; expected {expected_shape}')
    if indices.dtype.kind not in 'iu' or sorted(indices.tolist()) != list(range(len(lookup))):
        raise ValueError('Test sample_index must uniquely cover the saved full test dataset')
    first_episode = dataset['test']['segments'][0]['episode']
    selected = np.asarray([i for i, index in enumerate(indices) if lookup[int(index)][0] == first_episode], int)
    selected = selected[np.argsort([lookup[int(indices[i])][1] for i in selected])]
    current_rows = np.asarray([lookup[int(indices[i])][1] for i in selected], int)
    target_rows = current_rows + 1
    # NPZ member reads below load only small timing/pose arrays, never RGB/depth.
    episode_path = Path(config['source']) / (first_episode + '.npz')
    with np.load(episode_path, allow_pickle=False) as archive:
        times, frame_index = archive['time_s'], archive['frame_index']
        source_target = archive['target_action10'][target_rows]
    pred, truth, baseline = prediction[selected, 0], label[selected, 0], hold[selected, 0]
    pxyz, txyz, hxyz = (decoded_xyz(value, stats) for value in (pred, truth, baseline))
    np.testing.assert_allclose(txyz, source_target[:, :3], atol=1e-7, rtol=0,
                               err_msg='t+1 XYZ labels disagree with the prepared source')
    np.testing.assert_allclose(truth[:, 3:], source_target[:, 3:], atol=1e-7, rtol=0,
                               err_msg='t+1 rotation/grasp labels disagree with the prepared source')
    time_axis = times[target_rows]
    pred_angle, hold_angle = rotation_error(pred, truth), rotation_error(baseline, truth)
    pred_grasp = (pred[:, -1] >= .5).astype(np.int8)
    label_grasp = truth[:, -1].astype(np.int8)
    hold_grasp = (baseline[:, -1] >= .5).astype(np.int8)
    position_error = np.linalg.norm(pxyz - txyz, axis=-1) * 1000
    baseline_error = np.linalg.norm(hxyz - txyz, axis=-1) * 1000
    figure, axes = plt.subplots(5, 1, figsize=(13, 12), sharex=True)
    for axis in range(3):
        ax = axes[axis]
        variant = config.get('dataset_variant', 'V6')
        ax.plot(time_axis, txyz[:, axis], color=COLORS['label'], label=f'{variant} smoothed flange label', linewidth=1.8)
        ax.plot(time_axis, pxyz[:, axis], color=COLORS['prediction'], label='ACT next-frame prediction', linewidth=1.3)
        ax.plot(time_axis, hxyz[:, axis], color=COLORS['hold'], label='Hold current observed state',
                linestyle='--', alpha=.7, linewidth=1)
        ax.set_ylabel('XYZ'[axis] + ' in robot base (m)')
    axes[0].legend(loc='best', ncol=3, fontsize=9)
    axes[3].plot(time_axis, pred_angle, color=COLORS['prediction'], label='ACT vs label')
    axes[3].plot(time_axis, hold_angle, color=COLORS['hold'], linestyle='--', label='Hold-current vs label', alpha=.7)
    axes[3].set_ylabel('SO(3) error (deg)')
    axes[3].legend(loc='best', fontsize=9)
    axes[4].step(time_axis, label_grasp, where='mid', color=COLORS['label'], label='Label binary grasp', linewidth=2)
    axes[4].step(time_axis, pred_grasp, where='mid', color=COLORS['prediction'],
                 label='ACT binary grasp (score >= 0.5)', linestyle='--', linewidth=1.4)
    axes[4].plot(time_axis, np.clip(pred[:, -1], 0, 1), color=COLORS['prediction'], alpha=.3,
                 label='ACT grasp score (clipped display)', linewidth=1)
    axes[4].set(ylabel='Grasp (0=open, 1=closed)', yticks=[0, 1], ylim=(-.1, 1.1),
                xlabel='Target-frame time from original ZED timestamps (s)')
    axes[4].legend(loc='best', fontsize=9)
    for ax in axes:
        ax.grid(alpha=.2)
    figure.suptitle('Held-out next-frame ACT predictions: ' + first_episode + '\n'
                   'Causal observed state at t; predicted/label pose at t+1; robot-base flange reference', fontsize=12)
    figure.text(.5, .012, 'Demonstration proxy labels, not physical ground truth. Offline replay, not robot rollout.',
                ha='center', color='#5a6066', fontsize=10)
    figure.tight_layout(rect=[0, .035, 1, .95])
    save_figure(figure, output / 'first_test_episode_next_frame')
    headers = ['current_row', 'target_row', 'target_frame_index', 'target_time_s',
               'pred_x_m', 'pred_y_m', 'pred_z_m', 'label_x_m', 'label_y_m', 'label_z_m',
               'hold_x_m', 'hold_y_m', 'hold_z_m', 'pred_position_error_mm', 'hold_position_error_mm',
               'pred_rotation_error_deg', 'hold_rotation_error_deg', 'pred_grasp_score',
               'pred_grasp_binary', 'label_grasp_binary', 'hold_grasp_binary']
    with (output / 'first_test_episode_next_frame.csv').open('w', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(headers)
        for i in range(len(selected)):
            writer.writerow([current_rows[i], target_rows[i], frame_index[target_rows[i]], time_axis[i],
                             *pxyz[i], *txyz[i], *hxyz[i], position_error[i], baseline_error[i],
                             pred_angle[i], hold_angle[i], pred[i, -1], pred_grasp[i], label_grasp[i], hold_grasp[i]])
    def f1(predicted, actual):
        p, t = predicted.astype(bool), actual.astype(bool)
        tp, fp, fn = int((p & t).sum()), int((p & ~t).sum()), int((~p & t).sum())
        return float(2 * tp / max(2 * tp + fp + fn, 1))
    return dict(episode=first_episode, windows=len(selected), plotted_horizon_index=0,
                target_index_rule='target_row=current_row+1',
                source_frame_indices=frame_index[target_rows].astype(int).tolist(),
                position_mm_mean=float(position_error.mean()),
                hold_position_mm_mean=float(baseline_error.mean()),
                rotation_deg_mean=float(pred_angle.mean()), hold_rotation_deg_mean=float(hold_angle.mean()),
                grasp_f1=f1(pred_grasp, label_grasp), hold_grasp_f1=f1(hold_grasp, label_grasp),
                t_plus_one_source_alignment_verified=True, rgb_depth_members_read=False)


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument('--run', type=Path, default=WORKSPACE / 'our_data/robot_act_20261014/act_v6_rgbd_local_200')
    parser.add_argument('--output', type=Path, help='Defaults to RUN/plots')
    parser.add_argument('--training-only', action='store_true')
    parser.add_argument('--require-complete', action='store_true')
    args = parser.parse_args()
    run = args.run.resolve()
    output = (args.output or run / 'plots').resolve()
    output.mkdir(parents=True, exist_ok=True)
    history = history_read(run / 'epochs.jsonl')
    ready = (run / 'metrics.json').is_file() and (run / 'test_predictions.npz').is_file()
    if args.require_complete and (not ready or args.training_only):
        raise RuntimeError('Completed metrics and test_predictions are required')
    complete = json.loads((run / 'metrics.json').read_text()) if ready and not args.training_only else None
    config = json.loads((run / 'config.json').read_text())
    input_modality = 'RGB-D' if config.get('use_depth', False) else 'RGB'
    report = dict(status='complete' if complete else 'training_curves_only', run=str(run),
                  evaluation='Held-out demonstration proxy; not robot rollout or physical ground truth',
                  training=training_plot(history, output, complete, input_modality), input_sha256={})
    if complete:
        config = json.loads((run / 'config.json').read_text())
        dataset = json.loads((run / 'dataset.json').read_text())
        stats = json.loads((run / 'normalization.json').read_text())
        report['first_test_episode'] = first_episode_plot(run, output, config, dataset, stats)
        report['aggregate_test_metrics'] = complete['test']
        report['aggregate_hold_current_test'] = complete['hold_current_test']
        for filename in ('metrics.json', 'test_predictions.npz', 'dataset.json', 'normalization.json', 'config.json'):
            report['input_sha256'][filename] = sha(run / filename)
    # epochs may continue to append during an intermediate plot, so record
    # plotted epoch count instead of implying this digest is a stable run hash.
    (output / 'plot_summary.json').write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
    print(json.dumps(dict(status=report['status'], output=str(output),
                          epochs=report['training']['epochs_plotted'],
                          first_test_episode=report.get('first_test_episode')), ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
