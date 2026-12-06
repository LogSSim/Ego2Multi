#!/usr/bin/env python3
"""Plot saved midpoint-depth comparisons without modifying predictions.

Open/closed strata use the pre-existing WiLoR binary labels only for diagnostic
grouping. Differences from baseline or palm surfaces are not accuracy errors.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.ticker import MaxNLocator
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
METHODS = ('baseline', 'center', 'patch')
COLORS = {'baseline': '#196cba', 'center': '#e09016', 'patch': '#ad2864'}
LABELS = {'baseline': 'Existing fusion', 'center': 'Midpoint: center pixel', 'patch': 'Midpoint: 7 x 7 median'}


def load(path):
    with np.load(path, allow_pickle=False) as z:
        return {key: z[key].copy() for key in z.files}


def stats(values):
    values = np.asarray(values)
    values = values[np.isfinite(values)]
    return dict(count=len(values), p05=float(np.percentile(values, 5)),
                median=float(np.median(values)), p95=float(np.percentile(values, 95)),
                minimum=float(values.min()), maximum=float(values.max())) if len(values) else dict(count=0)


def save(fig, path, dpi=180):
    fig.savefig(path.with_suffix('.png'), dpi=dpi, bbox_inches='tight', facecolor='white')
    fig.savefig(path.with_suffix('.pdf'), bbox_inches='tight', facecolor='white')
    plt.close(fig)


def summaries(episodes, input_root, data_root):
    reports, examples = [], []
    for number, ep in enumerate(episodes, 1):
        d = load(ep / 'midpoint_depth_comparison.npz')
        old = load(data_root / ep.name / 'wilor_robot_actions.npz')
        np.testing.assert_array_equal(d['frame_index'], old['frame_index'])
        np.testing.assert_array_equal(d['zed_image_timestamp_ns'], old['zed_image_timestamp_ns'])
        state = old['grasp_state']
        report = dict(episode=ep.name, frames=len(state),
                      comparison_sha256=hashlib.sha256((ep / 'midpoint_depth_comparison.npz').read_bytes()).hexdigest(),
                      binary_grouping_source='Original WiLoR grasp_state, 0=open/1=closed; not contact ground truth',
                      groups={}, invalid_patch_frames=d['frame_index'][~d['patch_valid']].tolist())
        projected = d['baseline_xyz_m'] @ d['camera_matrix'].T
        baseline_uv = projected[:, :2] / projected[:, 2:3]
        report['baseline_projection_difference_from_midpoint_px'] = stats(np.linalg.norm(baseline_uv-d['uv_midpoint_px'], axis=1))
        for group_name, mask in [('all', np.ones(len(state), bool)), ('open', state == 0), ('closed', state == 1)]:
            group = dict(total_frames=int(mask.sum()), methods={})
            for method in ('center', 'patch'):
                valid = mask & d[f'{method}_valid'] & d['baseline_valid']
                dz = d[f'{method}_xyz_m'][:, 2] - d['baseline_xyz_m'][:, 2]
                dpalm = d[f'{method}_xyz_m'][:, 2] - d['palm_reference_depth_m']
                xyz = np.linalg.norm(d[f'{method}_xyz_m'] - d['baseline_xyz_m'], axis=1)
                group['methods'][method] = dict(
                    valid_frames=int(valid.sum()), delta_baseline_z_mm=stats(dz[valid] * 1000),
                    delta_palm_reference_z_mm=stats(dpalm[valid] * 1000),
                    delta_baseline_xyz_norm_mm=stats(xyz[valid] * 1000),
                    over_50mm_deeper_than_baseline=int(np.sum(valid & (dz > .05))))
            report['groups'][group_name] = group
            if group_name in ('open', 'closed'):
                valid = mask & d['patch_valid'] & d['baseline_valid']
                ids = np.flatnonzero(valid)
                dz = d['patch_depth_m'] - d['baseline_xyz_m'][:, 2]
                row = int(ids[np.argmax(np.abs(dz[ids]))])
                examples.append(dict(episode=ep.name, episode_number=number, row=row,
                    frame_index=int(d['frame_index'][row]), group=group_name,
                    selection='Largest absolute patch Z difference from baseline within the original binary group',
                    midpoint_uv_px=d['uv_midpoint_px'][row].tolist(),
                    patch_z_m=float(d['patch_depth_m'][row]), center_z_m=float(d['center_depth_m'][row]),
                    baseline_z_m=float(d['baseline_xyz_m'][row, 2]),
                    palm_reference_z_m=float(d['palm_reference_depth_m'][row]),
                    delta_baseline_z_mm=float(dz[row] * 1000),
                    opening_fraction=float(d['gripper_open_fraction'][row]),
                    patch_count=int(d['patch_count'][row]), patch_span_mm=float(d['patch_span_m'][row] * 1000),
                    rgb_surface_review='pending manual visual inspection', d=d))
        reports.append(report)
    return reports, examples


def plot_paths(episodes, output):
    fig = plt.figure(figsize=(17, 11), layout='constrained')
    for number, ep in enumerate(episodes):
        d = load(ep / 'midpoint_depth_comparison.npz')
        ax = fig.add_subplot(2, 3, number + 1, projection='3d')
        ax_z = fig.add_subplot(2, 3, number + 4)
        for method in METHODS:
            xyz = d[f'{method}_xyz_m'].copy()
            xyz[~d[f'{method}_valid']] = np.nan
            ax.plot(xyz[:, 0], xyz[:, 2], -xyz[:, 1], color=COLORS[method],
                    label=LABELS[method], lw=1.55, alpha=.92)
            ax_z.plot(d['time_s'], xyz[:, 2], color=COLORS[method], label=LABELS[method], lw=1.7)
        all_points = np.concatenate([d[f'{method}_xyz_m'] for method in METHODS])
        limits = np.array([np.nanmin(all_points, axis=0), np.nanmax(all_points, axis=0)])
        spans = np.maximum(limits[1] - limits[0], .05)
        ax.set_box_aspect(spans[[0, 2, 1]])
        for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
            axis.set_major_locator(MaxNLocator(nbins=4))
        ax.set_xlabel('Camera X (m)'); ax.set_ylabel('Camera Z (m)'); ax.set_zlabel('-Camera Y (m)')
        ax.view_init(elev=24, azim=-58)
        ax.set_title(f'Clip {number + 1} / {ep.name.split("_")[2]}: raw 3D paths', fontsize=12)
        ax_z.plot(d['time_s'], d['palm_reference_depth_m'], color='#666666', ls=':', lw=1.5, label='Palm surface reference')
        ax_z.set_xlabel('Time (s)'); ax_z.set_ylabel('Optical Z (m)'); ax_z.grid(alpha=.2)
        ax_z.set_title('Same midpoint ray can represent different depths', fontsize=11)
        if number == 0:
            ax_z.legend(fontsize=9, loc='best')
    fig.suptitle('2D midpoint depth: raw saved trajectories\nCenter pixel and 7 x 7 median share the same 2D ray; existing fusion is a diagnostic baseline, not ground truth.', fontsize=15)
    save(fig, output / 'midpoint_3d_paths')


def plot_examples(examples, data_root, output):
    out = output / 'review_examples'
    out.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(len(examples), 3, figsize=(15, 3.6 * len(examples)), layout='constrained')
    for row, example in enumerate(examples):
        d = example.pop('d'); i = example['row']
        with np.load(data_root / example['episode'] / str(d['source_frame_file'][i]), allow_pickle=False) as z:
            rgb = z['zed_left_rgb']; depth = z['zed_depth_m'].astype(float)
        uv = d['uv_midpoint_px'][i]; tips = np.vstack([d['uv_thumb_px'][i], d['uv_index_px'][i]])
        xspan = max(260., np.ptp(tips[:, 0]) + 140.)
        yspan = max(220., np.ptp(tips[:, 1]) + 140.)
        x0, y0 = np.maximum([0, 0], np.floor(uv - [xspan / 2, yspan / 2])).astype(int)
        x1, y1 = np.minimum([rgb.shape[1], rgb.shape[0]], np.ceil(uv + [xspan / 2, yspan / 2])).astype(int)
        extent = (x0 - .5, x1 - .5, y1 - .5, y0 - .5)
        ax_full, ax_rgb, ax_depth = axes[row]
        ax_full.imshow(rgb); ax_full.add_patch(Rectangle((x0, y0), x1-x0, y1-y0, ec='#00e5ff', fill=False, lw=1.5))
        ax_full.set_title(f'Clip {example["episode_number"]} / frame {example["frame_index"]} / {example["group"]}\nOpening proxy={example["opening_fraction"]:.2f}; patch-baseline Z={example["delta_baseline_z_mm"]:+.1f} mm', fontsize=10)
        ax_rgb.imshow(rgb[y0:y1, x0:x1], extent=extent)
        crop_depth = depth[y0:y1, x0:x1].copy()
        crop_depth[~np.isfinite(crop_depth) | (crop_depth <= 0)] = np.nan
        lo, hi = np.nanpercentile(crop_depth, [2, 98]); lo = min(lo, example['patch_z_m']-.01); hi = max(hi, example['patch_z_m']+.01)
        im = ax_depth.imshow(crop_depth, cmap='viridis', extent=extent, vmin=lo, vmax=hi)
        fig.colorbar(im, ax=ax_depth, shrink=.8, pad=.01, label='Optical Z (m)')
        ax_rgb.set_title('RGB: thumb (orange), index (cyan), midpoint (+)', fontsize=10)
        ax_depth.set_title(f'Center={example["center_z_m"]:.3f} m; patch={example["patch_z_m"]:.3f} m\nBaseline={example["baseline_z_m"]:.3f} m; palm reference={example["palm_reference_z_m"]:.3f} m', fontsize=10)
        for ax in (ax_rgb, ax_depth):
            ax.plot(tips[:, 0], tips[:, 1], color='white', lw=.8, ls='--', alpha=.9)
            for point, color in zip(tips, ['#ff841c', '#00e5ff']):
                ax.scatter(*point, s=55, facecolors='none', edgecolors=color, linewidths=1.6)
            ax.scatter(*uv, marker='+', c='red', s=125, linewidths=1.8)
            center = np.rint(uv)
            ax.add_patch(Rectangle(center - 3.5, 7, 7, ec='red', fill=False, lw=.8))
            ax.set_xlim(x0, x1); ax.set_ylim(y1, y0)
        for ax in axes[row]: ax.axis('off')
    fig.suptitle('Six RGB/depth checks at the sampled 2D midpoint\nDepth validity checks local numerical consistency; it does not identify the hand, object, or free-space grasp center.', fontsize=14)
    save(fig, out / 'rgb_depth_examples', dpi=145)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input-root', type=Path, default=ROOT / 'new_data/midpoint_depth_comparison')
    parser.add_argument('--data-root', type=Path, default=ROOT / 'new_data')
    args = parser.parse_args()
    episodes = sorted(p for p in args.input_root.glob('episode_*') if p.is_dir())
    reports, examples = summaries(episodes, args.input_root, args.data_root)
    plot_paths(episodes, args.input_root)
    plot_examples(examples, args.data_root, args.input_root)
    annotation_path = args.input_root / 'review_examples/annotations.json'
    annotations = json.loads(annotation_path.read_text()) if annotation_path.exists() else []
    annotation_map = {(x['episode'], x['frame_index']): x['visual_region_review'] for x in annotations}
    reviewed_examples = []
    for example in examples:
        example.pop('rgb_surface_review', None)
        reviewed_examples.append(dict(numerical_observations=example,
            visual_region_review=annotation_map.get((example['episode'], example['frame_index']),
                dict(status='pending manual visual review'))))
    report = dict(methods=list(METHODS), units_for_differences='mm', ground_truth_available=False,
                  scope='Numerical contrasts and RGB/depth surface review; neither baseline nor palm reference is ground truth.',
                  binary_grouping_note='Original WiLoR grasp_state is diagnostic only; it is not contact or opening ground truth. A smaller closed-period difference is not evidence of higher accuracy.',
                  projection_note='Center and patch XYZ reproject to the same Sapiens2 midpoint by construction. Existing fusion can project to another pixel; its pixel differences are reported separately.',
                  episodes=reports, review_examples=reviewed_examples)
    (args.input_root / 'review_report.json').write_text(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + '\n')
    print(json.dumps(dict(episodes=len(episodes), examples=len(examples), output=str(args.input_root)), ensure_ascii=False))


if __name__ == '__main__':
    main()
