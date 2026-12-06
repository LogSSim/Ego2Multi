#!/usr/bin/env python3
"""Plot WiLoR/EgoForce raw and smoothed trajectory variants from saved NPZs.

One column represents each episode. The first two rows compare model-specific
opening and SO(3) angular speed; the third row shows translation shared across
the models. Invalid samples remain gaps. This is a diagnostic comparison with
no ground-truth accuracy claim, and it does not modify trajectory data.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
VARIANTS = ('wilor_raw', 'wilor_smoothed', 'egoforce_raw', 'egoforce_smoothed')
LABELS = {'wilor_raw': 'WiLoR raw', 'wilor_smoothed': 'WiLoR smoothed',
          'egoforce_raw': 'EgoForce raw', 'egoforce_smoothed': 'EgoForce smoothed'}
COLORS = {'wilor': '#2466A8', 'egoforce': '#D46C1F'}
MASKS = {'gripper_open_fraction': 'aperture_valid', 'angular_speed_deg_s': 'step_valid',
         'translation_speed_m_s': 'position_step_valid'}


def load_episode(path):
    variants, provenance = {}, {}
    for name in VARIANTS:
        source = path / f'{name}.npz'
        with np.load(source, allow_pickle=False) as z:
            data = {key: z[key] for key in z.files}
        time_s = np.asarray(data['time_s'], dtype=float)
        n = len(time_s)
        if not np.isfinite(time_s).all() or np.any(np.diff(time_s) <= 0):
            raise ValueError(f'{source}: timestamps must be finite and strictly increasing')
        for key in ('gripper_open_fraction', 'angular_speed_deg_s', 'translation_speed_m_s'):
            if np.shape(data[key]) != (n,):
                raise ValueError(f'{source}: unexpected {key} shape')
        if np.shape(data['T_camera_gripper']) != (n, 4, 4):
            raise ValueError(f'{source}: expected [N,4,4] camera poses')
        mask_report = {}
        for field, mask_key in MASKS.items():
            if np.shape(data[mask_key]) != (n,):
                raise ValueError(f'{source}: unexpected {mask_key} shape')
            mask = np.asarray(data[mask_key], dtype=bool)
            mask_report[field] = dict(mask_field=mask_key, usable_samples=int(mask.sum()),
                                     excluded_frame_indices=data['frame_index'][~mask].tolist())
        finite_open = np.asarray(data['gripper_open_fraction'])[data['aperture_valid']]
        if not np.isfinite(finite_open).all() or np.any((finite_open < 0) | (finite_open > 1)):
            raise ValueError(f'{source}: usable opening fraction must lie in [0,1]')
        variants[name] = data
        provenance[name] = dict(source=str(source.resolve()), sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
                                independent_plot_masks=mask_report)
    reference = variants['wilor_raw']['time_s']
    for name in VARIANTS[1:]:
        np.testing.assert_allclose(variants[name]['time_s'], reference, rtol=0, atol=1e-9,
                                   err_msg=f'{path.name}: mismatched timestamps')
    for kind in ('raw', 'smoothed'):
        a, b = variants[f'wilor_{kind}'], variants[f'egoforce_{kind}']
        np.testing.assert_allclose(a['T_camera_gripper'][:, :3, 3], b['T_camera_gripper'][:, :3, 3],
                                   rtol=0, atol=1e-8, equal_nan=True,
                                   err_msg=f'{path.name}: translation must be shared between models')
        np.testing.assert_allclose(a['translation_speed_m_s'], b['translation_speed_m_s'],
                                   rtol=1e-6, atol=1e-8, equal_nan=True,
                                   err_msg=f'{path.name}: shared translation has different speeds')
    return dict(path=path, variants=variants, frames=len(reference), provenance=provenance)


def masked(data, field):
    values = np.asarray(data[field], dtype=float).copy()
    values[~np.asarray(data[MASKS[field]], dtype=bool)] = np.nan
    return values


def style(name):
    model, kind = name.split('_', 1)
    return dict(color=COLORS[model], linestyle='--' if kind == 'raw' else '-',
                linewidth=1.1 if kind == 'raw' else 2.1, alpha=.64 if kind == 'raw' else 1.,
                zorder=2 if kind == 'raw' else 3)


def largest_finite(arrays, minimum):
    values = np.concatenate(arrays)
    finite = values[np.isfinite(values)]
    return max(minimum, float(finite.max()) * 1.06 if len(finite) else minimum)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--input-root', type=Path, default=ROOT / 'new_data/model_gripper_comparison')
    ap.add_argument('--output-root', type=Path)
    args = ap.parse_args()
    episodes = [load_episode(p) for p in sorted(args.input_root.glob('episode_*')) if p.is_dir()]
    if not episodes:
        raise ValueError(f'No saved trajectory episodes found in {args.input_root}')
    out = args.output_root or args.input_root
    out.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 10,
                         'axes.titlesize': 12, 'axes.labelsize': 11,
                         'axes.spines.top': False, 'axes.spines.right': False,
                         'axes.edgecolor': '#B7C0C8', 'axes.labelcolor': '#293746',
                         'xtick.color': '#52606D', 'ytick.color': '#52606D',
                         'pdf.fonttype': 42, 'savefig.facecolor': 'white'})
    fig, axes = plt.subplots(3, len(episodes), figsize=(5.1 * len(episodes) + .6, 10.7),
                             sharex='col', sharey='row', squeeze=False)
    fig.subplots_adjust(left=.071, right=.981, top=.854, bottom=.12, hspace=.22, wspace=.13)
    fig.suptitle('WiLoR and EgoForce: continuous gripper trajectories', x=.071, y=.974,
                 ha='left', fontsize=20, fontweight='bold', color='#182B3B')
    fig.text(.071, .934, 'Three episodes · model-specific orientation and opening · shared Sapiens2 + ZED depth translation',
             ha='left', fontsize=11, color='#536575')
    handles = [Line2D([0], [0], label=LABELS[name], **style(name)) for name in VARIANTS]
    fig.legend(handles=handles, loc='upper left', bbox_to_anchor=(.065, .919), ncol=4,
               frameon=False, columnspacing=2.7, handlelength=3.3, fontsize=10.5)
    angular_max = largest_finite([masked(ep['variants'][name], 'angular_speed_deg_s')
                                 for ep in episodes for name in VARIANTS], 1.)
    speed_max = largest_finite([masked(ep['variants'][f'wilor_{kind}'], 'translation_speed_m_s')
                               for ep in episodes for kind in ('raw', 'smoothed')], .01)
    rejected_orientations = []
    for col, ep in enumerate(episodes):
        time_s = ep['variants']['wilor_raw']['time_s']
        suffix = ep['path'].name.split('_')[2]
        axes[0, col].set_title(f'Episode {col + 1} · {suffix} · {ep["frames"]} frames',
                               pad=12, fontweight='bold', color='#293746')
        for name in VARIANTS:
            data = ep['variants'][name]
            axes[0, col].plot(time_s, masked(data, 'gripper_open_fraction'), **style(name))
            axes[1, col].plot(time_s, masked(data, 'angular_speed_deg_s'), **style(name))
        for kind, color, linestyle, linewidth in (('raw', '#87919C', '--', 1.15),
                                                  ('smoothed', '#293F53', '-', 2.0)):
            a = ep['variants'][f'wilor_{kind}']
            b = ep['variants'][f'egoforce_{kind}']
            # Translation validity is independent of orientation/aperture validity.
            values = masked(a, 'translation_speed_m_s')
            values[~np.asarray(b['position_step_valid'], dtype=bool)] = np.nan
            axes[2, col].plot(time_s, values, color=color, linestyle=linestyle,
                              linewidth=linewidth, label=f'Shared {kind}')
        for row in range(3):
            axes[row, col].grid(axis='both', color='#E6EBEF', linewidth=.7, zorder=0)
            axes[row, col].set_axisbelow(True)
            axes[row, col].set_xlim(float(time_s[0]), float(time_s[-1]))
            axes[row, col].tick_params(labelsize=9)
        axes[0, col].set_ylim(-.04, 1.04)
        axes[0, col].set_yticks([0, .25, .5, .75, 1])
        axes[1, col].set_ylim(0, angular_max)
        axes[2, col].set_ylim(0, speed_max)
        axes[2, col].set_xlabel('Time [s]')
        for model in ('wilor', 'egoforce'):
            raw = ep['variants'][f'{model}_raw']
            rejected = np.flatnonzero(~np.asarray(raw['rotation_valid'], dtype=bool))
            for row in rejected:
                step = float(raw['source_rotation_step_unchecked_deg'][row])
                entry = dict(episode=ep['path'].name, model=model, frame_index=int(raw['frame_index'][row]),
                             time_s=float(time_s[row]), source_unfiltered_rotation_step_deg=step)
                rejected_orientations.append(entry)
                left = (time_s[row - 1] + time_s[row]) / 2 if row > 0 else time_s[row]
                right = (time_s[row + 1] + time_s[row]) / 2 if row + 1 < len(time_s) else time_s[row]
                axes[1, col].axvspan(left, right, color=COLORS[model], alpha=.11, zorder=1)
                model_label = 'WiLoR' if model == 'wilor' else 'EgoForce'
                annotation = f'{model_label} f{entry["frame_index"]}: rejected orientation'
                if np.isfinite(step):
                    annotation += f'\nUnfiltered rotation step: {step:.1f}°'
                axes[1, col].text(.025, .96, annotation, transform=axes[1, col].transAxes,
                                  va='top', fontsize=9, color=COLORS[model],
                                  bbox=dict(facecolor='white', edgecolor=COLORS[model], alpha=.95, boxstyle='round,pad=.35'))
    axes[0, 0].set_ylabel('Opening fraction\n0 closed / 1 open')
    axes[1, 0].set_ylabel('SO(3) angular speed [deg/s]')
    axes[2, 0].set_ylabel('Shared translation speed [m/s]')
    axes[2, 0].legend(loc='upper right', frameon=True, framealpha=.94, edgecolor='white', fontsize=9)
    fig.text(.071, .066, 'Angular speed uses the SO(3) rotation step and actual timestamp interval; no Euler-angle subtraction.',
             fontsize=10, color='#405364')
    fig.text(.071, .044, 'Smoothing changes motion and does not establish accuracy. Masks are independent: aperture_valid / step_valid / position_step_valid.',
             fontsize=9, color='#536575')
    png, pdf = out / 'model_gripper_overview.png', out / 'model_gripper_overview.pdf'
    fig.savefig(png, dpi=180)
    fig.savefig(pdf)
    plt.close(fig)
    manifest = dict(note='Diagnostic comparison, not ground-truth accuracy. Lines use saved continuous opening and SO(3) angular speed. '
                         'Translation is verified equal across models for each processing mode. Invalid samples remain gaps.',
                    outputs=[str(png.resolve()), str(pdf.resolve())], total_frames=sum(ep['frames'] for ep in episodes),
                    angular_ymax_deg_s=angular_max, translation_ymax_m_s=speed_max,
                    rejected_source_orientations=rejected_orientations,
                    episodes=[dict(episode=ep['path'].name, frames=ep['frames'], sources=ep['provenance']) for ep in episodes])
    (out / 'plot_manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    print(f'Saved {png} and {pdf}', flush=True)


if __name__ == '__main__':
    main()
