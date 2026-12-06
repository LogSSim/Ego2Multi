#!/usr/bin/env python3
"""Plot raw independently backprojected fingertip-midpoint candidates.

This reads existing experimental NPZ files and writes only PNG/PDF figures.
Valid samples remain discrete markers and NaN gaps remain disconnected.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
METHODS = ('baseline', 'center', 'patch')
LABELS = {'baseline': 'Existing fusion', 'center': 'Two fingertip pixels', 'patch': 'Two fingertip 7x7 medians'}
COLORS = {'baseline': '#2371b5', 'center': '#e39a18', 'patch': '#ac2b73'}
MARKERS = {'baseline': '.', 'center': 'o', 'patch': 'x'}


def load(path):
    with np.load(path, allow_pickle=False) as archive:
        return {key: archive[key].copy() for key in archive.files}


def masked_xyz(data, method):
    xyz = data[f'{method}_xyz_m'].copy()
    xyz[~data[f'{method}_valid']] = np.nan
    return xyz


def plot(input_root, output):
    episodes = sorted(input_root.glob('episode_*/fingertip_3d_midpoint.npz'))
    if not episodes:
        raise ValueError('No fingertip 3D-midpoint experiment files found')
    data = [load(path) for path in episodes]
    all_points = np.concatenate([masked_xyz(d, method) for d in data for method in METHODS])
    finite = all_points[np.isfinite(all_points).all(axis=1)]
    if not len(finite):
        raise ValueError('No valid 3D points to plot')
    minimum = finite.min(axis=0)
    maximum = finite.max(axis=0)
    physical_span = np.maximum(maximum - minimum, .04)
    lower = (minimum + maximum) / 2 - physical_span * .57
    upper = (minimum + maximum) / 2 + physical_span * .57
    fig = plt.figure(figsize=(16.6, 9.8))
    fig.subplots_adjust(left=.055, right=.97, bottom=.105, top=.835, hspace=.42, wspace=.28)
    ncols = len(episodes)
    for clip, (path, d) in enumerate(zip(episodes, data), 1):
        ax = fig.add_subplot(2, ncols, clip, projection='3d')
        ax_z = fig.add_subplot(2, ncols, ncols + clip)
        counts = []
        for method in METHODS:
            xyz = masked_xyz(d, method)
            valid = np.isfinite(xyz).all(axis=1)
            counts.append(int(valid.sum()))
            # NaN values prevent any connection across missing samples.
            ax.plot(xyz[:, 0], xyz[:, 2], -xyz[:, 1], color=COLORS[method], lw=1.2, alpha=.82)
            ax.scatter(xyz[valid, 0], xyz[valid, 2], -xyz[valid, 1],
                       color=COLORS[method], marker=MARKERS[method],
                       s=7 if method == 'baseline' else 24, alpha=.85,
                       linewidths=.8, depthshade=False)
            ax_z.plot(d['time_s'], xyz[:, 2], color=COLORS[method], lw=1.4, alpha=.84)
            ax_z.scatter(d['time_s'][valid], xyz[valid, 2], color=COLORS[method],
                         marker=MARKERS[method], s=9 if method == 'baseline' else 27,
                         alpha=.85, linewidths=.8, zorder=3 if method == 'baseline' else 4)
        ax.set_xlim(lower[0], upper[0])
        ax.set_ylim(lower[2], upper[2])
        ax.set_zlim(-upper[1], -lower[1])
        ax.set_box_aspect(physical_span[[0, 2, 1]])
        ax.view_init(elev=24, azim=-58)
        for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
            axis.set_major_locator(MaxNLocator(nbins=4))
        ax.set_xlabel('Camera X (m)', labelpad=8)
        ax.set_ylabel('Camera Z (m)', labelpad=8)
        ax.set_zlabel('-Camera Y (m)', labelpad=8)
        ax.tick_params(labelsize=9)
        name = path.parent.name.split('_')[2]
        ax.set_title(f'Clip {clip} / {name}: raw 3D path', fontsize=12, pad=10)
        ax_z.set_title(f'Valid fusion / pixel / patch: {counts[0]} / {counts[1]} / {counts[2]} of {len(d["time_s"])}', fontsize=11)
        ax_z.set_xlabel('Time (s)', fontsize=11)
        ax_z.set_ylabel('Optical Z (m)', fontsize=11)
        ax_z.set_ylim(lower[2], upper[2])
        ax_z.set_xlim(float(d['time_s'][0]), float(d['time_s'][-1]))
        ax_z.tick_params(labelsize=10)
        ax_z.yaxis.set_major_locator(MaxNLocator(nbins=5))
        ax_z.grid(alpha=.22)
    handles = [Line2D([], [], color=COLORS[method], marker=MARKERS[method], lw=1.5,
                      markersize=6, label=LABELS[method]) for method in METHODS]
    fig.legend(handles=handles, loc='upper center', bbox_to_anchor=(.5, .90), ncol=3, frameon=False, fontsize=12)
    fig.suptitle('Mean of two independently backprojected 3D fingertips\nRaw XYZ only; common saved WiLoR rotation and opening. No 3D ground truth.',
                 fontsize=15, y=.972)
    fig.text(.5, .036, 'Points mark valid frames; lines do not bridge missing depth. All 3D panels use the same ranges and view; all Z panels use the same range.',
             ha='center', fontsize=10)
    output.parent.mkdir(parents=True, exist_ok=True)
    for suffix in ('.png', '.pdf'):
        fig.savefig(output.with_suffix(suffix), dpi=180, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    print(output.with_suffix('.png'))
    print(output.with_suffix('.pdf'))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input-root', type=Path, default=ROOT / 'new_data/fingertip_3d_midpoint')
    parser.add_argument('--output', type=Path, default=None)
    args = parser.parse_args()
    plot(args.input_root, args.output or args.input_root / 'fingertip_3d_paths')


if __name__ == '__main__':
    main()
