#!/usr/bin/env python3
"""Plot saved V5/V6 trajectories and single-frame gripper-switch holds."""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import MaxNLocator
import numpy as np
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[1]
METHODS = ('v5_raw', 'v6_raw', 'v5_smoothed', 'v6_smoothed')
COLORS = ('#ce770b', '#087f8c', '#ce770b', '#087f8c')
LABELS = ('V5 raw', 'V6 raw', 'V5 smoothed', 'V6 smoothed')


def rotation_difference_deg(a, b):
    result = np.full(len(a), np.nan)
    valid = np.isfinite(a).all(axis=(1, 2)) & np.isfinite(b).all(axis=(1, 2))
    result[valid] = np.rad2deg(Rotation.from_matrix(np.swapaxes(a[valid], 1, 2) @ b[valid]).magnitude())
    return result


def position_steps(xyz):
    return np.r_[np.nan, np.linalg.norm(np.diff(xyz, axis=0), axis=1) * 1000]


def rotation_steps(r):
    return np.r_[np.nan, rotation_difference_deg(r[:-1], r[1:])]


def save_figure(fig, output):
    output.parent.mkdir(parents=True, exist_ok=True)
    for suffix in ('.png', '.pdf'):
        fig.savefig(output.with_suffix(suffix), dpi=180, bbox_inches='tight', facecolor='white')
    plt.close(fig)


def event_metrics(d):
    events = []
    switches = np.flatnonzero(d['gripper_switch'])
    for i in switches:
        row = {'row_index': int(i), 'frame_index': int(d['frame_index'][i]), 'time_s': float(d['time_s'][i]),
               'change': f"{int(d['grasp_state_raw'][i - 1])}->{int(d['grasp_state_raw'][i])}", 'stages': {}}
        for stage in ('raw', 'smoothed'):
            stage_data = {}
            for version in ('v5', 'v6'):
                key = f'{version}_{stage}'
                ps, rs = position_steps(d[f'{key}_xyz_m']), rotation_steps(d[f'{key}_rotation_matrix'])
                stage_data[version] = {'switch_translation_mm': float(ps[i]), 'switch_rotation_deg': float(rs[i]),
                                       'rejoin_translation_mm': float(ps[i + 1]) if i + 1 < len(ps) else None,
                                       'rejoin_rotation_deg': float(rs[i + 1]) if i + 1 < len(rs) else None}
            row['stages'][stage] = stage_data
        events.append(row)
    return events


def plot(input_root, output):
    paths = sorted(input_root.glob('episode_*/comparison.npz'))
    if not paths:
        raise ValueError('No V6 comparison files')
    data = []
    for path in paths:
        with np.load(path, allow_pickle=False) as z:
            data.append({k: z[k].copy() for k in z.files})
    finite = np.concatenate([d[f'{m}_xyz_m'] for d in data for m in METHODS])
    finite = finite[np.isfinite(finite).all(axis=1)]
    lo0, hi0 = finite.min(axis=0), finite.max(axis=0)
    span = np.maximum(hi0 - lo0, .04)
    lo, hi = (lo0 + hi0) / 2 - span * .57, (lo0 + hi0) / 2 + span * .57
    max_pos_step = max(1., max(np.nanmax(position_steps(d[f'{m}_xyz_m'])) for d in data for m in METHODS) * 1.1)
    max_rot_step = max(1., max(np.nanmax(rotation_steps(d[f'{m}_rotation_matrix'])) for d in data for m in METHODS) * 1.1)
    max_pos_delta = max(1., max(np.nanmax(np.linalg.norm(d[f'v6_{s}_xyz_m'] - d[f'v5_{s}_xyz_m'], axis=1) * 1000) for d in data for s in ('raw', 'smoothed')) * 1.1)
    max_rot_delta = max(1., max(np.nanmax(rotation_difference_deg(d[f'v5_{s}_rotation_matrix'], d[f'v6_{s}_rotation_matrix'])) for d in data for s in ('raw', 'smoothed')) * 1.1)
    fig = plt.figure(figsize=(17.5, 16.2))
    fig.subplots_adjust(left=.06, right=.94, bottom=.09, top=.88, hspace=.60, wspace=.39)
    for col, (path, d) in enumerate(zip(paths, data), 1):
        ax = fig.add_subplot(4, len(paths), col, projection='3d')
        delta = fig.add_subplot(4, len(paths), len(paths) + col)
        pstep = fig.add_subplot(4, len(paths), 2 * len(paths) + col)
        rstep = fig.add_subplot(4, len(paths), 3 * len(paths) + col)
        for method, color in zip(METHODS, COLORS):
            xyz = d[f'{method}_xyz_m']; style = '--' if method.endswith('smoothed') else '-'
            ax.plot(xyz[:, 0], xyz[:, 2], -xyz[:, 1], color=color, ls=style, lw=1.1, alpha=.8)
            pstep.plot(d['time_s'], position_steps(xyz), color=color, ls=style, lw=1.25)
            rstep.plot(d['time_s'], rotation_steps(d[f'{method}_rotation_matrix']), color=color, ls=style, lw=1.25)
        ax.set_xlim(lo[0], hi[0]); ax.set_ylim(lo[2], hi[2]); ax.set_zlim(-hi[1], -lo[1])
        ax.set_box_aspect(span[[0, 2, 1]]); ax.view_init(elev=24, azim=-58)
        ax.set_xlabel('Camera X (m)', labelpad=8); ax.set_ylabel('Camera Z (m)', labelpad=8); ax.set_zlabel('-Camera Y (m)', labelpad=8)
        for axis in (ax.xaxis, ax.yaxis, ax.zaxis): axis.set_major_locator(MaxNLocator(nbins=4))
        ax.tick_params(labelsize=9); ax.set_title(f'Clip {col}: {len(d["time_s"])} frames', fontsize=12, pad=12)
        ar = delta.twinx()
        for stage, style in (('raw', '-'), ('smoothed', '--')):
            delta.plot(d['time_s'], np.linalg.norm(d[f'v6_{stage}_xyz_m'] - d[f'v5_{stage}_xyz_m'], axis=1) * 1000, color='#087f8c', ls=style, lw=1.3)
            ar.plot(d['time_s'], rotation_difference_deg(d[f'v5_{stage}_rotation_matrix'], d[f'v6_{stage}_rotation_matrix']), color='#7355a1', ls=style, lw=1.3)
        delta.set_ylim(0, max_pos_delta); delta.set_ylabel('V6 - V5 distance (mm)', color='#087f8c')
        ar.set_ylim(0, max_rot_delta); ar.set_ylabel('V6 / V5 rotation angle (deg)', color='#7355a1'); ar.tick_params(axis='y', colors='#7355a1', labelsize=9)
        delta.set_title('Only the gripper-switch frames are replaced', fontsize=11)
        pstep.set_ylabel('Translation step (mm / frame)'); pstep.set_ylim(0, max_pos_step); pstep.set_title('Position change returns on the following frame', fontsize=11)
        rstep.set_ylabel('Rotation step (deg / frame)'); rstep.set_ylim(0, max_rot_step); rstep.set_title('Rotation also holds for one frame only', fontsize=11)
        for axis in (delta, pstep, rstep):
            for i in np.flatnonzero(d['gripper_switch']): axis.axvline(d['time_s'][i], color='#888888', lw=.8, alpha=.65)
            axis.set_xlim(float(d['time_s'][0]), float(d['time_s'][-1])); axis.set_xlabel('Time (s)'); axis.grid(alpha=.22); axis.tick_params(labelsize=9)
    handles = [Line2D([], [], color=c, ls='--' if m.endswith('smoothed') else '-', label=l) for m, l, c in zip(METHODS, LABELS, COLORS)]
    handles += [Line2D([], [], color='#888888', lw=.8, label='Gripper switch')]
    fig.legend(handles=handles, loc='upper center', bbox_to_anchor=(.5, .935), ncol=5, frameon=False, fontsize=11)
    fig.suptitle('V5 / V6: freeze XYZ and orientation on each binary gripper-switch frame', fontsize=15, y=.973)
    fig.text(.5, .042, 'V6 uses the preceding V5 pose on each switch frame; the next frame immediately resumes V5. Binary grasp commands are unchanged.', ha='center', fontsize=10)
    fig.text(.5, .026, 'One-frame holding delays local pose changes; it does not smooth the rejoin jump. Camera coordinates only; no calibrated robot TCP.', ha='center', fontsize=10)
    save_figure(fig, output)

    report = {'definition': 'At each grasp_state change i, V6 pose[i] equals V5 pose[i-1]; next frame restores V5.', 'episodes': []}
    fig, axes = plt.subplots(2, len(paths), figsize=(18.4, 8.6), squeeze=False)
    fig.subplots_adjust(left=.055, right=.95, bottom=.15, top=.84, hspace=.44, wspace=.37)
    for col, (path, d) in enumerate(zip(paths, data)):
        events = event_metrics(d)
        report['episodes'].append({'episode': path.parent.name, 'source_sha256': hashlib.sha256(path.read_bytes()).hexdigest(), 'events': events})
        for row, stage in enumerate(('raw', 'smoothed')):
            ax = axes[row, col]; ar = ax.twinx()
            xpos = []; mm = []; deg = []; bar_colors = []; labels = []
            for event_index, event in enumerate(events):
                base = event_index * 5
                for offset, (version, when) in enumerate((('v5', 'switch'), ('v6', 'switch'), ('v5', 'rejoin'), ('v6', 'rejoin'))):
                    value = event['stages'][stage][version]
                    xpos.append(base + offset); mm.append(value[f'{when}_translation_mm']); deg.append(value[f'{when}_rotation_deg'])
                    bar_colors.append('#ce770b' if version == 'v5' else '#087f8c'); labels.append(f'{version.upper()}\n{when}')
                ax.text(base + 1.5, -.26, f"frame {event['frame_index']}: {event['change']}", transform=ax.get_xaxis_transform(), ha='center', fontsize=9)
            ax.bar(xpos, mm, color=bar_colors, width=.66, alpha=.82)
            ar.scatter(xpos, deg, color='#343434', marker='D', s=24, zorder=4)
            ax.set_xticks(xpos, labels, fontsize=8); ax.set_ylabel('Translation step (mm)', fontsize=9); ar.set_ylabel('Rotation step (deg)', fontsize=9)
            ax.set_ylim(0, max_pos_step); ar.set_ylim(0, max_rot_step); ax.grid(axis='y', alpha=.2)
            ax.set_title(f'Clip {col+1} / {stage}', fontsize=12); ax.tick_params(axis='y', labelsize=9); ar.tick_params(axis='y', labelsize=9)
    fig.suptitle('Switch-frame zero motion and the next-frame return to V5', fontsize=15, y=.972)
    fig.legend(handles=[Patch(color='#ce770b', label='V5 translation'), Patch(color='#087f8c', label='V6 translation'), Line2D([], [], color='#343434', marker='D', ls='', label='Rotation angle (right axis)')], loc='upper center', bbox_to_anchor=(.5, .93), ncol=3, frameon=False)
    fig.text(.5, .045, 'Switch = command flips 0/1. Rejoin = the following frame. V6 holds exactly one frame and preserves the original gripper command.', ha='center', fontsize=10)
    fig.text(.5, .025, 'Larger rejoin steps show deferred pose motion; this comparison measures saved trajectories, not accuracy or robot safety.', ha='center', fontsize=10)
    save_figure(fig, output.with_name('wilor_four_anchor_v6_switch_rejoin'))
    (input_root / 'switch_rejoin_metrics.json').write_text(json.dumps(report, indent=2) + '\n')
    print(output.with_suffix('.png')); print(output.with_name('wilor_four_anchor_v6_switch_rejoin').with_suffix('.png'))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input-root', type=Path, default=ROOT / 'new_data/wilor_four_anchor_v6')
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    plot(args.input_root, args.output or args.input_root / 'wilor_four_anchor_v6_paths')


if __name__ == '__main__': main()
