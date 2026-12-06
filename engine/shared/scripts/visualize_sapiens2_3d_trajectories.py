#!/usr/bin/env python3
"""Plot saved Sapiens2/ZED trajectories without inference or interpolation.

Surface-depth samples are not anatomical joint ground truth. Model-assisted
trajectories retain WiLoR shape, orientation, and gripper state; they must not be
interpreted as a complete direct 2D + depth reconstruction.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
BLUE = "#166eaa"
ORANGE = "#d67812"
TEAL = "#158e77"
RED = "#c42b37"
GRAY = "#d5d9df"
INK = "#253441"


def load_episodes(directory: Path) -> list[dict]:
    paths = sorted(directory.glob("episode_*/direct_depth_trajectory.npz"))
    if not paths:
        raise FileNotFoundError(f"No direct_depth_trajectory.npz under {directory}")
    result = []
    for direct_path in paths:
        robot_path = direct_path.with_name("robot_trajectory.npz")
        with np.load(direct_path, allow_pickle=False) as archive:
            direct = {key: archive[key].copy() for key in archive.files}
        with np.load(robot_path, allow_pickle=False) as archive:
            robot = {key: archive[key].copy() for key in archive.files}
        t = np.asarray(direct["time_s"], dtype=float)
        n = len(t)
        if n == 0 or t.ndim != 1 or not np.isfinite(t).all() or (np.diff(t) < 0).any():
            raise ValueError(f"Invalid time_s in {direct_path}")
        if not np.array_equal(direct["frame_index"], robot["frame_index"]):
            raise ValueError(f"Frame mismatch in {direct_path.parent}")
        if not np.allclose(t, robot["time_s"], atol=1e-8, rtol=0):
            raise ValueError(f"Timestamp mismatch in {direct_path.parent}")
        for key in ("midpoint_camera_m", "thumb_tip_camera_m", "index_tip_camera_m"):
            if direct[key].shape != (n, 3):
                raise ValueError(f"Unexpected shape for {key} in {direct_path}")
        if direct["depth_sample_valid"].shape != (n, 21):
            raise ValueError(f"Unexpected depth_sample_valid shape in {direct_path}")
        if robot["T_camera_gripper"].shape != (n, 4, 4):
            raise ValueError(f"Unexpected T_camera_gripper shape in {robot_path}")
        result.append({"name": direct_path.parent.name, "t": t, "direct": direct,
                       "robot": robot, "n": n})
    return result


def masked(values: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """Retain NaNs in place so plotting never bridges rejected samples."""
    result = np.asarray(values, dtype=float).copy()
    result[~np.asarray(valid, dtype=bool)] = np.nan
    return result


def style_axis(ax, t, axis_name):
    ax.set_xlabel("Time [s]", fontsize=9)
    ax.set_ylabel(f"{axis_name} [m]", fontsize=9)
    ax.grid(color="#e6e9ed", linewidth=0.6)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.spines["left"].set_color("#bcc4cd")
    ax.spines["bottom"].set_color("#bcc4cd")
    ax.tick_params(labelsize=8, colors=INK)
    span = max(float(t[-1] - t[0]), 0.05)
    ax.set_xlim(t[0] - span * 0.01, t[-1] + span * 0.01)


def episode_label(ep, number):
    # The complete directory name is recorded in the accompanying JSON.
    pieces = ep["name"].split("_")
    clock = pieces[2] if len(pieces) > 2 else ""
    if len(clock) == 6 and clock.isdigit():
        clock = f"{clock[:2]}:{clock[2:4]}:{clock[4:]}"
    return f"Episode {number:02d} | {clock} | {ep['n']} frames"


def save_figure(fig, directory, stem):
    for suffix in ("png", "pdf"):
        fig.savefig(directory / f"{stem}.{suffix}", dpi=180, facecolor="white",
                    bbox_inches="tight")
    plt.close(fig)


def plot_overview(episodes, directory):
    n_ep = len(episodes)
    fig = plt.figure(figsize=(19.4, 3.3 * n_ep + 1.4))
    # A separate spacer reserves room for the long quality-row labels.
    grid = fig.add_gridspec(n_ep, 5, width_ratios=[1, 1, 1, 0.22, 1.1])
    axes = np.asarray([[fig.add_subplot(grid[row, column]) for column in (0, 1, 2, 4)]
                       for row in range(n_ep)])
    fig.subplots_adjust(left=0.055, right=0.985, top=0.855, bottom=0.105,
                        wspace=0.25, hspace=0.65)
    fig.suptitle("Sapiens2-1B + ZED depth | Three recorded trajectories", x=0.055,
                 y=0.975, ha="left", fontsize=18, fontweight="bold", color=INK)
    fig.text(0.055, 0.94, "ZED left-camera coordinates: X right, Y down, Z forward; units: metres.",
             fontsize=10, color=INK)
    handles = [
        Line2D([], [], color=ORANGE, marker=".", lw=1, label="Direct surface-depth fingertip midpoint"),
        Line2D([], [], color=BLUE, lw=1.8, label="Model-assisted end effector (WiLoR + Sapiens2/depth translation)"),
        Line2D([], [], color=RED, marker="x", lw=0, label="Fails loose finger-length check"),
    ]
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.05, 0.922),
               ncol=2, fontsize=9, frameon=False)
    for row, ep in enumerate(episodes):
        direct, robot, t = ep["direct"], ep["robot"], ep["t"]
        samples = np.asarray(direct["depth_sample_valid"], dtype=bool)
        pair_sample = samples[:, 4] & samples[:, 8]
        pair_geometry = np.asarray(direct["pair_geometry_valid"], dtype=bool)
        midpoint = masked(direct["midpoint_camera_m"], pair_sample)
        robot_valid = np.asarray(robot.get("valid", np.ones(ep["n"], bool)), dtype=bool)
        position = masked(robot["T_camera_gripper"][:, :3, 3], robot_valid)
        for column, axis_name in enumerate("XYZ"):
            ax = axes[row, column]
            ax.plot(t, position[:, column], color=BLUE, linewidth=1.7, zorder=2)
            ax.plot(t, midpoint[:, column], color=ORANGE, linewidth=0.7,
                    marker=".", markersize=2.7, alpha=0.95, zorder=3)
            rejected = pair_sample & ~pair_geometry
            ax.scatter(t[rejected], midpoint[rejected, column], color=RED,
                       marker="x", s=15, linewidths=0.7, zorder=4)
            style_axis(ax, t, axis_name)
            if column == 0:
                ax.set_title(episode_label(ep, row + 1), fontsize=10, loc="left", pad=13,
                             fontweight="bold", color=INK)
        quality = axes[row, 3]
        rows = [
            ("Thumb: sampled depth", samples[:, 4]),
            ("Thumb: geometry check", direct["thumb_geometry_valid"]),
            ("Index: sampled depth", samples[:, 8]),
            ("Index: geometry check", direct["index_geometry_valid"]),
            ("Both tips: geometry", pair_geometry),
            ("Palm: sampled depth", direct["palm_valid"]),
        ]
        for y, (label, flags) in enumerate(rows):
            flags = np.asarray(flags, dtype=bool)
            colors = np.where(flags, TEAL, GRAY)
            quality.scatter(t, np.full_like(t, y), c=colors, marker="|", s=110,
                            linewidths=1.8)
        quality.set_yticks(np.arange(len(rows)),
                           [f"{label}\n{np.count_nonzero(flags)}/{ep['n']}" for label, flags in rows],
                           fontsize=8)
        quality.set_ylim(len(rows) - 0.5, -0.5)
        quality.set_xlim(axes[row, 0].get_xlim())
        quality.set_xlabel("Time [s]", fontsize=9)
        quality.set_title("Green = passes; gray = unavailable/fails", loc="left", fontsize=9, pad=13)
        quality.tick_params(axis="y", length=0)
        quality.tick_params(axis="x", labelsize=8)
        for spine in quality.spines.values():
            spine.set_visible(False)
    fig.text(0.055, 0.05,
             "Direct depth measures the visible surface at a predicted 2D point, not a true joint centre. "
             "A geometry pass is only a loose scale check, not proof of correct correspondence.",
             fontsize=9, color=INK)
    fig.text(0.055, 0.029,
             "Invalid direct samples remain missing; no interpolation or temporal smoothing. "
             "Model-assisted curves preserve WiLoR hand shape, orientation and gripper state. "
             "No ground-truth accuracy ranking.", fontsize=9, color=INK)
    save_figure(fig, directory, "trajectory_overview")


def plot_fingertips(episodes, directory):
    n_ep = len(episodes)
    fig, axes = plt.subplots(n_ep, 3, figsize=(16, 3.2 * n_ep + 1.6), squeeze=False)
    fig.subplots_adjust(left=0.065, right=0.98, top=0.85, bottom=0.1,
                        wspace=0.23, hspace=0.62)
    fig.suptitle("Thumb and index fingertip trajectories", x=0.065, y=0.975,
                 ha="left", fontsize=18, fontweight="bold", color=INK)
    fig.text(0.065, 0.94, "ZED left-camera coordinates in metres. Direct samples and model-assisted fingertip estimates are different quantities.",
             fontsize=10, color=INK)
    handles = [Line2D([], [], color=color, marker=".", lw=0.8, label=f"{name}: direct surface depth")
               for name, color in (("Thumb", ORANGE), ("Index", BLUE))]
    handles += [Line2D([], [], color=color, linestyle="--", lw=1.3, label=f"{name}: model-assisted")
                for name, color in (("Thumb", ORANGE), ("Index", BLUE))]
    handles += [Line2D([], [], color=RED, marker="x", lw=0, label="Fails loose geometry check")]
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.06, 0.922),
               ncol=3, fontsize=9, frameon=False)
    for row, ep in enumerate(episodes):
        t, direct, robot = ep["t"], ep["direct"], ep["robot"]
        for col, axis_name in enumerate("XYZ"):
            ax = axes[row, col]
            for name, idx, color in (("thumb", 4, ORANGE), ("index", 8, BLUE)):
                valid = np.asarray(direct["depth_sample_valid"][:, idx], dtype=bool)
                xyz = masked(direct[f"{name}_tip_camera_m"], valid)
                geometry = np.asarray(direct[f"{name}_geometry_valid"], dtype=bool)
                model = masked(robot[f"{name}_tip_camera_m"],
                               robot.get("valid", np.ones(ep["n"], bool)))
                ax.plot(t, model[:, col], color=color, linestyle="--", linewidth=1.3, alpha=0.9)
                ax.plot(t, xyz[:, col], color=color, marker=".", markersize=2.5,
                        linewidth=0.65, alpha=0.9)
                rejected = valid & ~geometry
                ax.scatter(t[rejected], xyz[rejected, col], color=RED, marker="x", s=14,
                           linewidths=0.7, zorder=4)
            style_axis(ax, t, axis_name)
            if col == 0:
                ax.set_title(episode_label(ep, row + 1), fontsize=10, loc="left", pad=13,
                             fontweight="bold", color=INK)
    fig.text(0.065, 0.049, "Direct samples: Sapiens2 2D + local ZED depth + camera intrinsics. Missing samples create gaps; no interpolation or smoothing.",
             fontsize=9, color=INK)
    fig.text(0.065, 0.029, "Model-assisted samples: WiLoR fingertip shape shifted using the Sapiens2/depth fusion offset. Surface depth is not anatomical joint ground truth.",
             fontsize=9, color=INK)
    save_figure(fig, directory, "thumb_index_trajectories")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=ROOT / "new_data/sapiens2_3d_trajectories")
    args = parser.parse_args()
    episodes = load_episodes(args.directory)
    plt.rcParams.update({"font.family": "DejaVu Sans", "pdf.fonttype": 42,
                         "axes.titlecolor": INK, "text.color": INK})
    plot_overview(episodes, args.directory)
    plot_fingertips(episodes, args.directory)
    manifest = {"episodes": [{"episode": ep["name"], "frames": ep["n"],
                              "time_start_s": float(ep["t"][0]), "time_end_s": float(ep["t"][-1])}
                             for ep in episodes],
                "plots": ["trajectory_overview.png", "trajectory_overview.pdf",
                          "thumb_index_trajectories.png", "thumb_index_trajectories.pdf"],
                "interpolation": "none", "smoothing": "none",
                "coordinates": "ZED left-camera optical XYZ, metres",
                "caveat": "Raw depth is visible surface depth, not joint ground truth; model-assisted curves preserve WiLoR shape."}
    (args.directory / "visualization_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
