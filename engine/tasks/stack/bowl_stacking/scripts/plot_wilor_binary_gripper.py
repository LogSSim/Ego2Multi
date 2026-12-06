#!/usr/bin/env python3
"""Plot the V2/V3/V4 HumanEgo binary command and preserved trajectories.

Consumes completed exports; it does not rewrite trajectory files or run models.
HumanEgo grasp is 1 = closed, 0 = open. It is opposite to open_fraction.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


VERSIONS = (2, 3, 4)
STAGES = ("raw", "smoothed")
COLORS = {2: "#e08214", 3: "#3266b3", 4: "#138b7d"}
EXPECTED = ((15, 47), (32, 71), (35, 81))
POSE_KEYS = (
    "position_camera_m", "raw_position_camera_m", "rotation_matrix",
    "quaternion_xyzw", "quaternion_raw_xyzw", "rpy_xyz_rad",
    "rpy_xyz_unwrapped_rad", "rpy_raw_xyz_rad", "rpy_raw_xyz_unwrapped_rad",
    "T_camera_gripper", "T_camera_gripper_raw", "T_first_gripper",
)


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def read(path: Path) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


def same_bytes(a: np.ndarray, b: np.ndarray) -> bool:
    return a.shape == b.shape and a.dtype == b.dtype and a.tobytes() == b.tobytes()


def command(data: dict[str, np.ndarray]) -> np.ndarray:
    key = next((k for k in ("grasp_state_binary", "grasp_state", "grasp", "gripper_grasp", "gripper_binary_command",
                            "gripper_closure_fraction") if k in data), None)
    if key is None:
        raise ValueError("No HumanEgo grasp / closure command found")
    grasp = np.asarray(data[key], dtype=np.float64)
    valid = data["action_valid"].astype(bool)
    if not np.isin(grasp[valid], [0, 1]).all():
        raise ValueError(f"{key} contains non-binary valid values")
    for k in ("grasp_state_binary", "grasp_state", "grasp", "gripper_grasp", "gripper_binary_command", "gripper_closure_fraction"):
        if k in data:
            np.testing.assert_array_equal(data[k][valid], grasp[valid])
    np.testing.assert_array_equal(data["gripper_open_fraction"][valid], 1 - grasp[valid])
    for k in ("action_camera_xyz_rpy_closure", "action_camera_10d_closure"):
        np.testing.assert_array_equal(data[k][valid, -1], grasp[valid])
    return grasp


def intervals(frame: np.ndarray, grasp: np.ndarray) -> list[list[int]]:
    ids = np.flatnonzero(grasp == 1)
    if not len(ids):
        return []
    boundaries = np.flatnonzero(np.diff(ids) > 1) + 1
    return [[int(frame[chunk[0]]), int(frame[chunk[-1]])]
            for chunk in np.split(ids, boundaries)]


def collect(outroot: Path, sourceroot: Path):
    episodes = sorted(p.name for p in (outroot / "v2").glob("episode_*") if p.is_dir())
    if len(episodes) != 3:
        raise ValueError(f"Expected 3 episodes, got {episodes}")
    data = {}
    reports = []
    inputs = {}
    for i, ep in enumerate(episodes):
        ep_report = {"episode": ep, "frames": None, "variants": []}
        reference = None
        for version in VERSIONS:
            for stage in STAGES:
                name = f"wilor_v{version}_{stage}"
                p = outroot / f"v{version}" / ep / f"{name}.npz"
                s = sourceroot / f"wilor_four_anchor_v{version}" / ep / f"{name}.npz"
                d, original = read(p), read(s)
                grasp = command(d)
                data[(ep, version, stage)] = d
                if reference is None:
                    reference = d
                    ep_report["frames"] = len(d["frame_index"])
                else:
                    for k in ("frame_index", "time_s", "action_valid"):
                        np.testing.assert_array_equal(d[k], reference[k])
                    np.testing.assert_array_equal(grasp, command(reference))
                pose_preserved = {k: same_bytes(d[k], original[k])
                                  for k in POSE_KEYS if k in d or k in original}
                for k in ("action_camera_xyz_rpy_closure", "action_camera_10d_closure"):
                    pose_preserved[k + "_pose_columns"] = same_bytes(d[k][:, :-1], original[k][:, :-1])
                if not all(pose_preserved.values()):
                    raise ValueError(f"Pose changed: {p}: {pose_preserved}")
                closed = intervals(d["frame_index"], grasp)
                if closed != [list(EXPECTED[i])]:
                    raise ValueError(f"Unexpected closed intervals in {p}: {closed}")
                inputs[str(p.relative_to(outroot))] = digest(p)
                inputs["source:" + str(s.relative_to(sourceroot))] = digest(s)
                ep_report["variants"].append({
                    "version": version, "stage": stage,
                    "valid_actions": int(d["action_valid"].sum()),
                    "closed_frame_intervals_inclusive": closed,
                    "closed_frames": int((grasp == 1).sum()),
                    "pose_array_bytes_unchanged": pose_preserved,
                    "grasp_values": sorted(float(x) for x in np.unique(grasp)),
                })
        reports.append(ep_report)
    return episodes, data, reports, inputs


def save_figure(fig, preview: Path, stem: str):
    fig.savefig(preview / f"{stem}.png", dpi=180, facecolor="white", bbox_inches="tight")
    fig.savefig(preview / f"{stem}.pdf", facecolor="white", bbox_inches="tight")
    plt.close(fig)


def step_plot(preview: Path, episodes, data):
    fig, axes = plt.subplots(3, 2, figsize=(12.8, 8.8), sharey=True)
    for i, ep in enumerate(episodes):
        for j, stage in enumerate(STAGES):
            ax = axes[i, j]
            for version in VERSIONS:
                d = data[(ep, version, stage)]
                ax.step(d["frame_index"], command(d), where="post", color=COLORS[version],
                        linewidth={2: 3.5, 3: 2.2, 4: 1.4}[version],
                        linestyle={2: "-", 3: "--", 4: ":"}[version], label=f"V{version} {stage}")
            start, end = EXPECTED[i]
            ax.axvspan(start, end + 1, color="#daece7", alpha=.5, zorder=-1)
            ax.set(ylim=(-.14, 1.28), yticks=[0, 1], xlabel="Frame index")
            ax.set_title(f"Episode {i + 1:02d} / {stage}\nClosed {start}–{end} (inclusive); V2/V3/V4 coincide", fontsize=10)
            ax.grid(alpha=.18)
            ax.legend(loc="center right", fontsize=8.2)
            if j == 0:
                ax.set_ylabel("HumanEgo grasp\n0 = open, 1 = closed")
    fig.suptitle("Binary gripper command retained in raw and smoothed exports", fontsize=15, y=1.01)
    fig.tight_layout(h_pad=1.5, w_pad=2)
    save_figure(fig, preview, "binary_gripper_steps")


def path_plot(preview: Path, episodes, data):
    fig = plt.figure(figsize=(14, 6.0))
    handles = []
    for i, ep in enumerate(episodes):
        ax = fig.add_subplot(1, 3, i + 1, projection="3d")
        all_xyz = []
        for version in VERSIONS:
            for stage in STAGES:
                d = data[(ep, version, stage)]
                xyz = d["position_camera_m"].copy()
                xyz[~d["position_valid"]] = np.nan
                all_xyz.append(xyz)
                line, = ax.plot(*xyz.T, color=COLORS[version],
                                linestyle="--" if stage == "raw" else "-",
                                linewidth=1.0 if stage == "raw" else 1.7,
                                alpha=.55 if stage == "raw" else .95,
                                label=f"V{version} {stage}")
                if i == 0:
                    handles.append(line)
        points = np.concatenate(all_xyz)
        good = points[np.isfinite(points).all(axis=1)]
        center = (good.min(axis=0) + good.max(axis=0)) / 2
        half = max((good.max(axis=0) - good.min(axis=0)).max() / 2 * 1.08, .02)
        for setter, c in zip((ax.set_xlim, ax.set_ylim, ax.set_zlim), center):
            setter(c - half, c + half)
        ax.set_box_aspect((1, 1, 1))
        ax.set(xlabel="Camera X (m)", ylabel="Camera Y (m)", zlabel="Camera Z (m)",
               title=f"Episode {i + 1:02d}")
        ax.tick_params(labelsize=7.5, pad=1)
        ax.view_init(elev=23, azim=-61)
    fig.suptitle("Preserved V2/V3/V4 trajectories in the ZED camera frame", fontsize=15, y=.99)
    fig.text(.5, .12, "V2 and V3 XYZ overlap; V4 uses IP/DIP midpoint. All checked pose arrays match their original exports exactly.",
             ha="center", fontsize=9)
    fig.legend(handles, [h.get_label() for h in handles], ncol=6,
               loc="lower center", bbox_to_anchor=(.5, .018), fontsize=9)
    fig.subplots_adjust(left=.025, right=.97, bottom=.24, top=.87, wspace=.1)
    save_figure(fig, preview, "preserved_xyz_paths")


def make_html(preview: Path, reports):
    rows = []
    for i, ep in enumerate(reports):
        for variant in ep["variants"]:
            ranges = ", ".join(f"{a}–{b}" for a, b in variant["closed_frame_intervals_inclusive"])
            rows.append(f"<tr><td>{i+1:02d}</td><td>V{variant['version']}</td><td>{variant['stage']}</td>"
                        f"<td>{ep['frames']}</td><td>{ranges}</td><td>{variant['closed_frames']}</td><td>逐字节一致</td></tr>")
    page = """<!doctype html><html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>HumanEgo V2/V3/V4 二值夹爪</title>
<style>body{font:16px/1.55 system-ui,sans-serif;color:#20303c;background:#f4f6f8;margin:0}main{max-width:1260px;margin:32px auto;padding:0 24px 48px}h1{font-size:27px;margin-bottom:12px}p{max-width:1050px}.card{background:white;border:1px solid #dde4e9;border-radius:12px;padding:20px;margin:20px 0}.card img{width:100%;display:block}a{color:#27629a}table{border-collapse:collapse;width:100%;font-size:14px}th,td{padding:8px 10px;border-bottom:1px solid #e6ebef;text-align:left}th{background:#f3f6f8}.scroll{overflow:auto}.badge{display:inline-block;background:#e0f2eb;padding:4px 10px;border-radius:6px;color:#126743}</style>
</head><body><main><h1>V2 / V3 / V4：HumanEgo 二值夹爪</h1>
<p><span class="badge">grasp = 1 闭合 · grasp = 0 张开</span> 原始版与平滑版均只输出 0/1。<code>gripper_open_fraction = 1 − grasp</code>，方向与 grasp 相反。机械臂位置和姿态保持原对应版本的输出，开合指令不新增连续值或平滑。</p>
<div class="card"><h2>三个片段的夹爪指令</h2><p>每个面板的 V2/V3/V4 曲线完全重合；阴影标出闭合帧区间。raw 与 smoothed 的二值指令一致。</p><img src="binary_gripper_steps.png" alt="三个片段，raw与smoothed均为HumanEgo二值夹爪指令。0张开，1闭合。"><p><a href="binary_gripper_steps.png">PNG</a> · <a href="binary_gripper_steps.pdf">PDF</a></p></div>
<div class="card"><h2>保留原位置与姿态</h2><p>XYZ 位于 ZED 相机坐标系，单位米。V2/V3 的位置定义一致，因此其轨迹重合；V4 使用拇指 IP 和食指 DIP 的 3D 中点。二值重处理前后，各版本各阶段的 XYZ、旋转、四元数、RPY、变换及动作姿态列均逐字节一致。</p><img src="preserved_xyz_paths.png" alt="三个片段V2V3V4的原始和平滑XYZ轨迹，本次开合改为二值后位置和姿态完整保留。"><p><a href="preserved_xyz_paths.png">PNG</a> · <a href="preserved_xyz_paths.pdf">PDF</a></p></div>
<div class="card"><h2>导出核对</h2><div class="scroll"><table><thead><tr><th>片段</th><th>版本</th><th>阶段</th><th>帧数</th><th>闭合帧（含端点）</th><th>闭合帧数</th><th>位置/姿态</th></tr></thead><tbody>ROWS</tbody></table></div><p><a href="visualization_manifest.json">核验及图像 SHA-256</a></p></div>
<p>这些输出仍为相机坐标系中的虚拟夹爪轨迹。图像用于比较二值指令与已保留的轨迹，不代表完成真机 TCP 或机器人基座标定。</p>
</main></body></html>""".replace("ROWS", "\n".join(rows))
    (preview / "index.html").write_text(page, encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path, default=Path("new_data/wilor_binary_gripper_v2_v3_v4"))
    parser.add_argument("--source-root", type=Path, default=Path("new_data"))
    args = parser.parse_args()
    episodes, data, reports, inputs = collect(args.output_root, args.source_root)
    preview = args.output_root / "preview"
    preview.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.titleweight": "normal",
                         "pdf.fonttype": 42, "ps.fonttype": 42})
    step_plot(preview, episodes, data)
    path_plot(preview, episodes, data)
    make_html(preview, reports)
    files = {p.name: digest(p) for p in sorted(preview.iterdir()) if p.is_file() and p.name != "visualization_manifest.json"}
    report = {"status": "passed", "command_definition": "HumanEgo grasp: 1=closed, 0=open; open_fraction=1-grasp",
              "all_six_variants_share_identical_binary_commands_per_episode": True,
              "all_checked_pose_array_bytes_unchanged": True,
              "episodes": reports, "input_sha256": inputs, "output_sha256": files}
    (preview / "visualization_manifest.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({"status": "passed", "preview": str(preview), "frames": sum(e["frames"] for e in reports)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
