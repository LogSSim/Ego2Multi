#!/usr/bin/env python3
"""Package the two Oct22 n_v2 flange trajectories and hand visualizations."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import shutil
import zipfile


ROOT = Path(__file__).resolve().parents[1]
BATCH = ROOT / "our_data/20261022"
SOURCE = BATCH / "n_v2"
PREVIEW = BATCH / "replay_preview"
WORK = BATCH / "replay_upload"
ROOT_NAME = "20261022_replay_2"
OUT = WORK / ROOT_NAME
ARCHIVE = WORK / f"{ROOT_NAME}.zip"
EPISODES = (
    "episode_20261022_114108_396046_9dc3d2",
    "episode_20261022_114120_292045_c032b4",
)


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def copy(path: Path, target: Path) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(path, target)


def main() -> None:
    if OUT.exists():
        shutil.rmtree(OUT)
    if ARCHIVE.exists():
        ARCHIVE.unlink()
    OUT.mkdir(parents=True)

    copy(BATCH / "calibration/zed_20261022_113447_416957/extrinsics_zed.yaml",
         OUT / "calibration/extrinsics_zed.yaml")
    copy(SOURCE / "README.md", OUT / "processing_n_v2_README.md")
    copy(SOURCE / "processing_report.json", OUT / "processing_report.json")
    copy(PREVIEW / "manifest.json", OUT / "videos/manifest.json")

    # Preserve the old replay layout: trajectory_01_* and trajectory_02_*.
    rows = []
    for number, episode in enumerate(EPISODES, 1):
        source_robot = SOURCE / "robot_trajectories" / episode
        source_camera = SOURCE / "camera_trajectories" / episode
        target = OUT / f"trajectory_{number:02d}_{episode}"
        for stem, source in (
            ("robot_n_v2_smoothed", source_robot),
            ("robot_n_v2_raw", source_robot),
            ("wilor_n_v2_smoothed", source_camera),
            ("wilor_n_v2_raw", source_camera),
        ):
            for suffix in (".npz", ".csv", ".json", "_summary.json", "_xarm_mm_rad.csv"):
                path = source / f"{stem}{suffix}"
                if path.exists():
                    copy(path, target / path.name)
        summary = json.loads((source_robot / "robot_n_v2_smoothed_summary.json").read_text())
        rows.append({
            "number": number,
            "episode": episode,
            "directory": target.name,
            "frames": int(summary["frames"]),
            "valid_frames": int(summary["valid_frames"]),
            "switch_frames": [int(e["frame_index"]) for e in summary["events"]],
            "next_pose_source_frames": [int(e["source_frame_index"]) for e in summary["events"]],
            "max_flange_step_mm": float(summary["max_flange_step_mm"]),
            "max_flange_rotation_step_deg": float(summary["max_flange_rotation_step_deg"]),
            "grasp": "0=open,1=closed",
        })

        copy(BATCH / "work_v6/episodes" / episode / "hand_pose_wilor_official_zed_left.mp4",
             OUT / "videos/hand" / f"episode_{number:02d}_hand_wilor.mp4")
        copy(PREVIEW / f"episode_{number:02d}_skeletons.mp4",
             OUT / "videos/skeleton" / f"episode_{number:02d}_skeletons.mp4")
        copy(PREVIEW / f"episode_{number:02d}_skeletons.webm",
             OUT / "videos/skeleton" / f"episode_{number:02d}_skeletons.webm")
        copy(PREVIEW / f"poster_{number:02d}.jpg",
             OUT / "videos/posters" / f"episode_{number:02d}.jpg")

    for name in ("all_skeletons.mp4", "all_skeletons.webm", "poster.jpg"):
        copy(PREVIEW / name, OUT / "videos" / name)

    loader = '''#!/usr/bin/env python3
"""Read-only loader for the two Oct22 n_v2 trajectories. No hardware access."""
from pathlib import Path
import hashlib, json
import numpy as np

ROOT = Path(__file__).resolve().parent

def load_trajectory(number=1, smoothed=True):
    manifest = json.loads((ROOT / "manifest.json").read_text())
    if type(number) is not int or not 1 <= number <= len(manifest["trajectories"]):
        raise ValueError("number must be 1 or 2")
    row = manifest["trajectories"][number - 1]
    filename = "robot_n_v2_smoothed.npz" if smoothed else "robot_n_v2_raw.npz"
    path = ROOT / row["directory"] / filename
    expected = manifest["files"][str(path.relative_to(ROOT))]["sha256"]
    if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
        raise ValueError("trajectory SHA-256 mismatch")
    with np.load(path, allow_pickle=False) as z:
        data = {key: z[key].copy() for key in z.files}
    if not data["valid"].all() or not np.isfinite(data["T_base_flange"]).all():
        raise ValueError("trajectory contains invalid targets")
    if not np.isin(data["grasp_state"], [0, 1]).all():
        raise ValueError("gripper is not binary")
    return data

if __name__ == "__main__":
    for i in range(1, 3):
        d = load_trajectory(i)
        print(json.dumps({"number": i, "frames": len(d["frame_index"]),
                          "reference": "robot base -> xArm7 link_eef flange",
                          "xyz_unit": "m", "rpy_unit": "rad", "grasp": "0=open,1=closed"}))
'''
    (OUT / "read_trajectories.py").write_text(loader)
    (OUT / "read_trajectories.py").chmod(0o755)

    readme = """# 20261022 两条 n_v2 replay 轨迹和手部视频

远程目录：`/home/operator/Ego/Process_Ego/20261022_replay_2`。

本包按历史 replay 发布格式组织为 `trajectory_01_*` 和 `trajectory_02_*`。每个目录含机器人 base 下 xArm7 `link_eef` 法兰目标，以及相机坐标系的 WiLoR n_v2 目标；同时保留 raw 和 smoothed 两种版本。

`videos/hand/` 是 WiLoR 手部结果视频；`videos/skeleton/` 是每一帧的四联屏骨架视频；右下显示 WiLoR+深度融合骨架、n_v2 姿态轴和轨迹，左下显示 Sapiens2-1B 2D 骨架。`videos/all_skeletons.mp4` 是两段连续视频。

n_v2 的切换帧规则是两个方向都取下一帧的有效同状态位姿：0→1 取下一闭合帧，1→0 取下一打开帧；夹爪信号和时间戳仍在原切换帧。夹爪为二值：0=打开、1=闭合。

机器人文件的 XYZ 单位为米，RPY 单位为弧度，四元数顺序为 xyzw；`*_xarm_mm_rad.csv` 的 XYZ 为毫米、姿态仍为弧度。目标已经是 robot base 下的法兰位姿，不能再次叠加相机外参或工具长度。

读取和哈希校验：

```bash
python read_trajectories.py
```

`manifest.json`、`SHA256SUMS.txt` 和 `videos/manifest.json` 记录文件完整性及视频逐帧验证。视频源帧数为 106 和 110，15 fps；总计 216 帧。没有发送机械臂指令。
"""
    (OUT / "README.md").write_text(readme)

    # Manifest excludes itself to avoid a circular digest; SHA256SUMS covers all files.
    files = {}
    for path in sorted(OUT.rglob("*")):
        if path.is_file() and path.name not in {"manifest.json", "SHA256SUMS.txt"}:
            files[str(path.relative_to(OUT))] = {"bytes": path.stat().st_size, "sha256": sha(path)}
    manifest = {
        "schema_version": 2,
        "release": ROOT_NAME,
        "hand": "left",
        "method": "Sapiens2-1B 2D + ZED depth translation; WiLoR ViT-H/16 pose; n_v2 next-frame switch",
        "coordinate_frame": "robot_base",
        "target_reference": "xArm7 link_eef flange",
        "trajectory_count": 2,
        "frames": 216,
        "source_fps": 15,
        "grasp": "0=open,1=closed",
        "trajectories": rows,
        "videos": {
            "hand": ["videos/hand/episode_01_hand_wilor.mp4", "videos/hand/episode_02_hand_wilor.mp4"],
            "skeleton": ["videos/skeleton/episode_01_skeletons.mp4", "videos/skeleton/episode_02_skeletons.mp4"],
            "combined_skeleton": "videos/all_skeletons.mp4",
        },
        "robot_commands_sent": False,
        "files": files,
    }
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n")
    all_files = [p for p in sorted(OUT.rglob("*")) if p.is_file()]
    (OUT / "SHA256SUMS.txt").write_text("".join(f"{sha(p)}  {p.relative_to(OUT).as_posix()}\n" for p in all_files))

    with zipfile.ZipFile(ARCHIVE, "w", compression=zipfile.ZIP_DEFLATED) as z:
        for path in sorted(OUT.rglob("*")):
            if path.is_file():
                z.write(path, ROOT_NAME + "/" + path.relative_to(OUT).as_posix())
        assert z.testzip() is None
    print(json.dumps({"status": "packaged", "directory": str(OUT), "archive": str(ARCHIVE),
                      "archive_bytes": ARCHIVE.stat().st_size, "archive_sha256": sha(ARCHIVE),
                      "files": len(all_files), "frames": 216}, indent=2))


if __name__ == "__main__":
    main()
