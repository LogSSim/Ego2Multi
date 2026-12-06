#!/usr/bin/env python3
"""Package three existing Oct19 flange trajectories; no hardware access."""
from __future__ import annotations

import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shutil
import zipfile

import numpy as np
from scipy.spatial.transform import Rotation

REPO = Path(__file__).resolve().parents[1]
BATCH = REPO / "our_data/20261019"
ROOT_NAME = "20261019_replay_3"
DESTINATION = "/home/operator/Ego/Process_Ego/" + ROOT_NAME
EPISODES = (
    "episode_20261019_173445_436125_02687f",
    "episode_20261019_173531_368467_4b76c3",
    "episode_20261019_173404_234685_bf288b",
)


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, data):
    Path(path).write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n")


LOADER = '''#!/usr/bin/env python3
"""Read-only flange data reader. Does not connect to or command devices."""
from pathlib import Path
import hashlib
import json
import numpy as np

ROOT = Path(__file__).resolve().parent

def load_trajectory(number=1):
    manifest = json.loads((ROOT / "manifest.json").read_text())
    if type(number) is not int or not 1 <= number <= len(manifest["trajectories"]):
        raise ValueError("number must be 1, 2 or 3")
    row = manifest["trajectories"][number - 1]
    path = ROOT / row["directory"] / "robot_v6_smoothed.npz"
    expected = manifest["files"][str(path.relative_to(ROOT))]["sha256"]
    if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
        raise ValueError("Trajectory SHA-256 changed")
    with np.load(path, allow_pickle=False) as archive:
        data = {key: archive[key].copy() for key in archive.files}
    if not data["valid"].all() or not np.isfinite(data["T_base_flange"]).all():
        raise ValueError("Trajectory contains invalid targets")
    if not np.isin(data["grasp_state"], [0, 1]).all():
        raise ValueError("Gripper is not binary")
    if not np.all(np.diff(data["time_s"]) > 0):
        raise ValueError("Source times are not strictly increasing")
    return data

if __name__ == "__main__":
    for number in (1, 2, 3):
        data = load_trajectory(number)
        print(json.dumps(dict(number=number, frames=len(data["time_s"]),
            duration_s=float(data["time_s"][-1]), reference="base -> link_eef flange",
            xyz_unit="m", rpy_unit="rad", grasp="0=open,1=closed")))
'''


def main():
    out = BATCH / "replay_upload" / ROOT_NAME
    if out.exists():
        raise FileExistsError(out)
    out.mkdir(parents=True)
    calibration = BATCH / "calibration/derived/zed_20261019_23poses/extrinsics_zed.yaml"
    (out / "calibration").mkdir()
    shutil.copy2(calibration, out / "calibration/extrinsics_zed.yaml")
    shutil.copy2(__file__, out / "package_oct19_replay_3.py")
    shutil.copy2(REPO / "scripts/prepare_oct19_robot_trajectories.py", out / "prepare_oct19_robot_trajectories.py")
    geometry_report = json.loads((REPO / "our_data/robot_act_20261014/conversion_report.json").read_text())
    geometry = {key: geometry_report[key] for key in (
        "T_flange_pinch_open", "T_flange_pinch_closed", "gripper_sdk_open", "gripper_sdk_closed", "gripper_geometry")}
    write_json(out / "tool_geometry.json", geometry)
    (out / "read_trajectories.py").write_text(LOADER)
    trajectories = []
    for number, episode in enumerate(EPISODES, 1):
        source = BATCH / "robot_trajectories" / episode
        target = out / f"trajectory_{number:02d}_{episode}"
        target.mkdir()
        for suffix in (".npz", ".csv", ".json", "_summary.json"):
            shutil.copy2(source / ("robot_v6_smoothed" + suffix), target)
        with np.load(target / "robot_v6_smoothed.npz", allow_pickle=False) as z:
            d = {k: z[k].copy() for k in z.files}
        n = len(d["frame_index"])
        assert d["valid"].all() and np.isfinite(d["T_base_flange"]).all()
        assert np.all(np.diff(d["frame_index"]) == 1)
        assert np.all((np.diff(d["time_s"]) > 0) & (np.diff(d["time_s"]) < .2))
        assert np.isin(d["grasp_state"], [0, 1]).all()
        np.testing.assert_array_equal(d["gripper_sdk_position"], 850 * (1-d["grasp_state"].astype(np.int64)))
        np.testing.assert_allclose(d["T_base_flange"][:, :3, 3], d["position_base_m"], atol=1e-12, rtol=0)
        np.testing.assert_allclose(Rotation.from_euler("xyz", d["rpy_xyz_unwrapped_rad"]).as_matrix(),
                                   d["T_base_flange"][:, :3, :3], atol=2e-12, rtol=0)
        np.testing.assert_allclose(d["T_base_flange"] @ d["T_flange_pinch"],
                                   d["T_base_zed"] @ d["T_camera_gripper"], atol=2e-12, rtol=0)
        np.testing.assert_allclose(d["time_s"],
            (d["zed_image_timestamp_ns"]-d["zed_image_timestamp_ns"][0])*1e-9, atol=0, rtol=0)
        meta = json.loads(str(d["metadata_json"]))
        assert meta["camera_extrinsics_sha256"] == digest(calibration)
        states = d["grasp_state"]
        changes = np.flatnonzero(np.diff(states)) + 1
        np.testing.assert_array_equal(states[np.r_[0, changes]], [0, 1, 0])
        assert not any("fallback" in str(s).lower() for s in d["position_source"])
        # Explicit mm/radian export for SDK-oriented consumers. This is data only.
        csv_path = target / "xarm_flange_mm_rad.csv"
        with csv_path.open("w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["frame_index", "time_s", "x_mm", "y_mm", "z_mm", "roll_rad", "pitch_rad", "yaw_rad",
                             "grasp_state", "gripper_sdk_position"])
            for i in range(n):
                writer.writerow([int(d["frame_index"][i]), float(d["time_s"][i]),
                    *(d["position_base_m"][i]*1000), *d["rpy_xyz_unwrapped_rad"][i],
                    int(states[i]), int(d["gripper_sdk_position"][i])])
        with csv_path.open() as f:
            rows = list(csv.DictReader(f))
        values = np.array([[float(row[k]) for k in ("x_mm", "y_mm", "z_mm", "roll_rad", "pitch_rad", "yaw_rad")]
                           for row in rows])
        np.testing.assert_allclose(values[:, :3]/1000, d["position_base_m"], atol=1e-15, rtol=0)
        np.testing.assert_array_equal(values[:, 3:], d["rpy_xyz_unwrapped_rad"])
        summary = json.loads((target / "robot_v6_smoothed_summary.json").read_text())
        trajectories.append(dict(number=number, episode=episode, directory=target.name, frames=n,
            valid_frames=n, duration_s=float(d["time_s"][-1]), fallback_frames=0,
            gripper_switch_frame_indices=d["frame_index"][changes].tolist(),
            max_flange_step_mm=summary["max_flange_step_mm"],
            max_flange_rotation_step_deg=summary["max_flange_rotation_step_deg"],
            source_npz_sha256=digest(source / "robot_v6_smoothed.npz")))

    readme = f'''# 20261019 三条 V6 平滑法兰轨迹

远程目录：`{DESTINATION}`。共 3 条、{sum(t['frames'] for t in trajectories)} 帧，全部有效、无 WiLoR-only fallback，均有完整 0→1→0。
按完整有效、完整开闭开、无 fallback 筛选后，按 max(最大位移/50mm, 最大转角/30°) 升序选前三。

| 编号 | episode | 帧数 | 最大相邻位移 mm | 最大相邻转角 ° |
| --- | --- | ---: | ---: | ---: |
'''
    for t in trajectories:
        readme += f"| {t['number']} | {t['episode']} | {t['frames']} | {t['max_flange_step_mm']:.3f} | {t['max_flange_rotation_step_deg']:.3f} |\n"
    readme += '''
## 读取数据

每个 `trajectory_0*` 目录中的 `robot_v6_smoothed.npz` / CSV / JSON 是原生成文件的逐字节复制。
`read_trajectories.py` 可只读验证并加载，不导入 SDK、不连接设备：

```bash
python read_trajectories.py
```

Python 中 `from read_trajectories import load_trajectory; d = load_trajectory(1)`。
使用 `d['T_base_flange'] [N,4,4]`、`time_s [N]`、`grasp_state [N]`；或
`d['action_base_xyz_rpy_closure'] [N,7]`，列为 XYZ米、展开RPY弧度、二值closure。
旋转矩阵是首选姿态表示；四元数顺序 xyzw，RPY 为 SciPy 小写 `xyz` 外旋，与 xArm roll/pitch/yaw 对应，
即 `R=Rz(yaw) @ Ry(pitch) @ Rx(roll)`，不是旋转向量/轴角。

另外提供 `xarm_flange_mm_rad.csv`：XYZ **毫米**、RPY **弧度**，方便 SDK 消费者使用 `is_radian=True`。
CSV 带列名、帧号和时间，不能把整行作为六维位姿。二值夹爪 **0=打开 / 1=闭合**，SDK **850=打开 / 0=闭合**。
CSV 只做单位换算，未重新平滑、插值、缩放、删帧或修改姿态。采集约15Hz，保留原时间戳；真机到位耗时不等于采集时间。
第二、三条轨迹的 yaw 跨 ±π；便捷CSV使用展开角，可能超出 [-π,π]。原始CSV则保留原wrapped角。
不能把展开角截断到范围内，也不能用RPY逐分量差判定几何转角或跨界线性插值；下游优先使用旋转矩阵/SO(3)。

## 目标参考和 replay 接口

目标已经是 **robot base 下 xArm7 `link_eef` 法兰绝对位姿**，不是相机点，也不是爪尖/TCP。
`T_base_flange = T_base_zed @ T_camera_gripper @ inverse(T_flange_pinch(grasp))`。
下游不能再次应用相机外参或夹爪长度；若使用控制器笛卡尔目标，须核对所用 TCP/world offset 与法兰参考一致。
本包不修改或清零控制器 offset。

远程现有 `Robot_rw/HumanEgo_replay/run_version_replay.sh --version v6` 仍绑定旧三段数据和旧外参。
其 `wilor_v6_source.py` 还要求历史 V5 依赖/激活收据/右手骨架，**本包不符合该旧 source schema**；
仅传 `--input-root` 不能直接加载本包。本次只交付轨迹数据和读取器，未改动旧 replay 代码或活动目录。
这些不是已完成 IK 的关节路径或旧 `catalog.json`；接入 replay 应直接消费本包的法兰矩阵/XYZ-RPY及二值夹爪，
从当次真实关节反馈规划，保留原执行确认。未查询硬件，未执行机械臂或夹爪运动。

## 方法和实际限制

操作手为左手；Sapiens2-1B 2D + 深度四锚点融合定位，WiLoR ViT-H/16 给姿态，沿用 V6 平滑和二值开合。
V6 仅在开合切换帧冻结指尖中点位姿，法兰仍因开闭工具长度不同而移动 **12.350191 mm**，姿态不变；下一帧恢复轨迹。
工具开/闭长度来自既有 URDF，见 `tool_geometry.json`，不是新增实测 TCP。

使用新 ZED 19518649 外参 `calibration/extrinsics_zed.yaml`，23个拟合姿态，1个独立验证姿态。
独立验证误差2.402mm/0.413°，状态保留 `insufficient_independent_poses`（未达3个独立验证姿态），没有将其改为 measured。
标定文件记录机械臂地址192.168.1.242；旧 replay 默认192.168.1.212，应以现场实际控制器为准。
轨迹尚未完成 IK 可达性、碰撞或真机验证，平滑指标不代表可直接执行。

`manifest.json` 记录格式、选择和文件哈希；`SHA256SUMS.txt` 可在上传后校验。
'''
    (out / "README.md").write_text(readme)
    files = {p.relative_to(out).as_posix(): dict(sha256=digest(p), bytes=p.stat().st_size)
             for p in sorted(out.rglob("*")) if p.is_file()}
    manifest = dict(schema_version=1, kind="oct19-v6-base-flange-trajectories", created_at_utc=datetime.now(timezone.utc).isoformat(),
        remote_directory=DESTINATION, trajectory_count=3, frames=sum(t['frames'] for t in trajectories),
        coordinate_frame="robot_base", target_reference="xArm7 link_eef flange", translation_unit="m", angle_unit="rad",
        csv_sdk_translation_unit="mm", csv_sdk_angle_unit="rad", quaternion_order="xyzw", rpy_convention="extrinsic xyz",
        gripper_convention="0=open,1=closed", gripper_sdk_open=850, gripper_sdk_closed=0,
        calibration_validation_status="insufficient_independent_poses", calibration_independent_validation_poses=1,
        old_replay_source_schema_compatible=False, contains_planned_joint_paths=False,
        hardware_connected=False, trajectories=trajectories, files=files)
    write_json(out / "manifest.json", manifest)
    all_files = [p for p in sorted(out.rglob("*")) if p.is_file()]
    (out / "SHA256SUMS.txt").write_text("".join(f"{digest(p)}  {p.relative_to(out).as_posix()}\n" for p in all_files))
    archive = out.with_suffix(".zip")
    with zipfile.ZipFile(archive, "x", compression=zipfile.ZIP_DEFLATED) as z:
        for p in sorted(out.rglob("*")):
            if p.is_file():
                z.write(p, ROOT_NAME + "/" + p.relative_to(out).as_posix())
        assert z.testzip() is None
    print(json.dumps(dict(directory=str(out), archive=str(archive), archive_sha256=digest(archive),
                         files=len(all_files)+1, frames=manifest["frames"], status="packaged"), indent=2))


if __name__ == "__main__":
    main()
