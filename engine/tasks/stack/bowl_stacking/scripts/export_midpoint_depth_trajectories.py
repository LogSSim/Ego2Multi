#!/usr/bin/env python3
"""Export camera-frame trajectories from verified midpoint-depth observations.

No inference, resampling, fallback, or hardware commands are performed.
Only XYZ differs among variants. WiLoR rotation and continuous opening remain
identical to the saved experiment, including the XYZ-smoothed alternatives.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[1]
VARIANTS = ("center_raw", "center_xyz_smoothed", "patch_raw", "patch_xyz_smoothed")


def load(path):
    with np.load(path, allow_pickle=False) as source:
        return {key: source[key].copy() for key in source.files}


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def plain(value):
    if isinstance(value, np.ndarray):
        return plain(value.tolist())
    if isinstance(value, np.generic):
        return plain(value.item())
    if isinstance(value, dict):
        return {key: plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [plain(item) for item in value]
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


def write_json(path, data):
    path.write_text(json.dumps(plain(data), ensure_ascii=False, indent=2, allow_nan=False) + "\n")


def relative_or_absolute(path):
    path = path.resolve()
    return str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path)


def segments(valid, time, max_gap):
    indices = np.flatnonzero(valid)
    if not len(indices):
        return
    cuts = np.flatnonzero((np.diff(indices) != 1) | (np.diff(time[indices]) > max_gap)) + 1
    for part in np.split(indices, cuts):
        yield part


def pose_encodings(position, rotation, valid, time, max_gap):
    n = len(time)
    transform = np.full((n, 4, 4), np.nan)
    quaternion = np.full((n, 4), np.nan)
    rpy = np.full((n, 3), np.nan)
    unwrapped = rpy.copy()
    transform[valid] = np.eye(4)
    transform[valid, :3, 3] = position[valid]
    transform[valid, :3, :3] = rotation[valid]
    for ids in segments(valid, time, max_gap):
        rotations = Rotation.from_matrix(rotation[ids])
        q = rotations.as_quat()
        if q[0, 3] < 0:
            q[0] *= -1
        for j in range(1, len(q)):
            if q[j] @ q[j - 1] < 0:
                q[j] *= -1
        quaternion[ids] = q
        rpy[ids] = rotations.as_euler("xyz")
        unwrapped[ids] = np.unwrap(rpy[ids], axis=0)
    return transform, quaternion, rpy, unwrapped


def validate_source(source):
    n = len(source["frame_index"])
    for name in ("frame_index", "timestamp_unix_ns", "zed_image_timestamp_ns"):
        if source[name].shape != (n,) or source[name].dtype.kind not in "iu":
            raise ValueError(f"Expected exact integer {name}")
    if not (np.diff(source["frame_index"]) > 0).all() or not (np.diff(source["zed_image_timestamp_ns"]) > 0).all():
        raise ValueError("Frame indices and ZED image timestamps must increase")
    expected_time = (source["zed_image_timestamp_ns"] - source["zed_image_timestamp_ns"][0]) * 1e-9
    np.testing.assert_allclose(source["time_s"], expected_time, rtol=0, atol=1e-12)
    if str(source["camera_name"]) != "zed_left" or str(source["hand"]) != "right" or bool(source["robot_base_calibrated"]):
        raise ValueError("Expected uncalibrated right-hand ZED-left camera targets")
    rotation_valid = source["rotation_valid"].astype(bool)
    rotation = source["orientation_matrix"]
    if rotation.shape != (n, 3, 3) or not np.isfinite(rotation[rotation_valid]).all():
        raise ValueError("Invalid declared source rotation")
    r = rotation[rotation_valid]
    np.testing.assert_allclose(r.transpose(0, 2, 1) @ r, np.broadcast_to(np.eye(3), r.shape), atol=1e-10)
    np.testing.assert_allclose(np.linalg.det(r), 1, atol=1e-10)
    aperture_valid = source["aperture_valid"].astype(bool)
    opened = source["gripper_open_fraction"]
    if not np.isfinite(opened[aperture_valid]).all() or not ((opened[aperture_valid] >= 0) & (opened[aperture_valid] <= 1)).all():
        raise ValueError("Invalid declared continuous opening")
    np.testing.assert_array_equal(source["gripper_closure_fraction"], 1 - opened)
    for method in ("center", "patch"):
        valid = source[f"{method}_valid"].astype(bool)
        for key in (f"{method}_xyz_m", f"{method}_xyz_smoothed_m"):
            xyz = source[key]
            if xyz.shape != (n, 3) or not np.isfinite(xyz[valid]).all() or not np.isnan(xyz[~valid]).all():
                raise ValueError(f"{key}: validity/NaN policy does not match source")


def export_variant(ep, source_path, source, source_meta, method, stage, out):
    variant = f"{method}_{stage}"
    n, time = len(source["frame_index"]), source["time_s"]
    xyz_field = f"{method}_xyz_m" if stage == "raw" else f"{method}_xyz_smoothed_m"
    xyz = source[xyz_field].copy()
    rotation = source["orientation_matrix"].copy()
    opened = source["gripper_open_fraction"].copy()
    closure = source["gripper_closure_fraction"].copy()
    position_valid = source[f"{method}_valid"].astype(bool).copy()
    rotation_valid = source["rotation_valid"].astype(bool).copy()
    aperture_valid = source["aperture_valid"].astype(bool).copy()
    valid = position_valid & rotation_valid
    action_valid = valid & aperture_valid
    max_gap = float(source_meta["max_gap_s"])
    transform, quaternion, rpy, unwrapped = pose_encodings(xyz, rotation, valid, time, max_gap)
    action7 = np.full((n, 7), np.nan)
    action10 = np.full((n, 10), np.nan)
    action7[action_valid] = np.c_[xyz[action_valid], unwrapped[action_valid], closure[action_valid]]
    action10[action_valid] = np.c_[xyz[action_valid], rotation[action_valid, :, :2].reshape(-1, 6), closure[action_valid]]
    reasons = []
    for i in range(n):
        labels = []
        if not position_valid[i]:
            labels.append(f"{method}:{source[f'{method}_status'][i]}")
        if not rotation_valid[i]:
            labels.append("invalid_wilor_rotation")
        if not aperture_valid[i]:
            labels.append("invalid_wilor_aperture")
        reasons.append(";".join(labels))
    metadata = dict(
        schema_version=1, episode=ep.name, variant=variant, frames=n, method=method, stage=stage,
        camera_name="zed_left", hand="right", translation_unit="m", angle_unit="rad",
        coordinate_frame="ZED-left optical camera: X right, Y down, Z forward",
        transform_convention="T_camera_gripper maps column-vector gripper coordinates to camera coordinates",
        source_comparison_file=relative_or_absolute(source_path), source_comparison_sha256=sha256(source_path),
        source_position_field=xyz_field,
        position_definition="Sapiens2 standard21 thumb-tip[4]/index-tip[8] pixel midpoint; sample aligned optical-Z at this midpoint and backproject with intrinsics",
        depth_policy=source_meta[f"{method}_policy"],
        position_smoothing_applied=stage != "raw", new_filter_applied_during_export=False,
        position_smoothing=("none" if stage == "raw" else "Reuse saved offline time-domain Gaussian XYZ, no second filtering"),
        position_smoothing_sigma_s=0.0 if stage == "raw" else float(source_meta["sigma_s"]),
        position_smoothing_support_s=0.0 if stage == "raw" else float(source_meta["support_s"]),
        position_smoothing_max_gap_s=max_gap,
        offline_future_frames_used=stage != "raw",
        orientation_source="Unchanged saved WiLoR raw virtual gripper rotation, identical for all four variants",
        aperture_source="Unchanged saved WiLoR continuous opening, identical for all four variants; not binary grasp",
        common_orientation_opening_file=source_meta["common_orientation_opening_file"],
        common_orientation_opening_sha256=source_meta["common_orientation_opening_sha256"],
        gripper_open_fraction_convention="0=closed, 1=open; dataset-relative geometric proxy, not calibrated jaw distance or contact probability",
        gripper_closure_fraction_convention="1-open_fraction; 0=open, 1=closed; action last dimension is continuous closure",
        rpy_convention="SciPy extrinsic xyz: R=Rz(yaw) Ry(pitch) Rx(roll); radians",
        quaternion_convention="xyzw, sign continuous within pose-valid segments, reset after invalid sample or >max_gap_s timestamp gap",
        rpy_unwrapped_convention="Unwrap each Euler component within the same pose-valid segments; matrices/quaternions preferred for rotation interpolation",
        valid_definition="valid=position_valid & rotation_valid; action_valid=valid & aperture_valid",
        transform_invalid_policy="Entire T_camera_gripper, quaternion and RPY are NaN where pose valid is false; independent position_camera_m/rotation_matrix/opening components are retained",
        action_invalid_policy="Entire 7D and 10D action rows are NaN where action_valid is false; no frame deletion, interpolation, fallback or forward filling",
        nan_serialization="NPZ NaN; CSV empty fields; JSON null",
        timestamp_serialization="NPZ integer arrays; CSV exact decimal integers; JSON strings for both nanosecond fields",
        timestamp_unix_ns_semantics="Preserved source Sapiens2 capture timestamp field; not substituted for the ZED SDK image timestamp",
        time_s_semantics="Elapsed seconds from first ZED SDK image_timestamp_ns",
        action_7d_order=["x_m", "y_m", "z_m", "roll_unwrapped_rad", "pitch_unwrapped_rad", "yaw_unwrapped_rad", "closure_fraction"],
        action_10d_order=["x_m", "y_m", "z_m", "R00", "R01", "R10", "R11", "R20", "R21", "closure_fraction"],
        robot_base_calibrated=False, actual_robot_commands_sent=False,
        robot_target_status="Camera-frame virtual targets only; no robot-base/TCP transform or physical gripper-range calibration",
        limitation="Numerical depth validity is not hand identity or grasp-center accuracy; the midpoint may sample object/background. XYZ smoothing does not correct a wrong surface.",
    )
    data = {key: source[key].copy() for key in ("frame_index", "timestamp_unix_ns", "zed_image_timestamp_ns", "time_s", "camera_matrix")}
    data.update(position_camera_m=xyz, rotation_matrix=rotation, T_camera_gripper=transform,
                quaternion_xyzw=quaternion, rpy_xyz_rad=rpy, rpy_xyz_unwrapped_rad=unwrapped,
                gripper_open_fraction=opened, gripper_closure_fraction=closure,
                position_valid=position_valid, rotation_valid=rotation_valid, aperture_valid=aperture_valid,
                valid=valid, action_valid=action_valid, invalid_reason=np.asarray(reasons),
                action_camera_xyz_rpy_closure=action7, action_camera_10d_closure=action10,
                uv_midpoint_px=source["uv_midpoint_px"].copy(), midpoint_2d_valid=source["midpoint_2d_valid"].copy(),
                raw_sampled_depth_m=source[f"{method}_depth_m"].copy(), sampling_status=source[f"{method}_status"].copy(),
                source_depth_array_sha256=source["source_depth_array_sha256"].copy(),
                camera_name=np.asarray("zed_left"), hand=np.asarray("right"), robot_base_calibrated=np.asarray(False),
                metadata_json=np.asarray(json.dumps(metadata, ensure_ascii=False)))
    stem = out / variant
    np.savez_compressed(stem.with_suffix(".npz"), **data)
    columns = ["frame_index", "timestamp_unix_ns", "zed_image_timestamp_ns", "time_s",
               "position_valid", "rotation_valid", "aperture_valid", "valid", "action_valid",
               "x_m", "y_m", "z_m"]
    columns += [f"R{r}{c}" for r in range(3) for c in range(3)]
    columns += ["qx", "qy", "qz", "qw", "roll_rad", "pitch_rad", "yaw_rad",
                "roll_unwrapped_rad", "pitch_unwrapped_rad", "yaw_unwrapped_rad",
                "gripper_open_fraction", "gripper_closure_fraction", "invalid_reason"]
    json_frames = []
    with stem.with_suffix(".csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(columns)
        for i in range(n):
            row = plain([data["frame_index"][i], data["timestamp_unix_ns"][i], data["zed_image_timestamp_ns"][i], time[i],
                         position_valid[i], rotation_valid[i], aperture_valid[i], valid[i], action_valid[i],
                         *xyz[i], *rotation[i].reshape(-1), *quaternion[i], *rpy[i], *unwrapped[i], opened[i], closure[i], reasons[i]])
            writer.writerow(row)
            record = dict(zip(columns, row))
            record["timestamp_unix_ns"] = str(int(data["timestamp_unix_ns"][i]))
            record["zed_image_timestamp_ns"] = str(int(data["zed_image_timestamp_ns"][i]))
            for key in ("position_camera_m", "rotation_matrix", "T_camera_gripper", "quaternion_xyzw",
                        "rpy_xyz_rad", "rpy_xyz_unwrapped_rad", "action_camera_xyz_rpy_closure", "action_camera_10d_closure"):
                record[key] = plain(data[key][i])
            json_frames.append(record)
    write_json(stem.with_suffix(".json"), dict(metadata=metadata, frames=json_frames))
    report = dict(variant=variant, frames=n, position_valid_frames=int(position_valid.sum()),
                  rotation_valid_frames=int(rotation_valid.sum()), aperture_valid_frames=int(aperture_valid.sum()),
                  valid_pose_frames=int(valid.sum()), action_valid_frames=int(action_valid.sum()),
                  invalid_position_frame_indices=data["frame_index"][~position_valid],
                  invalid_action_frame_indices=data["frame_index"][~action_valid],
                  source_position_field=xyz_field, source_comparison_sha256=metadata["source_comparison_sha256"],
                  output_sha256={suffix: sha256(stem.with_suffix(suffix)) for suffix in (".npz", ".csv", ".json")})
    return report


def readme(summary):
    lines = ["# 双指2D中点深度：WiLoR姿态与连续开合轨迹\n",
             "复用已核验的三段Sapiens2中点深度结果，共362帧，每段四套轨迹。没有重新推理或在导出时再次滤波。\n",
             "| 文件前缀 | 位置 | 朝向／开合 |", "|---|---|---|",
             "| `center_raw` | 2D中点单像素深度反投影原始XYZ | 全部使用相同WiLoR原始朝向与连续开合 |",
             "| `center_xyz_smoothed` | 同一单像素XYZ已保存的离线平滑值 | 同上，朝向和开合不平滑 |",
             "| `patch_raw` | 2D中点7×7邻域深度中位数反投影原始XYZ | 同上 |",
             "| `patch_xyz_smoothed` | 同一邻域XYZ已保存的离线平滑值 | 同上，朝向和开合不平滑 |\n",
             "标准21点中拇指尖4、食指尖8的像素均值作为中点，用对应ZED光学Z和内参反投影。单像素取最近整数像素；邻域要求完整7×7、至少20个有限0.2<Z<3米的样本、p90−p10≤4厘米。\n",
             "**姿态仍然是WiLoR，Sapiens2负责2D中点。** 开合是保存的WiLoR连续几何比例，不是0/1事件，也不是实际夹爪毫米宽度。`open_fraction`为0闭合／1张开，`closure_fraction=1-open_fraction`；动作末维使用连续closure。\n",
             "所有XYZ为ZED左目光学相机坐标，单位米，X向右、Y向下、Z向前。没有机器人基座/TCP变换或实际夹爪量程标定，不能把本文件解释为已经标定的真机指令。此次没有发送机器人动作。\n",
             "姿态矩阵为`T_camera_gripper`。四元数为xyzw，RPY为弧度、外旋xyz，`R=Rz(yaw) Ry(pitch) Rx(roll)`。四元数符号与unwrapped RPY在连续有效姿态段内保持一致；缺失或超过200ms时间间隔时重置。矩阵／四元数是推荐旋转表示，unwrapped RPY用于兼容导出。\n",
             "XYZ平滑复用已保存的离线高斯窗口：σ=100ms、前后300ms，不跨无效位置或超过200ms采样间隔；使用未来帧，改变运动时机。朝向与开合在四套文件中逐元素保持相同。\n",
             "**中点深度可以采到物体、桌面或背景。数值有效不等于真实手部／抓取中心位置正确，平滑不会修复表面选错。**\n",
             "## 有效性与缺失\n",
             "保留每段全部帧和原时间戳，不删帧、不插值、不用融合位置填补。`position_valid`、`rotation_valid`、`aperture_valid`分别描述三个组件；`valid=position_valid & rotation_valid`，`action_valid=valid & aperture_valid`。\n",
             "`position_camera_m`／`rotation_matrix`／开合保留各自组件。`valid=false`时整个`T_camera_gripper`、四元数和RPY为NaN；`action_valid=false`时完整7D/10D动作整行为NaN。`invalid_reason`说明失效原因。NPZ用NaN、CSV用空字段、JSON用null；两类纳秒时间戳在JSON中用字符串保留精度。\n",
             "| 片段 | 帧数 | 单像素位置有效 | 7×7位置有效 |", "|---|---:|---:|---:|"]
    for ep in summary["episodes"]:
        reports = {r["variant"]: r for r in ep["variants"]}
        lines.append(f"| {ep['episode'].split('_')[2]} | {ep['frames']} | {reports['center_raw']['position_valid_frames']} | {reports['patch_raw']['position_valid_frames']} |")
    lines += ["| 合计 | 362 | 359 | 359 |\n",
              "对应平滑版保持相同有效帧。单像素缺失为第二段第53、75、76帧；7×7缺失为第二段第75、76帧和第三段第82帧，帧号从0开始。\n",
              "## 文件与字段\n",
              "每段每套提供NPZ、CSV、JSON，共12套。NPZ保留矩阵与动作数组；CSV平铺XYZ、旋转矩阵、四元数、RPY、开合与有效性；JSON同时保留平铺列及完整矩阵／动作数组。`frame_index`是整数，`timestamp_unix_ns`保留原capture字段，`zed_image_timestamp_ns`是ZED SDK图像时刻，`time_s`由后者计算。\n",
              "7D动作顺序为`[x,y,z,roll_unwrapped,pitch_unwrapped,yaw_unwrapped,closure_fraction]`；10D为`[x,y,z,R00,R01,R10,R11,R20,R21,closure_fraction]`。`raw_sampled_depth_m`始终表示原始采样深度，平滑版实际Z以`position_camera_m[:,2]`为准。\n",
              "各段与总`summary.json`记录源比较NPZ SHA256、输出SHA256、有效数和缺失帧。元数据记录共用WiLoR朝向／开合文件及SHA。\n",
              "## 复现\n",
              "在HumanEgo目录运行：\n",
              "```bash\npython3 scripts/export_midpoint_depth_trajectories.py\n```\n",
              "需要numpy、scipy，以及已保存的`new_data/midpoint_depth_comparison/episode_*/midpoint_depth_comparison.npz`和对应`independent_qa.json`。导出不需要重新运行模型，也不需要原RGB／深度帧。"]
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-root", type=Path, default=ROOT / "new_data/midpoint_depth_comparison")
    parser.add_argument("--output-root", type=Path, default=ROOT / "new_data/midpoint_depth_trajectories")
    args = parser.parse_args()
    if args.input_root.resolve() == args.output_root.resolve():
        parser.error("Output must be separate from verified comparison inputs")
    qa_path = args.input_root / "independent_qa.json"
    qa = json.loads(qa_path.read_text())
    if qa["status"] != "passed":
        raise ValueError("Comparison source has no passing independent QA")
    source_paths = sorted(args.input_root.glob("episode_*/midpoint_depth_comparison.npz"))
    if not source_paths:
        parser.error("No midpoint-depth comparison inputs")
    args.output_root.mkdir(parents=True, exist_ok=True)
    episodes = []
    for path in source_paths:
        ep = path.parent
        qa_episode = next(item for item in qa["episodes"] if item["episode"] == ep.name)
        if sha256(path) != qa_episode["output_sha256"]:
            raise ValueError(f"Source changed since independent QA: {path}")
        source = load(path)
        source_meta = json.loads(str(source["metadata_json"]))
        validate_source(source)
        out = args.output_root / ep.name
        out.mkdir(parents=True, exist_ok=True)
        reports = [export_variant(ep, path, source, source_meta, method, stage, out)
                   for method in ("center", "patch") for stage in ("raw", "xyz_smoothed")]
        if sha256(path) != qa_episode["output_sha256"]:
            raise RuntimeError("Source changed during export")
        report = dict(episode=ep.name, frames=len(source["frame_index"]),
                      source_comparison_sha256=qa_episode["output_sha256"], variants=reports)
        write_json(out / "summary.json", report)
        episodes.append(report)
        print(f"{ep.name}: {len(source['frame_index'])} frames x 4 variants exported", flush=True)
    totals = {}
    for name in VARIANTS:
        variants = [next(r for r in ep["variants"] if r["variant"] == name) for ep in episodes]
        totals[name] = {key: sum(v[key] for v in variants) for key in ("frames", "position_valid_frames", "valid_pose_frames", "action_valid_frames")}
    summary = dict(schema_version=1, variants=list(VARIANTS), unique_source_frames=sum(e["frames"] for e in episodes),
                   total_variant_rows=4 * sum(e["frames"] for e in episodes), totals=totals, episodes=episodes,
                   source_independent_qa_file=relative_or_absolute(qa_path), source_independent_qa_sha256=sha256(qa_path),
                   rotation_and_opening="WiLoR raw R and continuous opening unchanged across every variant; only XYZ differs",
                   no_new_inference=True, no_new_temporal_filter_during_export=True,
                   robot_base_calibrated=False, actual_robot_commands_sent=False)
    write_json(args.output_root / "summary.json", summary)
    (args.output_root / "README.md").write_text(readme(summary))
    print(json.dumps(plain(dict(total_variant_rows=summary["total_variant_rows"], totals=totals)), indent=2))


if __name__ == "__main__":
    main()
