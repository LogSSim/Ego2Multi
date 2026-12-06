# 运行与文件契约

本文件描述旧版基础处理器与历史距离约束分支的输入/输出契约。当前已选主方案为 [ours_hawor_pinch_v1](ours-hawor-pinch.md)；旧处理器输出的同名 `ours` 不含 HaWoR 捏取姿态，需按新配方组合和另建版本。

从仓库运行 `python scripts/run_skill_marker.py --config /absolute/path/config.json`。先用 `--validate-config` 检查路径。配置字段：

```json
{
  "raw_root": "/absolute/path/to/capture_batch",
  "output": "/absolute/path/to/new_marker_output",
  "python": "/absolute/path/to/preours/.egoforce_env/bin/python",
  "convert_python": "/absolute/path/to/python_with_h5py",
  "wilor_python": "/absolute/path/to/preours/.egoforce_env/bin/python",
  "sapiens_python": "/absolute/path/to/preours/.sapiens2_runtime/bin/python",
  "workers": 4,
  "primary_marker_id": 0,
  "backup_marker_id": 1,
  "marker_size_m": 0.1,
  "close_threshold": 0.9,
  "reopen_threshold": 1.0
}
```

这些 ID/尺寸/阈值是当前演示的示例，换场景重新核对。当前录制的 marker 字典为 AprilTag36h11；双 marker 必须相对桌面固定。先用已标定双目检查实际 ID、尺寸量级，不能仅看文件夹名。转换器保留所有 HDF5 字段，并逐帧重载验证 NPZ；骨架适配仅验证左手与同分辨率已校正双目。

`raw_root/_transfer/source_inventory.json` 固定输入名单；`processing_gate.json` 需 `status=ready`，`verified_episodes` 等于完整批次；`ready_manifest.json` 为每个 episode 提供 HDF5 SHA256，且对应原件旁有 `.transfer_verified.json`。缺 gate 时程序只等待，不提取骨架。不同来源格式需显式适配校验入口。

骨长 bootstrap 从本批前三条 head 演示依次尝试，使用实际 WiLoR/Sapiens 观测估计并固定于本批；记录双目尺度支持率，支持不足时记录 MANO 先验限制。失败不生成假的观测。CPU 转换和几何可多路运行，重型 GPU 子进程互斥并在退出后释放显存。

输出布局：

- `converted/episode_*`：无损帧缓存。
- `geometry/episode_*/{head,fix}/geometry.npz`：各角色兼容几何、双 marker 关系、来源与位姿来源码（0无效、1主marker、2备用转换、3已验证固定外参）。
- `hand/{head,fix}/episode_*`：各自独立骨架和相机系动作。
- `data/{head,fix}/{normal,ours}/episode_*`：动作 NPZ/CSV、RGB-D NPZ、有效性与处理报告。normal 保留 marker raw 和 smoothed；ours 保留 XYZ 修复及未解帧掩码。像素训练数组为180×320 RGB；原分辨率原件仍保留。
- `targets/episode_*`：DINO/SAM2 mask、深度点、marker系柠檬表面参考与圈内桌面平面中心。表面参考不是物体隐藏中心或精确接触点；散布过大拒绝优化。
- `viewer/{role}/episode_*/index.html`：左右目 raw/normal/ours 视频、3D交互、距离曲线；`comparison.jpg` 为抽查拼图。
- `index.html`：下拉选择采集条目、fix/head 相机和点云/视频，在同页查看；支持上一条/下一条和 `?episode=32&camera=fix&view=pointcloud`（episode 从0计数）。状态轮询保留当前选择与播放进度。单独点云页也提供条目和相机选择。
- `pointcloud/{role}/episode_*/viewer.html`：沿用旧点云查看器的旋转、平移、缩放、逐帧播放、当前相机/固定 marker 视角、手部测量点隐藏，以及 raw/normal/ours 骨架、轨迹和合成夹爪。`validation.json` 记录每帧原始 RGB 对应、反投影误差、掩码映射和资产哈希；`pointcloud_status.json` 独立记录补建进度。
- `status.json`、`receipts/`、`logs/`、`failures/`：后台状态和逐阶段证据。`needs_review` 或失败不算通过，不隐藏删除帧。

历史距离 XYZ 修复参数：回退容差10µm（允许相等），连续帧间隔≤120ms、桥接≤1s、单点改变量≤8cm。约束冲突或没有可靠端点时保留真实轨迹、标记未解决并排除动作有效性，不能为凑成功静默放宽。普通版及骨架不修改。新主方案的 2 cm 则是高斯平滑单点最大位移，不是该回退阈值。

服务静态输出目录即可查看，绑定127.0.0.1；端口以当次任务可用值为准。重跑同方法会核对收据；改变算法/标定/配置用新输出目录。不能用替换旧哈希的方式伪造缓存身份。

骨架与图像产出后，用配置中有 h5py 的 `convert_python` 执行 `scripts/skill_marker_pointcloud.py --output /absolute/path/to/marker_output --workers 4`。可先加 `--episode <name>` 验收一条，再后台补齐全批；已验收的点云会校验哈希后复用。默认每帧最多12000个手部附近点和6000个场景点，确定性采样，保留采样源像素。点云颜色来自原始 RGB；normal/ours 的 LaMa 与夹爪 RGB 只作独立二维预览。保存的180×320去手掩码用最近邻对应到原分辨率测量像素。marker 有效时用 `inverse(T_camera_marker)` 转同一桌面系，无效的 head 帧保留相机坐标并隐藏 marker 系动作。

代码：`scripts/skill_marker_geometry.py`、`skill_marker_repair.py`、`skill_marker_visual.py`、`run_skill_marker.py`。改算法后运行 `python -m unittest discover -s scripts -p test_skill_marker.py -v`；用真实录制先检查首条，再让批处理继续。每阶段失败独立记录，不让失败 episode 污染其余缓存。
