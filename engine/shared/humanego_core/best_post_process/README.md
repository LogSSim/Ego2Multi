# 黄色抓取物体辅助的轨迹过滤与平滑

这里实现一条独立的离线后处理链路：逐帧定位黄色球/柠檬 → 检测短时异常 → 时间插值/SO(3) 插值 → 有限幅度平滑 → 输出复核材料。

**当前处理范围：首次抓取循环。** 从开爪开始，到第一次闭合之前为 `approach`；从第一次闭合，到随后第一次重新打开之前为 `closed_transport`。这两段分别处理。重新打开的帧及其后的最后撤离段为 `after_reopen_preserved`，位置、旋转、变换、有效性和开合标签都直接保留原值，也不参与前段滤波。只有可识别完整 open→closed→open 的录制才运行；缺边沿、边沿处丢帧或前段开合状态未知时报出原因。后续额外抓取循环也保留。若实际要处理其他阶段，需要明确改变阶段选择。

批处理中无法判定阶段的录制写入 `selection_skips.json` 后跳过，其余继续处理；不会猜测闭合之前的动作。全部被跳过时命令返回非零状态。

目标物体提供辅助证据。接近、撤离时手可以离物体很远；搬运时物体位置随时间变化。仅凭“距物体超过阈值”不会删除或拉回轨迹点。所有距离使用同一 ZED 左目光学坐标系中的**抓取中心**，不能直接拿包含工具偏移的机器人法兰位置比较。

## 当前实现

1. `objects.py`：对原始左目 RGB 做黄色 HSV 分割，选择唯一主要连通区域并腐蚀边缘；在区域内筛选有效深度、主要深度层和稳健深度内点，按原始内参反投影。阈值来自现有黄色物体场景，光照变化时需要复核。支持以 `--mask-root` 输入其他分割器生成的单物体掩码。
2. 输出可见表面点云的 XYZ 中值、90% 半径、深度覆盖率和离散度。它是**可见表面位置参考**，存在遮挡/表面到中心偏差，不能当作精确物体质心。球体的旋转不可观；柠檬的单视角 PCA 轴也不是可靠完整姿态。因此保存 PCA 轴用于诊断，`orientation_valid=false`，不会伪造 6DoF 位姿或用它改手的朝向。
3. 物体深度不足、多个相近大小的黄色区域、深度分层或跳变时停用该帧物体约束，不补出物体测量。不假设物体始终停在第一帧位置。
4. `filtering.py`：枚举具有原始有效前后端点的短段。支持两种异常证据：时间轨迹突跳后返回；或前后点靠近物体，中间点额外远离物体且偏离前后插值路径。两种情况都要求桥接速度合理。只有中间点被修改，已插值的点不会充当新修复的端点。
5. XYZ 按真实时间戳线性插值，避免高阶样条过冲。旋转独立检查角速度和角度偏差，用 SLERP 插值。短的全无效缺口也允许在可靠端点间补齐，输出有效性和原始有效性分别保留。
6. 插值后对 XYZ 做时间高斯平滑、旋转做 SO(3) 加权平均，限制每帧平滑改变量。保留片段首尾；不跨原帧号断点、时间大间隔、未修复缺口或开合切换。未知开合状态禁止修复和平滑。未解释的高速度边界停用平滑并标记复核。

这些规则是异常候选判据，不是物理真值。极短的真实往返动作仍可能满足修复条件；慢速漂移、长时间错误和跨开合边界的异常不会被自动解决。处理后应检查对比图和 RGB 投影，再决定是否作为新训练标签。

## 输入与运行

在仓库根目录执行。环境需 Python 3.11+、NumPy、SciPy、OpenCV、Matplotlib，无需 GPU。输入沿用现有 nn_v5 帧身份和坐标定义：

```text
<batch>/grasp/<episode>/metadata.json
<batch>/grasp/<episode>/frames.jsonl
<batch>/grasp/<episode>/frames/*.npz
<batch>/nn_v5/episodes/<episode>/grasp_center_camera_nn_v5_raw.npz
```

```bash
python3 -m best_post_process.run \
  --episode episode_20261023_174416_266780_b13ac5 \
  --config best_post_process/example_config.json \
  --output best_post_process/results_trial

# 多段：重复 --episode；全部处理：使用 --all-episodes
python3 -m best_post_process.run --all-episodes \
  --output best_post_process/results_all

# 测试
python3 -m unittest best_post_process.test_post_process -v

# 独立检查输出的阶段边界、尾段精确一致性和改变量上限
python3 -m best_post_process.verify --output best_post_process/results_first_cycle_v2
```

默认批次为 `our_data/policy_data`，可用 `--batch` 指定其他符合相同结构的批次；没有硬编码 50 条或 5799 帧。已存在的单段结果拒绝覆盖；调整配置后使用新的输出目录。输出路径不能位于原始数据、nn_v5 或训练数据目录中。

可选掩码路径：`<mask-root>/<episode>/<原始frame_index六位数>.png`，须为原始分辨率、同一帧、仅包含目标黄色物体的掩码。不能混入蓝环、机械臂或人手。提供 `--mask-root` 后要求所选阶段每帧都有文件，缺检测可用全零图明确表示。HSV 分割模式遇到多个黄色物体时，可配置归一化 `roi_xyxy=[left,top,right,bottom]` 限定目标区域。

## 默认阈值

所有参数见 `FilterConfig`、`ObjectConfig`；`example_config.json` 可覆盖部分默认值，未知字段报错。

| 条件 | 默认值 | 作用 |
| --- | --- | --- |
| 可修复长度 | 最多 3 帧，前后锚点跨度 ≤0.35 s | 限制对不可见动作的推断范围 |
| 连续帧时间差 | ≤0.12 s | 适配当前 15 Hz，不跨时间缺口 |
| 轨迹偏离 | 每个候选点距前后插值路径 >4 cm | 排除微小自然变化 |
| 时间突跳 | 进入、退出速度均 >1.2 m/s | 检测孤立异常往返 |
| 桥接速度 | ≤0.8 m/s | 拒绝不合理的端点连接 |
| 物体邻域 | 端点距表面参考减去可见半径 ≤12 cm | 只在局部互动附近启用距离证据 |
| 额外远离量 | 相对前后距离插值增加 >7 cm | 辅助判断中间的杂点 |
| 物体辅助突跳 | 进入、退出速度均 >0.45 m/s | 不因距离大而修正缓慢运动 |
| 物体运动门限 | ≤1.0 m/s | 不使用明显跳变的物体参考 |
| 平滑 | σ=60 ms，支持 ±180 ms | 使用前后帧的离线平滑 |
| 平滑改变量 | XYZ ≤15 mm，旋转 ≤8° | 只限制额外平滑，不限制明确的插值修复 |

不同相机帧率、任务速度、物体大小和深度噪声需要重新评估阈值。调大修复长度或降低速度阈值会增加误修正常运动的可能。

## 输出

每段输出到 `<output>/<episode>/`：

| 文件 | 内容 |
| --- | --- |
| `object_positions.npz` | 可见物体表面位置、半径、检测/约束有效性、深度质量、PCA 诊断轴 |
| `trajectory.npz` | 原始位置/旋转、仅修复结果、最终平滑结果、有效性、开合原标签、时间戳和修复来源 |
| `trajectory.csv` | XYZ、原始 XYZ、物体 XYZ、修复原因及人工复核标记 |
| `report.json` | 改动帧清单、改变量、物体检测覆盖率、配置和全部输入/代码 SHA256 |
| `comparison.png` | XYZ 时序和物体距离对比 |
| `previews/*.jpg` | 黄色掩码与原始/处理后抓取中心/物体位置的 RGB 投影；包含所有位置修复帧 |
| `<output>/run_summary.json` | 此输出目录内已完成各段的汇总 |

`trajectory.npz` 使用独立字段：`position_camera_m`、`rotation_matrix`、`T_camera_grasp`；`repaired_*` 为追加平滑前的结果。`position_reason` 是位掩码：1=原输入无效，2=时间突跳，4=物体辅助异常；是否真的修复请看 `position_repaired`。`rotation_reason` 使用 1/2；`*_anchor_frame_index` 保存插值两端的原始帧号，未修复为 -1。原始无效点若没有可靠的短时桥接，继续保持无效。

`processing_mask` 和 `phase` 标记实际处理范围，`report.json.phase_selection` 给出首次闭合/重新打开的原始帧号。`excluded_trajectory_exactly_preserved` 记录未选片段的精确一致性校验。对比图灰色区域是不处理的尾段。旧 `results_yellow_v1` 是用户限定阶段之前的全段试验；当前阶段版本使用独立 `results_first_cycle_v2`。

输出不直接覆盖旧 nn_v5、法兰轨迹或 ACT 数据；`grasp_state`、`grasp_valid` 和 ZED 时间戳原样保存。复核接受后，需要基于新的相机抓取轨迹重新做固定外参/工具变换，再生成新的训练标签，避免只替换 XYZ 导致姿态、编码、来源记录不一致。

## 可复用技能

通用流程入口：[trajectory-postprocess/SKILL.md](trajectory-postprocess/SKILL.md)。它把阶段选择、同坐标系物体观测、短异常修复、结果复核整理为可迁移的任务轨迹处理方法；黄色物体和 15 Hz 阈值只属于当前 HumanEgo 适配，不是通用假设。技能源文件保存在本目录，未修改全局技能配置。

## 当前批次验证

`results_first_cycle_v2/` 已处理 49 条、5696 帧，其中 3944 帧属于所选阶段；重新打开后的 1752 帧已独立检查，位置、旋转、变换、有效性、时间戳和开合标签均与原始数据一致。所选帧均取得通过当前门限的黄色物体表面参考；覆盖率不代表定位精度。

当前阈值没有触发位置或旋转异常插值，结果只包含所选阶段的有限幅平滑，最大位置平滑变化为 15 mm。23 项行为/集成测试通过，`verification.json` 独立核验通过，skill 结构校验通过。

`episode_20261026_104434_479256_071880` 共 103 帧，从闭合状态开始，缺失可识别的首次闭合前阶段；本轮跳过，详见 `selection_skips.json`。这 1 条加上已处理 49 条覆盖原始 50 条清单。

## 基于新平滑标签的 RGB-D ACT

2026-11-04 的训练适配入口为 `scripts/prepare_postprocessed_act_rgbd.py`。它把 `results_first_cycle_v2` 的完整相机抓取位姿重新变换为机器人基座法兰位姿，重新编码 XYZ、rot6 和夹爪；不再叠加旧的 100 ms 平滑。49 条录制保留全部 5696 帧，包括原值保留的重新开爪后尾段。

当前状态、去手 RGB、虚拟夹爪及去手掩码沿用既有同帧因果输入；未来标签单独更新。左右深度从原始 `zed_depth_m` 重建，右目使用修正后的 `fx_right * ((X_left - baseline_m) / Z_left) + cx_right`，去手区域和无效像素置零。右深度仍是左测量的投影，不是独立右目测量。已有数据和部署包保留各自冻结的输入版本。

```bash
PY='/home/operator/anaconda3/envs/humanego/bin/python'
"$PY" -u scripts/prepare_postprocessed_act_rgbd.py --workers 4
# 中断续建可加 --resume；输出逐段保存校验收据
PYTHONPATH=scripts "$PY" -m unittest scripts.test_postprocessed_act_rgbd -v
```

新数据目录为 `our_data/policy_data/act_training/prepared_post_first_cycle_v2_dual_rgbd/`。`robot_targets/` 保存变换后的完整位姿，`episodes/` 是 ACT 输入，`preparation_report.json` 记录源/输出哈希及独立几何检查。`split.json` 保留旧双目实验的验证/测试演示，仅从训练集去掉上述跳过条目，得到 47/1/1。

训练入口仍为 `scripts/train_our_data_act_rgb_standard.py`，指定 `--target-version nn_v5_post_first_cycle_v2 --use-depth --camera-names zed_left zed_right --split-counts 47 1 1 --split-file <新数据目录>/split.json`；新实验目录为 `our_data/policy_data/act_training/nn_v5_post_first_cycle_v2_humanego_dual_rgbd_2000/`。使用 2000 epochs、batch 128、lr=1e-5、seed=7、t+1…t+8 绝对法兰动作。先运行 `--check-only --benchmark-batches 128`，核实实际 RGB-D 前后向与非零深度梯度后再启动训练。当前状态仍为演示估计代理，离线误差不能解释为实机成功率。
