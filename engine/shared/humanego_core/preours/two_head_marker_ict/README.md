# two_head_marker_ICT

50 条 `1112_50` 示范共 7,740 帧。每条继续采用 1118 HEAD 的 marker 系夹爪位姿、开合、时间戳和移动相机位姿。场景复用 `ego_scene_v1_20261124` 的桌面、蓝圈和柠檬资产。每条柠檬轨迹由该条源 HEAD RGB-D 的可见轮廓和深度拟合。回放在每个记录时刻设置柠檬和夹爪的位姿，随后从两台相机渲染同一个状态。

固定右侧相机在 marker 系的坐标为 `[-0.48626, -0.32668, 0.435]` 米，所有录像使用同一个外参。侧路图像来自 MuJoCo。背景和夹爪几何沿用 v1 的近似，柠檬为刚体，回放只拟合平移与水平朝向。

## 数据

H20 路径为 `/opt/ego2multi/workspace/data/humanego/two_head_marker_ICT_20261125`。每条录制对应一个 HDF5，`manifest.json` 记录来源、原版划分和逐段统计。

| 字段 | 内容 |
| --- | --- |
| `rgb` | `[帧,2,180,320,3]`，uint8 RGB。相机顺序为移动 HEAD、固定右侧 |
| `depth_mm` | 同步光轴深度，uint16 毫米，0 表示无效 |
| `mask` | 0–4 表示背景、桌面、柠檬、蓝圈、虚拟夹爪 |
| `K`、`T_marker_head`、`T_marker_side` | 渲染分辨率的内参、逐帧 HEAD 外参、固定侧视外参 |
| `T_marker_grasp`、`grasp_state` | 1118 的 SE(3) 标签和二值夹爪状态 |
| `object_poses`、`object_valid` | 由可见深度和渲染掩码估计的 6D 位姿及有效性。估计顺序为 HEAD、侧视、融合，物体顺序为蓝圈、柠檬 |
| `T_marker_lemon_replay` | 用于驱动回放的柠檬位姿，可用于仿真几何核验 |
| `lemon_visibility` | 可见柠檬像素面积除以该机位无遮挡时的投影面积，最大值截断为 1 |

## 训练

从 H20 原版 `head_marker_ICT` 第 299 轮最佳 EMA checkpoint 初始化。HumanEgo 的 ICT 构建、Transformer、flow-matching 训练步和 50 步 marker 系绝对动作编码保持原定义。两个 RGB 图像输入共享原始 patch embedding。侧视 patch 做 2×2 池化并加一个可学习的相机嵌入；两个视角各自通过相机标定投影 anchor，供原区域注意力机制使用。物体 token 由两路深度及渲染掩码联合估计，柠檬的 roll/pitch 和对称蓝圈的轴向角采用固定约定。用单路时切换到该路的几何估计。

采用原版 49/1 示范划分和原版训练集归一化。训练 24 轮，batch 64，学习率 5e-5，训练时约 12% 的批次随机关闭侧视图像和侧路几何，保留与单路运行一致的输入。验证由该条录制上的 117 个滚动窗口计算，使用 20 步 Euler ODE。两路、关闭侧路、仅保留融合 token、仅保留双路 RGB 的四组预测都使用相同的初始噪声。指标是仿真示范标签误差，真实部署需要实拍分割和两台相机各自的外参。

## H20 复现

在工作站通过 root 技能的执行 helper 进入 `/opt/ego2multi/workspace/code/HumanEgo/repo`。下列相对脚本路径从该仓库运行。已发布的结果位于 `/opt/ego2multi/workspace/others/humanego/two_head_marker_ICT_20261125`。复现实验可设新的结果目录。

```bash
data=/opt/ego2multi/workspace/data/humanego/two_head_marker_ICT_20261125
out=/opt/ego2multi/workspace/others/humanego/two_head_marker_ICT_20261125
repo=/opt/ego2multi/workspace/code/HumanEgo/repo
root_run='/home/operator/.codex/skills/root/scripts/run_root.py'
sim_py=/opt/ego2multi/workspace/others/generalgrasp_handoff_20261030/venv/bin/python
train_py=/opt/ego2multi/workspace/others/humanego/new_skill_1118/env/bin/python

python3 "$root_run" --workdir "$repo" --env MUJOCO_GL=egl \
  --env LP_NUM_THREADS=1 --env OPENBLAS_NUM_THREADS=1 --env OMP_NUM_THREADS=1 \
  -- "$sim_py" preours/two_head_marker_ict/replay_dataset.py --data "$data" --workers 16
python3 "$root_run" --workdir "$repo" --env MUJOCO_GL=egl \
  -- "$sim_py" preours/two_head_marker_ict/review_dataset.py --data "$data" --out "$out"
python3 "$root_run" --workdir "$repo" --env CUDA_VISIBLE_DEVICES=2 \
  --env OMP_NUM_THREADS=2 --env OPENBLAS_NUM_THREADS=1 \
  -- "$train_py" preours/two_head_marker_ict/train.py --data "$data" --out "$out" --epochs 24 --batch 64
```

## 加载和核验

`best.pt` 存最佳验证 EMA 权重、配置和归一化。HumanEgo 仓库根目录运行 `PYTHONPATH=.:scripts:preours/two_head_marker_ict` 后，用 `TwoHeadMarkerICT(SimpleNamespace(**checkpoint["cfg"]))` 创建模型并严格加载 `checkpoint["model"]`。输入张量为 `x_rgb[B,2,3,240,320]`、`x_ict[B,8,20]`、`ict_mask[B,8]` 和每个视角的 `anchor_uv[B,2,2]`。RGB 转换为 0–1。遮挡时根据有效几何填充 ICT，缺失 anchor 的 UV 用 NaN。动作维度为归一化 XYZ、旋转前两列交错展开和开合回归值。开合阈值为 0.5。

`replay_validation.json` 记录数据对齐和双机位复核。`metrics.json` 记录动作指标及四种视角消融，`epochs.jsonl` 保存训练过程，`latest.pt` 可续训同一配置。

本轮完成 24 轮和 1,944 次参数更新，最佳 EMA 为第 24 轮。117 个验证窗口上，双路的 50 步平均位置误差为 20.45 mm、旋转误差 10.36°、开合 F1 93.04%。同一权重关闭侧路后分别是 20.36 mm、10.37°、93.09%。该验证录像有 38 个侧视更清楚的部分遮挡窗口，严重遮挡且侧视清楚的窗口为 0。

## 固定 FIX + 右视角闭环测试

`eval_rollout.py` 在同一 MuJoCo 场景运行模型。第一路使用部署标定中的固定 ZED 19518649，第二路使用训练时的固定右侧相机。每轮只在 reset 时设置物体与夹爪初态。仿真以 15 Hz 执行每个动作，每 8 个动作重看两路图像，使用当前夹爪反馈和可见深度估计的物体位姿进行推理。每轮的上限是 14 秒。柠檬为自由刚体，夹爪执行平移和旋转插值、两指关节闭合。

30 轮只随机柠檬初始平移，marker 系 X 均匀采样于 −0.38 至 −0.19 m，Y 均匀采样于 0.18 至 0.36 m。成功要求双指接触抬升至少 30 mm 并维持 0.10 秒，随后柠檬在内圈内脱离夹爪、接触桌面且稳定至少 0.50 秒。

H20 输出位于 `/opt/ego2multi/workspace/others/humanego/two_head_marker_ICT_20261125/eval_fix_right_random30_20261125`。`summary.json` 和 `trials.csv` 分别保存结果和逐轮统计。`protocol.json` 保存每次摆位、相机矩阵、控制参数与权重校验值。`rollouts.mp4` 从物理轨迹录制代表性试验。

测试结果为策略 0/30。30 轮均闭合并出现过双指接触，柠檬最大升高 12.4 mm。位置已知的独立脚本在相同的 30 个初始位置上完成 30 次物理抓放，结果见 `scripted_random_control.json`。

## 50 条原始动作的物理回放

`physical_replay.py` 读取相同的 50 条示范。每轮根据该录像拟合的柠檬初始 pose 和第一帧夹爪 pose 重置。随后按原始 1118 marker 位姿和开合标签控制夹爪，柠檬由 MuJoCo 自由刚体及接触求解器推进。控制与闭环测试共用 15 Hz 插值和位移、转角限幅，最后额外保持末帧 8 步供落稳判定。

H20 的 MuJoCo 3.17 运行退出码为 0。稳定夹起和抓放成功均为 2/50，50 条均出现过双指接触。柠檬最大升高的中位数为 0.52 mm，最高为 65.5 mm。保持同样的刚体形状、摩擦和各条初始位姿，位置已知的脚本对照成功 50/50。此对照用于检验接触抓取可行性，材料柔顺性的影响需要单独对照。

```bash
data=/opt/ego2multi/workspace/data/humanego/two_head_marker_ICT_20261125
base=/opt/ego2multi/workspace/others/humanego
out="$base/two_head_marker_ICT_20261125"
python3 '/home/operator/.codex/skills/root/scripts/run_root.py' \
  --workdir /opt/ego2multi/workspace/code/HumanEgo/repo --env MUJOCO_GL=egl \
  --env LP_NUM_THREADS=2 --env OPENBLAS_NUM_THREADS=1 --env OMP_NUM_THREADS=1 \
  -- /opt/ego2multi/workspace/others/generalgrasp_handoff_20261030/venv/bin/python \
  preours/two_head_marker_ict/physical_replay.py \
  --scene "$base/ego_scene_v1_20261124" --data "$data" \
  --calibration "$out/eval_fix_calibration_20261125.json" --out "$out/physical_replay50_rebuild"
```

归档在 `/opt/ego2multi/workspace/others/humanego/two_head_marker_ICT_20261125/physical_replay50_20261125`。其中包含逐段统计、物理轨迹、脚本对照和双视角回放。

## 固定原始路径点的夹爪调整

`calibrate_replay_gripper.py` 会逐条比对原 1118 动作和 HDF5 中的位姿、帧号、时间戳与开合，再按原始时间戳逐点回放，每个时间点四舍五入到 2 ms 物理步。收尾保持末帧 8 步，用于判定物体稳定释放。新的场景使用同一套指垫和驱动参数，适用于整批 50 条。柠檬模型、质量、摩擦和每条初始位姿沿用原值。

选中的配置将指垫中心移到夹爪局部 +Z 18 mm，指垫在该轴的全宽为 32 mm，指尖到达 TCP 局部 +Y 28 mm。开口 85 mm，单侧驱动限力 22 N，夹爪目标跟踪时间常数为 8 ms。它是通过仿真回放选择的参数。

最终审计覆盖 7,740 个原始目标点。XYZ 目标误差为 0，旋转目标误差小于 0.001°，开合一致。50/50 条均在双指接触和柠檬脱离外部支撑的状态下维持至少 0.10 s，随后在圈内释放落稳。按原来 30 mm 的抬升高度口径为 49/50。余下一条峰值为 25.7 mm，连续离桌双指夹持 1.79 s。

50 条都出现过夹爪碰桌。各条峰值法向力的中位数为 142 N，最高为 322 N，实际 TCP 的最大目标跟踪偏差为 8.6 mm。使用弹簧回缩指垫的筛选降低了碰桌力，抓放结果仍有缺失。

H20 结果位于 `/opt/ego2multi/workspace/others/humanego/two_head_marker_ICT_20261125/fixed_waypoints_replay_20261125`。回放和导出退出码均为 0。配置由 `fixed_waypoints_selected_v1_20261125.json` 提供。可用同一个 H20 helper 复现：

```bash
base=/opt/ego2multi/workspace/others/humanego
work="$base/two_head_marker_ICT_20261125"
python3 '/home/operator/.codex/skills/root/scripts/run_root.py' \
  --workdir /opt/ego2multi/workspace/code/HumanEgo/repo --env MUJOCO_GL=egl \
  --env LP_NUM_THREADS=2 --env OPENBLAS_NUM_THREADS=1 --env OMP_NUM_THREADS=1 \
  -- /opt/ego2multi/workspace/others/generalgrasp_handoff_20261030/venv/bin/python \
  preours/two_head_marker_ict/calibrate_replay_gripper.py \
  --scene "$base/ego_scene_v1_20261124" --data /opt/ego2multi/workspace/data/humanego/two_head_marker_ICT_20261125 \
  --profiles "$work/fixed_waypoints_selected_v1_20261125.json" \
  --calibration "$work/eval_fix_calibration_20261125.json" \
  --out "$work/fixed_waypoints_replay_rebuild"
```
