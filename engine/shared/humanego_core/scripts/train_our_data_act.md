# 新采集 ZED 数据的 ACT 首版

`train_our_data_act.py` 训练新的笛卡尔 ACT RGB-D 模型。它不加载旧鱼眼模型的 policy 权重，不连接或控制机械臂。
模型复用 `preours/act_policy.py` 的结构：ImageNet ResNet18、深度/有效掩码分支、动作 CVAE、Transformer 编码器和动作块解码器。
旧 ACT、DP 和旧训练入口保持原样。

## 准备数据契约

输入目录 `prepared_act/episodes/` 必须恰有 39 个 `episode_*.npz`。每个文件包含：

| 字段 | 形状与类型 | 定义 |
| --- | --- | --- |
| `rgb` | uint8 `[N,180,320,3]` | 当前 ZED 左目 RGB，直接将 1280×720 等比例缩小；不翻转、不裁剪、不补边 |
| `depth` | float `[N,180,320]` | 对齐同一 RGB 像素网格的光学轴 Z，米；最近邻缩放；缺失为 0 或 NaN |
| `state_action10` | float `[N,10]` | 当前因果观测：raw V5（pre-hold），原始当帧 binary grasp，按已核验外参转换后的机器人基座下 flange/tool0 位姿 |
| `target_action10` | float `[N,10]` | 同一基座和末端定义下的 V6 smoothed 标签，含最终 binary grasp 与切换单帧 hold |
| `camera_state9` | float `[N,9]` | ZED 左目光学相机在机器人基座下的 XYZ + rotation6D；固定相机可重复同一行 |
| `frame_index` | integer `[N]` | 原帧索引，严格递增 |
| `time_s` | float `[N]` | 原 ZED 时间戳相对秒，严格递增 |
| `valid` | bool `[N]` | 当前状态、目标、相机外参均可用的行 |

10 维顺序为 `[x_m,y_m,z_m,R00,R01,R10,R11,R20,R21,grasp]`。
6D 旋转取 `R[:, :2].reshape(6)`，以行序交错存放前两列；不能换成逐列拼接。
夹爪 `0=打开，1=闭合`；训练内部仍为回归分数，评价以 0.5 判断。

本地训练可直接运行 `scripts/prepare_our_data_act_local.py`，复用本地 `our_data/raw/policy_data/` 和已拉回的 `our_data/robot_act_20261014/robot_targets/`，避免传输约 2 GB 缩小后的 RGB-D。
准备器核对远程转换报告中的目标 SHA、上传索引与初始原始快照、nested episode 映射、全部原帧 SHA 和 NumPy 严格 CRC 读取。
每段经过保存/读取逐数组检查后才原子发布；报告为 `local_act_preparation.json`。CRC/源 SHA 失败会报告精确文件并停止，不补帧或修改源文件。

```bash
'/home/operator/anaconda3/envs/humanego/bin/python' scripts/prepare_our_data_act_local.py --workers 4
```

相机外参、夹持点→flange 的轴向/偏移、夹爪映射必须在数据准备时明确记录并校验。
若采集相机发生移动，需要正确的逐帧外参；输入相机内参不能替代机械臂外参。
准备器应保存源轨迹 hash、相机几何、标定 hash、位姿转换公式、当前状态因果定义和最终标签版本。
训练器给 39 个准备好的 NPZ 保存 SHA256，恢复时拒绝数据变更。

**当前 state 不能用 V6 smoothed 或最终双向去抖后的 binary sequence。**
未来的离线标签可以使用这些处理，但当前观测需使用当帧模型/深度输出及 `grasp_state_raw`。
归一化统计只用训练 episode 的 state/target XYZ，部署时固定这些统计；这不改变每个 sample 当前状态的来源。
该训练使用人手代理末端的当前观测，而实机部署将使用机器人反馈；离线评价不证明这个差异已被消除。

## 划分与时间

- seed 7，按整段 episode 固定 `31 train / 4 validation / 4 test`。
- 原始采集 15 Hz，预测 horizon 8（约 0.533 秒），步长 1。
- sample `t` 只输入 `rgb[t] / depth[t] / state[t] / camera[t]`，目标严格为 `target[t+1:t+9]`。
- 不使用当前目标作为首个动作，不跨段，不填充 episode 尾部。
- invalid 行、相邻帧号不连续或时间间隔大于 0.10 秒都断窗口。
- 本批 `105342_1bbf44` 在 row/frame 50 前出现约 0.133346 秒间隔，需断窗。
- 采集停止不代表任务成功，done 头不监督、不计损失、不提供停止判定。

## 独立部署与命令

远程可将下面两份文件放在同一个 `code/` 目录：

```text
code/train_our_data_act.py
code/act_policy.py             # 原 preours/act_policy.py 的完整复制
```

训练仅需 Python 3.11/3.12、NumPy、PyTorch 与 torchvision。
现有验证环境为 torch 2.5.1+cu121、torchvision 0.20.1+cu121、NumPy 2.4.6；无需 OpenCV/SciPy。
CUDA 环境示例依赖安装：

```bash
python -m pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu121
python -m pip install 'numpy>=1.26,<3'
```

先验证契约与完整结构的一次前向/反向，不更新权重：

```bash
python code/train_our_data_act.py --self-test --device cuda:0
python code/train_our_data_act.py \
  --source prepared_act/episodes --output act_v6_contract_check \
  --backbone-weights /path/to/resnet18-f37072fd.pth --check-only
```

初次训练与恢复：

```bash
python code/train_our_data_act.py \
  --source prepared_act/episodes --output act_v6_rgbd_200 \
  --backbone-weights /path/to/resnet18-f37072fd.pth \
  --epochs 200 --batch-size 64 --workers 2 --device cuda:0

python code/train_our_data_act.py \
  --source prepared_act/episodes --output act_v6_rgbd_200 \
  --epochs 200 --workers 2 --device cuda:0 --resume
```

`--backbone-weights` 接受官方 torchvision `resnet18-f37072fd.pth`，可从本机缓存复制，避免远程网络下载。
不指定时 torchvision 下载/复用官方 ImageNet 权重。
ACT、CVAE、深度和投影分支从新随机初始化；不复用旧 Orbbec 120°/30 Hz policy 权重。
恢复保留模型、优化器、随机状态、训练/验证历史与归一化，扩展 epochs 时从当前学习率继续衰减。

## 损失、评价与输出

采用归一化 XYZ L1 ×5、rotation6D L1 ×1、grasp L1 ×2、CVAE KL ×1。
优化器为 AdamW，policy lr 3e-4、backbone lr 1e-5，5 轮 warmup + cosine，梯度裁剪 1。
仅亮度/对比度增强（0.85–1.15），不做会改变相机几何的随机裁剪/翻转。

第 1 轮、每 5 轮和最终轮使用 validation；以 `位置mm + .5×转角度 + 20×(1−grasp F1)` 选择 best。
训练完加载 best 后仅评价 test 一次。
报告整段预测块、首帧、末帧和逐预测 horizon 的位置 mm / SO(3) 转角 / grasp F1，另有保持当前状态的 baseline。
未来标签来自处理后的人手轨迹，评价不是物理真值误差或实机任务成功率。

每次运行生成：

```text
best.pt, last.pt               # last 每轮原子保存，best 根据 validation
config.json, split.json, normalization.json, dataset.json
input_sha256.json, provenance.json, source_snapshot/
epochs.jsonl, status.json
metrics.json, test_predictions.npz  # 全部训练完成后才生成
verification.json             # 仅 --check-only
```

预测以机器人基座下绝对 flange/tool0 pose 为标签定义；不是机械臂关节角。
部署端必须使用同一末端点/坐标基、同一 ZED 图像投影、同一状态编码和 15 Hz 时间基准。
第 0 个预测对应下一采集帧，不得当作当前帧命令；关节 IK/轨迹控制属于后续机器人控制器。
结构保留的 `done_logit` 未被监督，部署端必须忽略。

本地单批验证覆盖：t+1 索引、修改未来 label 不改变当前 token、丢帧/invalid 断窗、整段互斥划分、完整 256 维 RGB-D 模型反向、非零 depth/CVAE/action 梯度、done 无梯度、确定性 zero-latent 推理及评价自一致性。

## 新 checkpoint 的推理契约

新 `best.pt` 内含 `model`、`config`、`stats` 和验证选中的 `epoch`；需使用该 run 的 `source_snapshot/act_policy.py` 建立 `ACTPolicy(config, pretrained=False)` 后严格载入权重，并 `eval()`。
当前旧 `deployment/ego_policy/PolicyRunner` 使用 marker 参考与旧相机几何契约，不能直接当作这个机器人基座/15 Hz checkpoint 的部署入口。

每次推理仅使用同步当帧的 180×320 RGB、对齐的米制 depth、机器人基座下 flange/link_eef 的当前位姿与反馈 binary grasp、ZED 相机基座位姿。
当前机器人位姿应由真实关节反馈与正运动学得到，夹爪状态应来自反馈；不要将上一帧预测当作当前状态。
训练使用的是人手代理观测，在真实反馈状态上的闭环表现尚未验证。

状态和相机分别使用 checkpoint 的 XYZ mean/std；旋转取前两列，以行序交错的6D编码。
两枚 token 为 `[2, xyz_normalized(3), rotation6d(6), zeros(9), grasp]` 和 `[5, camera_xyz_normalized(3), camera_rotation6d(6), zeros(9), 1]`。
RGB 张量为 `[1,3,180,320]`，uint8 转 float/255，ImageNet标准化由模型内部执行；depth 为 `[1,1,180,320]`，无效0，模型内部生成有效掩码。
推理调用 `model(rgb, tokens, depth=depth)` 不传 future actions，因此 CVAE 使用零 latent。

输出 `actions[0]` 为 `[8,10]`：XYZ按训练统计反归一化，rotation6D按同一 Gram–Schmidt 正交化得到SO(3)，grasp以0.5阈值变成0/1。
这些是相同机器人基座和 flange 参考下的绝对位姿，每个 chunk 的首条对应 `t+1`，后续对应 `t+2..t+8`，每步按15 Hz原时间定义。
如果使用 `TemporalEnsembler.step(frame, chunk)`，观测帧为 `t` 时必须传 `frame=t+1`，让 chunk 的第0条位于下一帧；episode切换或丢帧时 `reset()`。
6D旋转在平均之后再正交化，不能直接平均RPY。时间集成之后的grasp依然以0.5二值判断。

`done_logit` 保留用于结构兼容，未受监督，必须忽略。模型不提供任务成功/可靠停止判断。
机器人控制端需根据已核验的 URDF/夹爪、可达性和时间基准执行IK/轨迹控制；这些离线图表不代表控制器已经在实机验证。

## 训练曲线与 held-out 结果图

```bash
# 训练过程中只画已完成的epoch和validation曲线。
'/home/operator/anaconda3/envs/humanego/bin/python' scripts/plot_our_data_act_results.py --training-only

# 全部200轮完成后，再画test首episode的下一帧XYZ/转角/0-1grasp。
'/home/operator/anaconda3/envs/humanego/bin/python' scripts/plot_our_data_act_results.py --require-complete
```

默认 run 为 `our_data/robot_act_20261014/act_v6_rgbd_local_200`，可用 `--run` 指定其他实验。
绘图需要 Matplotlib；依赖可安装 `python -m pip install matplotlib`。
`plots/` 包含独立 PNG/PDF、首testepisode逐帧CSV及输入 hash/索引对齐检查的 `plot_summary.json`。
绘图重建保存的连续窗口清单，并核对第0个预测的标签对应原目标帧 `t+1`；只读NPZ的时间/位姿成员，不加载RGB/depth。
每幅图明确标注为 held-out demonstration proxy，不能解释为 robot rollout 或物理真值。
