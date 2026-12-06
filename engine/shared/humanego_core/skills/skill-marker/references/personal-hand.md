# 个人手型：先标定，再固定沿用

适用于拇指偏长、自由骨段拟合不稳定，或用户要求先估计操作者手型后复用的情况。固定的是**从该操作者数据估计的个人手型**，不是人为指定给所有人的一组长度。人的内部骨段保持稳定；图像里的投影长度会随姿态改变，MANO 的皮肤指尖点也有小幅姿态形变。

## 当前实现

入口：`scripts/fit_skill_marker_personal_mano.py`。使用已有 WiLoR 姿态初始化和 MANO 参数模型，以及同段左右目 Sapiens2 观测。

- 前 3 段用于个人标定，后 2 段用于留出观测检查。两种相机共享手型，但各自估计动作。
- 标定帧要求拇指四个关节点有双目支持，深度 sigma < 25 mm，左右检测分数均 > 0.5，ZNCC > 0.3；至少三处掌部关键点可靠；旧开合状态为 open，WiLoR standard21 指尖间距/掌长 > 1.05。每个视角每段最多取 24 个分散帧。少于 30 个合格帧时不自动制造新 profile。
- 注意旧 WiLoR 缓存的 `keypoints_camera_m` 是 **MPS 顺序**，不可直接按 standard21 的 4/8 等编号取点。使用显式重建的 standard21 或经过检查的映射。
- 联合估计一份 MANO 10 维形状 β、一个米制尺度，以及各标定帧的姿态。内部骨长由相关的手型空间决定；不开放 15 根独立自由骨段。形状和尺度都有先验及边界。
- 标定后 β、尺度在所有帧与 head/fix 中锁定；后续仅估计整体位置、旋转、15 个局部关节旋转，结合双目重投影和 marker 系时序约束。
- 标准 21 点的 4/8/12/16/20 是皮肤网格顶点，不是骨骼关节中心。每个指头最后一段到皮肤点的距离允许随姿态变化。只对十条内部骨段验证严格恒长，同时记录五条末端皮肤距离的范围。
- 开合标签、normal/ours、目标距离修复沿用 v2 契约，基于同一套新骨架重新计算。低置信标记和动作有效性独立保存。

## 保存和沿用

标定输出 `calibration/personal_hand_profile.json`：含 β、尺度、手侧、MANO 模型哈希、标定帧、标准姿态参考段长、掌部几何。它是视觉估计的个人档案，不是实测人体尺寸。

当前五段试验：

```bash
preours/.egoforce_env/bin/python -u scripts/fit_skill_marker_personal_mano.py \
  --output our_data/1112_50_marker_personal_mano_pilot5
preours/.egoforce_env/bin/python -u scripts/build_skill_marker_pilot.py \
  --output our_data/1112_50_marker_personal_mano_pilot5
preours/.egoforce_env/bin/python scripts/validate_skill_marker_pilot.py \
  --output our_data/1112_50_marker_personal_mano_pilot5
```

同一操作者同一只手后续处理时，显式传入 `--profile`，使用新的输出目录：

```bash
preours/.egoforce_env/bin/python -u scripts/fit_skill_marker_personal_mano.py \
  --profile our_data/1112_50_marker_personal_mano_pilot5/calibration/personal_hand_profile.json \
  --output our_data/1112_50_marker_personal_mano_reuse_check
```

该参数检查手侧、模型哈希和由 β 重建的几何一致性，跳过形状/尺度重估。不得在跟踪遮挡帧时悄悄更新 profile。当前命令是五段试点入口，条目来自 `--previous` 指向的试点 manifest；换批次或扩展条数时先按用户授权调整来源与条目，不暗中处理全量。

清洁背景可从 v2 的 `cleaned_rgb.npz` 复用，核对源 RGB-D 哈希、帧号、时间戳、最终掩码与原始未遮罩像素；只重绘新夹爪。对比页默认“只看拇指”，显示当帧三段距离；紫色为 v2，自定义个人手型为青绿，HaWoR 为可选独立参考。

## 验证与解释

运行 `scripts/test_skill_marker_personal_mano.py`，验证姿态拟合不改变 β/尺度/内部骨长，留出观测不会从旧拟合初始化泄漏，抓物或拇指观测不足的帧不能参与标定。

将合格标定帧分成两组分别估计，记录结果差异。这是稳定性诊断，不是准确度真值；相邻帧或同一检测器的系统偏差可能同时存在于两组。留出帧比较必须使用同一个 MANO 拟合器的初始手型与个人手型，并说明基线；不能拿它冒充 v2 自由骨段到新方法的误差变化。

v2 的自由骨段可以取得更低的 2D 重投影误差，却产生不合理的手指比例。因此同时检查骨段比例、左右目投影、遮挡帧、标定稳定性与形状参数是否接近边界。不要仅因某一项误差下降，就宣布拇指或机器人抓取高度已准确。

没有手部尺量时继续现有双目估计，保留不确定性。若仍有系统偏差，优先增加多角度、无抓物遮挡的短标定序列，或把实测掌宽作为尺度校验。可进一步用手部轮廓和深度约束 MANO **皮肤网格**；不要把深度表面当成内部关节中心。

## 方法参考

- [MANO 官方项目](https://mano.is.tue.mpg.de/)：低维手型、关节姿态和随姿态变化的皮肤几何。当前代码实际使用本地 MANO 模型。
- [HARP 官方项目](https://korrawe.github.io/harp-project/)及[官方代码](https://github.com/korrawe/harp)：从视频恢复个人手型/外观。这里借鉴跨帧共享个人几何、逐帧求姿态的分工，没有运行 HARP 的外观或顶点位移优化。
- [HaWoR 官方项目](https://hawor-project.github.io/)：时序手势和相机运动解耦。已有固定视角预测仅作独立对照，不自动当作骨长或接触真值。
