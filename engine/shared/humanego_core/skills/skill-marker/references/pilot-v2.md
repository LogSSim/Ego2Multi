# 多段骨长与时序优化试处理

用于已有完整 marker 批次的骨长、动作与可视化改进。入口为仓库的 `scripts/optimize_skill_marker_pilot.py` 和 `scripts/build_skill_marker_pilot.py`。当前试点针对 `1112_50`，按采集顺序取前五段，与已有官方 HaWoR 固定视角缓存逐帧对齐。未按效果挑段。head 与 fix 各自使用原有独立提取的左右目观测。

## 先核对输入

- 原始数据仍只读；读取整批已有传输 gate、每段 `.transfer_verified.json` 及其原件 SHA256。输入缓存有对应帧号、图像时间戳、相机内参、baseline 和 marker 几何；不一致则停止该段。
- 对实际消费的 `nn_v5_stereo_fit.npz`、`stereo_observations.npz`、几何及旧动作另存 SHA256。新输出目录保存 manifest、执行脚本副本、标定和报告。
- 当前入口只跑五段。换批次时先核对来源配置、操作者、手侧和可用缓存；不能把这批标定当成新人的手型。

## 优化定义

1. **共享手型**：前 3 段的 head/fix 一起标定，后 2 段不参与骨长估计。WiLoR 提供手型初值，可靠双目掌部估计尺度；再联合优化 15 个指节长度与掌部尺度。单指节相对多段初值的 log 变化限定在 ±0.18，掌部 ±0.10，并加形状先验。标定完成后所有帧、两视角共享同一份固定骨长。没有尺量参照，输出必须称为视觉估计，不能声称真实骨长已量准。
2. **观测与时序**：鲁棒左右重投影误差，右目贡献按三角化深度不确定度降权；marker 系速度/加速度与局部手指时序项分开。相机运动不直接当成手的世界运动。marker 无效或时间间隙超过 0.12 s 时，不跨该段施加世界运动项，不补造相机姿态。
3. **统一开合**：抓取中心仍是 standard21 的 4/8 中点。新标签由同一套新骨架的指尖间距 / 固定 wrist→middle MCP 长度计算，继承 0.90 闭合、1.0 重开及原两次滤波。保存连续间距、原始状态、新旧边沿。此信号不是实际接触检测，不以“必须抓到柠檬”强制改标签。
4. **质量可追溯**：输出关节/指尖双目支持、`review_required` 和 `quality_weight`。双指尖可靠为 1，至少四关节可靠为 0.35，否则 0.1；marker/姿态无效为 0。可靠门槛为已有 stereo_valid、深度 sigma < 40 mm、左右重投影各 < 12 px。权重仅导出，接入训练需要显式修改数据读取器；损失先用 `action_valid` 遮罩，再乘权重，不能凭非零权重保留 ours 未解决段。不能声称旧 trainer 已使用它。
5. **normal 与 ours**：normal 来自新拟合骨架，ours 继续调用原 `skill_marker_repair.py`，仅做两阶段目标距离回退的整段 XYZ 插值；共享旋转和开合。没有完整开合周期时将 ours 标为无效，保留原因，不伪造阶段。继续保留未解决动作的排除标记。
6. **图像与点云**：从原始 RGB 及已有“膨胀并扣除保护区后的最终人体掩码”重新 LaMa 填补。不要对该掩码再次膨胀；不要把旧版已经画过夹爪的 RGB 当作清洁背景。保存清洁背景缓存，按新 normal/ours 分别重绘夹爪。深度、原始点云及其同帧人体掩码复用并验证；LaMa 不产生测量深度。

## 运行与验收

从仓库根目录运行，输出目录必须不存在：

```bash
preours/.egoforce_env/bin/python -u scripts/optimize_skill_marker_pilot.py \
  --source our_data/1112_50_marker \
  --output our_data/1112_50_marker_v2_pilot5
preours/.egoforce_env/bin/python -u scripts/build_skill_marker_pilot.py \
  --output our_data/1112_50_marker_v2_pilot5
preours/.egoforce_env/bin/python -m unittest discover -s scripts -p test_skill_marker_pilot.py -v
preours/.egoforce_env/bin/python scripts/validate_skill_marker_pilot.py \
  --output our_data/1112_50_marker_v2_pilot5
```

两程序可后台衔接：可视化会等待每条动作的完成报告；不需要反复加载 WiLoR/Sapiens2。CPU 并行读取和解压、GPU 小规模拟合/LaMa 各自持久化。最终 `status.json` 为 complete 才能称为整套完成。

留出验证用同一个 v2 拟合器分别测试旧、新骨长，遮住第 2、7、12… 行的左右关键点。初始化仅使用图像 WiLoR 和非留出帧的双目平移，**不得使用已看过全部观测的 nn_v5 拟合初始化**。标定尺度初始化也要屏蔽留出行。检查留出重投影中位数/p95；这衡量检测一致性，不是独立 3D 真值。测试必须覆盖“污染留出观测和旧拟合不改变验证结果”。

交付 `data/{head,fix}/{episode}/normal.npz`、`ours.npz`、`skeleton.npz`、两份 `*_rgbd.npz`、`cleaned_rgb.npz`；验证帧号/时间戳、固定骨长、marker 变换、中点、旋转、开合、未解决动作排除和清理掩码。`index.html` 提供相机/episode/normal-ours 下拉、左右目原始/清理/夹爪图像、真实可旋转点云、新旧骨架及开合/目标距离曲线；HaWoR 对比只在实际有缓存的固定相机显示。

## HaWoR 可以参考什么

来源：[官方论文](https://arxiv.org/abs/2501.02973)、[官方项目](https://hawor-project.github.io/)、[官方代码](https://github.com/ThunderVVV/HaWoR)。本地 `benchmarks/HaWoR` 检查版本为 `66c7d4108d58a716deccd192cb7645170cdc7bd7`。

- HaWoR 将相机系手运动与世界相机轨迹分开估计，并在图像特征和 MANO 姿态两个层次做时序 attention。本试点参考“相机运动解耦、姿态与整体运动分开约束”的思路，用实测 marker 和双目几何做离线优化；**没有复制或训练 IAM/PAM 网络**。
- HaWoR 的遮挡补全在相机运动解耦后的坐标中进行，可作为下一步低可见帧的姿态先验候选。未来若融合，先做左右重投影和固定骨长一致性门控，补全仍标 inferred；不得覆盖可靠观测或变成接触真值。
- HaWoR 用去动态区域的 SLAM 与 Metric3D 定尺度。当前数据已有米制 marker、标定双目和记录深度，保持这些测量约束；不要把单目绝对深度直接当成 robot 的米制轨迹。
- 当前已有 5 段官方 HaWoR 固定视角结果，只用于独立对比。它与 nn_v5 的差异不能叫真值误差；其 shape 输出也不等同于这位操作者经过实体测量的固定骨长。
