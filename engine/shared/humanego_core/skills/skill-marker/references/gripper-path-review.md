# 同步夹爪与路径对照

用户要求将多套骨架换成虚拟夹爪对比，或比较抓前距离容差、闭合瞬间中心稳定时，使用 `scripts/build_skill_marker_gripper_compare.py`。它读取已完成的五段旧版 / v2 / 个人 MANO 结果，另建查看目录，不重新拟合骨架或覆盖既有动作、训练数据与 checkpoint。

```bash
preours/.egoforce_env/bin/python -u scripts/build_skill_marker_gripper_compare.py \
  --output our_data/1112_50_gripper_compare_pilot5 --workers 2
preours/.egoforce_env/bin/python -m unittest discover -s scripts \
  -p test_skill_marker_gripper_review.py -v
```

`index.html` 有两个对比模式：

- **骨架方法**：旧版 nn_v5、v2 多段骨长、个人 MANO；FIX 另显示实际已有的 HaWoR。每种方法保留自己的姿态和开合事件。HaWoR 用自身 standard21 骨架生成 HumanEgo 抓取坐标系，以指尖距离 / 当帧掌长、0.90/1.0 及既有两次标签滤波转换开合；只作参考，不冒充经过双目尺度优化或 ours 修复的训练样本。
- **路径优化**：选择一套骨架，并排显示 normal、原两阶段 ours、抓前容差 5 mm、抓前容差 10 mm、原动作仅闭合稳位、抓前 5 mm + 闭合稳位。三套骨架都提供这些候选，不把不同骨架的 XYZ 或标签混合。单独的 `normal_hold` 用于区分距离过滤与稳位效果；当 `pick5` 在闭合前找不到插值端点而排除该帧时，组合稳位应跳过，不能借单独候选去覆盖无效标记。

新路径入口是 `scripts/skill_marker_gripper_review.py`：

1. `pick_only` 从原 normal 开始。回退容差是相邻帧到柠檬的距离允许增加量；提高容差会保留微小回退，只修复较大回退，不能描述成“容差更高所以平滑更强”。使用旧全 XYZ 插值及有效端点、≤120 ms 帧间隙、≤1 s 桥接、≤8 cm 改变量约束。严格仅处理首次 0→1 **之前** `[0, close)`，闭合帧及以后完全保留 normal，不再约束靠近圈。找不到可靠括区的帧仍排除。
2. `stabilize_close` 在抓前 5 mm 版本上，首次闭合时将 XYZ 固定到最后有效张开帧，保持 0.2 s；随后用五次 smoothstep 在 0.3 s 内接回仍在运动的原轨迹，接回后逐值一致。仅改 XYZ；旋转及 0/1 标签不变。这两个时长是当前可视化候选配置，不是测得的机械夹爪响应时间。
3. 闭合窗口内无效动作、marker 丢失、时间间隙、提前重开，或局部修正超过 50 mm 时，跳过稳位并报告原因，不能跨无效帧填补。整体闭合搬运不会冻结。用户已选“短暂稳位后继续搬运”。

二值开合在当前对称虚拟夹爪中只改变开度，指端中点始终等于 action XYZ；0→1 本身不平移中心。先分别报告开度视觉跳变和真实导出 XYZ 在边沿的位移，不能将两者混为一谈。

背景必须复用已验收的纯 `cleaned_rgb.npz`；不得拿旧夹爪 RGB 当背景。新增动作按同一个训练 RGB renderer 绘制左右目；原 normal/ours 图像直接复用时，抽查首中末及闭合前后帧与纯背景重绘的逐像素相等性。点云与 mask 仅引用原实测资产，不补造深度。统一缩放和裁剪，并显示目标、开合、动作排除、XYZ 修改和局部稳位状态。

输出 `data/{role}/{episode}/{old,v2,personal}_{pick5,pick10,normal_hold,hold}.npz`、HaWoR 参考动作、每段报告、源哈希、渲染校验与总 `validation.json`。`status.json` 到 complete 且验证通过后交付。当前仅供五段试验查看；未经用户要求，不替换训练输入或远程推理处理规则。

## 直接 XYZ 平滑和并排点云

用户要求直接平滑轨迹点时，在上述已验收的对照目录执行：

```bash
preours/.egoforce_env/bin/python -u scripts/add_skill_marker_xyz_review.py \
  --output our_data/1112_50_gripper_compare_pilot5 --workers 2
preours/.egoforce_env/bin/python -m unittest discover -s scripts \
  -p test_skill_marker_xyz_smoothing.py -v
```

新增 `xyz10`、`xyz20`、`xyz20_hold`，旧候选动作不变。这里 10 / 20 mm 是**单点 XYZ 最大改变量**，与旧抓前 5 / 10 mm 的**距离回退触发量**不同。

- 入口 `scripts/skill_marker_xyz_smoothing.py`：按真实时间做高斯加权，σ=0.10 s、前后各支持 0.30 s。两个候选用相同窗口，仅单点改变量上限不同。不是因容差增大而强制把每点移满该距离。
- 按有效性、连续帧号、≤0.12 s 时间间隔和开合状态分段。各段端点逐值保留，近端点用 0.10 s 渐变权重。无效点保留，不跨开合事件、缺帧或丢失 marker 补值。XYZ 以外的动作、标签、时间戳和有效掩码不改。
- `xyz20_hold` 在 `xyz20` 上应用既有 0.2 s 稳位 / 0.3 s 接回。接回的是平滑后的搬运轨迹，不是永久锁定闭合中心。
- 该滤波不依赖柠檬 / 圈，不强制距离减少。保存实际改点量、触及上限的点数和分段速度 / 加速度统计；更平滑不能等同于更准确的接触。

追加步骤写 `xyz_status.json`、`xyz_validation.json`、`xyz_summary.json`，并保存旧 episode JSON 快照。源 NPZ、clean RGB 与相机标定的哈希核验通过才发布新候选。`manifest.comparison_groups.xyz` 只显示原动作、1 cm、2 cm、2 cm + 稳位四列，避免与六组距离 / 闭合候选混淆。

查看器默认**并排实测点云**，每个方案共享同帧点云、marker 原点、观察中心、相同旋转与米制正交投影尺度。任意窗口拖动 / 缩放同步生效；支持俯视、侧视、原相机视角、原轨迹虚线、当前局部 / 整段路径。点云场景只投影一次并在相同大小的窗口复用；不改测量 XYZ、不补造去手区域。头部 marker 无效时退回实际相机坐标，隐藏 marker 系动作 / 路径。RGB 模式保留为独立检查方式。

曲线可选到目标距离、帧间位移、相对首次闭合时的 marker Z 高度及指尖间距。高度负值表示低于该候选自身首次闭合帧，不是接触误差。0→1 仍来自 .90/1.0 阈值与既有标签滤波；**标签为 1 后手指还可能继续收拢**。固定时长稳位不保证消除后续全部下移，也不能区分真实下压和手指形变；不得把该行为描述成已经解决了接触对齐。

## 桌面碰撞复核与主方案命名

使用 `scripts/review_skill_marker_table_collision.py --output <对照目录> --workers 2`，从各段 FIX 实测点云拟合桌面。排除已有手部掩码和明显彩色物体，以不同帧留出验证平面；在实际桌面支持点的凸包内裁剪夹爪线段，计算完整虚拟夹爪的最小有符号距离，不能只检查 action 中心。HEAD 与 FIX 用同段 FIX 桌面作为共同基准。保留源哈希、平面留出差异和 HEAD/FIX 桌面一致性诊断。

保存线框以及半径 3 / 5 / 10 mm 的圆杆外壳敏感性结果。圆杆半径是评估假设，不是实物夹爪的已知标定；桌面深度噪声也不是真实接触。正交点云中同时绘制外壳、桌面网格和穿入标记，统计同一有效帧集合，不能靠排除失败帧获得更低碰撞率。

用户明确要求选主 `ours` 后，写 `manifest.primary_ours` 和独立导出目录中的 `selection.json`，记录骨架来源、XYZ 处理、闭合处理、评估条件和适用范围。既有两阶段距离约束 `ours` 保留为历史对照，不覆盖原动作或改变其含义。2026-11-18 先选择的 **旧版 nn_v5 + xyz20** 现作为 XYZ/开合基线；用户随后选择 **HaWoR＋捏取方向** 为主方法，见 [当前完整配方](ours-hawor-pinch.md)。新主方案保留上述基线的 XYZ 与二值标签，仅换旋转，当前只有五段 FIX 完成，不能把旧 HEAD 输出重新命名为新主方案。未自动扩展到整批或训练。

测试：`python -m unittest discover -s scripts -p test_skill_marker_table_collision.py -v`。检查倾斜平面的距离符号、有限桌面裁剪、抗离群拟合，以及外壳半径与无效帧的统计口径。
