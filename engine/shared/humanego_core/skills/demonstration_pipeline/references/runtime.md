# 输入、代码入口和输出契约

所有 `scripts/`、`our_data/` 路径相对 HumanEgo 仓库根。默认使用仓库 `preours/.egoforce_env/bin/python`，先核实环境、模型权重和输入存在；远程执行遵循目标机器的工作目录规则。

## 输入核验与坐标

- 使用每条采集的原始左右目、左目对齐深度、相机内外参、帧编号和原始设备时间戳。右目深度如需输出，应明确记录为左深度重投影结果。
- 兼容现有采集导入器时，整批 `processing_gate.json` 必须为 ready，核对 `source_inventory.json`、`ready_manifest.json` 及 `.transfer_verified.json` 的 SHA256；其它数据格式先完成等价适配校验，不能凭文件大小认定传完。
- marker 字典、ID 和物理尺寸由本批采集证据确定。用共同可见帧估计 `T_primary_backup` 并验证刚性；备用转换为 `T_camera_primary = T_camera_backup @ inverse(T_primary_backup)`。
- 每帧位置和旋转必须来自相同图像时刻、同一相机/marker 约定。输出保持原始帧号、时间戳和缺失状态，不重新采样后冒充原帧。

## 代码入口及限制

| 入口 | 用途与边界 |
| --- | --- |
| `scripts/run_skill_marker.py` | 旧版导入、双目骨架、marker normal 和去手基础流程；它原有的 ours 是历史距离约束，不能当作本 skill 的最终输出 |
| `scripts/skill_marker_xyz_smoothing.py::smooth_xyz` | 对 normal 的 XYZ 按时间做有界高斯平滑，使用 pipeline 中的参数 |
| `scripts/run_hawor_fixed_review.py` | 已验证 FIX 五段的完整 HaWoR 推理入口；HEAD/新数据格式需适配实际输入，不借用 FIX 结果 |
| `scripts/review_hawor_gripper_orientation.py` | 现有五段 FIX 的旋转替换对照；`frames_from_joints` 为本版捏取坐标公式，保留 baseline XYZ 和开合 |
| `scripts/select_hawor_pinch_ours.py` | 将已验证的五段 FIX `hawor_pinch` 候选导出为主 ours；不会重跑骨架或扩展 HEAD |
| `preprocess/EmbodimentCleanRGB.py` | 使用同一 action10 编码渲染虚拟夹爪 |
| `scripts/skill_marker_pointcloud.py` | 从实际帧深度构建可旋转点云 |
| `scripts/review_skill_marker_table_collision.py` | 基于实测桌面与完整虚拟夹爪外壳检查间隙；它不是实物碰撞真值 |

上述入口是已存在的实现组件；不要声称本 skill 已有完整的通用一键 runner。适配新 HEAD/整批调度时，保持已选配方及逐帧契约，新增实现另存并验证。

## 已选产物

当前五段 FIX 主方案位于：

```text
our_data/1112_50_ours_hawor_pinch_pilot5_20261118/
  selection.json
  validation.json
  data/fix/ours/<episode>/actions_marker_ours.npz
  data/fix/ours/<episode>/rendered_frames.json
```

`rendered_frames.json` 引用已验证的左右目去手＋夹爪图像，不包含另造的 RGB-D 训练包。新的相机/批次输出应分别保存源观测、marker 几何、动作、RGB-D/去手掩码、逐帧渲染索引、质量/有效标记和源哈希。不要把当前五段产物当作 HEAD 或整批完成。

下拉点云对照目录：`our_data/1112_50_gripper_compare_pilot5`，模式 `orientation`；现有 `manifest.primary_ours` 指向新主方案。marker 系动作如需 robot base 输出，用标定刚体变换同时处理平移和旋转。

## 验证

生成动作后检查：中点/旋转/marker 有效性、R 正交性与正行列式、rot6/矩阵编码一致、原帧时间戳及开合标签保持一致、XYZ 改变量上限及事件锚点、渲染中两指尖中点等于 action XYZ。基线和候选使用同一有效帧集合比较并报告覆盖率。

修改数学处理时按变化运行相应已有检查：

```bash
preours/.egoforce_env/bin/python -m unittest discover -s scripts -p test_hawor_gripper_orientation.py -v
preours/.egoforce_env/bin/python -m unittest discover -s scripts -p test_skill_marker_xyz_smoothing.py -v
```

验收优先真实标注下的中点毫米误差与姿态角度误差；无真值时如实记录未评估，不能把低角速度、二维重投影更贴合或低虚拟碰桌率当作位姿准确的证明。
