# 实录 HEAD 与仿真 RIGHT 混合训练

两条历史流程保留实录头戴画面与光学深度，并在同一动作时间戳下以 MuJoCo 渲染固定右侧 RGB-D。两路共享 marker 系的夹爪动作和开合标签。用 `python3 -m ego2multi plan hybrid-train --task lemon` 或 `--task red` 查看可用源码。

| 任务 | 原始流程 | 记录划分 |
| --- | --- | --- |
| Lemon | `prepare_hybrid.py` 读取原始 ZED 录制并渲染右视角，`finish_hybrid_views.py` 打包并根据配置进行去手修补，`train_hybrid.py` 分别拟合 RGB 与 RGB-D 策略。 | 49 条训练、1 条验证，两个分支各 16 轮。 |
| 红块 | `prepare_red_hybrid.py` 读取处理好的实录 HEAD RGB-D 并渲染右视角，`finish_red_hybrid.py` 打包和修补，`train_red_hybrid.py` 拟合 RGB-D 策略。 | 40 条训练、5 条验证、5 条测试，2,000 轮。 |

发布版按任务组织源码和训练记录。[Lemon 源码](../../../engine/shared/humanego_core/preours/two_head_marker_ict/) · [红块源码](../../../engine/tasks/red/flow_matching/hybrid_2000/) · [历史训练配置、数据划分和验证记录](metadata/)

复跑依赖原始录制、标定和动作数据，以及匹配的渲染、LaMa 和训练环境。通过 `python -m ego2multi workspace /opt/ego2multi/workspace` 恢复实验脚本所引用的历史目录，再根据任务配置运行。[路径映射](../../../engine/workspace-layout.json) · [Setting 2 仿真流程](../setting2.md)
