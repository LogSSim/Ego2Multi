# 流程入口

从打印支架、采集新示范到两路真机部署，请先看[完整复现流程](reproduction.md)。本页索引仓库内的分阶段实验脚本。

`python3 -m ego2multi list` 列出可查阶段。`plan` 给出某个任务当前保留的脚本，`doctor` 同时查看外部数据、权重和运行时。

| 阶段 | 查看入口 |
| --- | --- |
| 示范对齐、手部与 marker 动作、虚拟夹爪观测 | `python3 -m ego2multi plan preprocess` |
| 近目标平滑与抓放位置优化 | `python3 -m ego2multi plan trajectory` |
| 三项任务的场景构建与物理回放 | `python3 -m ego2multi plan scene` |
| 仿真训练数据准备 | `python3 -m ego2multi plan sim-data` |
| 多本体联合训练 | `python3 -m ego2multi plan sim-train` |
| 四本体与四遮挡条件测试 | `python3 -m ego2multi plan sim-eval` |
| 实录 HEAD 与仿真 RIGHT 混合训练 | `python3 -m ego2multi plan hybrid-train` |

[多本体联合训练流程](setting2.md) 从已经生成的仿真数据开始自动调度训练和评估。原始录制处理、目标距离优化、场景构建和各任务的数据生成仍保留独立入口。[混合视角](hybrid/README.md) 对应 Lemon 与红块的独立数据和训练配方。

## 两种仿真训练设置

- **零样本跨本体迁移（论文图 4）**使用独立仿真夹爪回放示范。评估时冻结每个任务的策略，通过各机械臂的逆运动学将同一策略迁移到四种仿真机械臂。[零样本跨本体迁移源码](../../engine/experiments/setting1/)
- **多本体联合训练（论文图 6）**使用四种仿真机械臂分别回放同一批人类示范，再合并各本体的渲染观测训练。在同样的四种臂上评估。[多本体联合训练源码](../../engine/experiments/setting2/)

两个实验都比较单视角和双视角策略。仓库附带的 CSV 汇总多本体联合训练的结果。[多本体联合训练结果](../../results/setting2_success_rates.csv)
