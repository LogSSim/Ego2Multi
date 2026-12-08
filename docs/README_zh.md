# Ego2Multi 中文说明

Ego2Multi 从单台头戴 RGB-D 相机采集的人类示范中学习多视角机器人操作。方法将轨迹与夹爪动作对齐到桌面 marker 坐标系，在 MuJoCo 中回放示范、渲染同步侧视角，并用共享动作标签训练双视角流匹配策略。

本仓库包含柠檬入圈、红块入碗和叠块三个任务的代码。柠檬、红块另有实录头戴视角与仿真右视角联合训练的历史配方。[英文 README](../README.md) · [项目网页](https://logssim.github.io/Ego2Multi-website/) · [arXiv 论文](https://arxiv.org/abs/2612.09895)

## 查看流程

在仓库根目录使用 Python 3.10 或更新版本运行以下命令。

```bash
python -m ego2multi list
python -m ego2multi plan sim-data --task lemon
python -m ego2multi plan hybrid-train --task red
python -m ego2multi doctor
```

`plan` 显示源码与输入，`doctor` 检查所选流程的文件和解释器位置。实际运行还需按流程准备原始录制、打包后的数据、检查点、场景和运行环境。[流程索引](workflows/README.md) · [环境记录](environment/README.md)

## 复现与结果

发布版源码按任务归类。运行依赖原目录的实验时，使用 `python -m ego2multi workspace /opt/ego2multi/workspace` 在 Linux 上创建历史布局，再按流程补齐外部文件。[多本体联合训练](workflows/setting2.md) · [混合视角训练](workflows/hybrid/README.md) · [来源与校验](provenance/README.md)

本仓库附带三任务、四种机器人、四种相机条件下共 14,400 次多本体联合训练仿真评估的成功率汇总。[成功率表](../results/setting2_success_rates.csv)
