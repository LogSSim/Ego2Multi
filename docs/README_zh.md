# Ego2Multi 中文说明

Ego2Multi 从单台头戴 RGB-D 相机采集的人类示范中学习多视角机器人操作。方法将轨迹与夹爪动作对齐到桌面 marker 坐标系，在 MuJoCo 中回放示范、渲染同步侧视角，并用共享动作标签训练双视角流匹配策略。

本仓库包含柠檬入圈、红块入碗和叠块三个任务的代码。柠檬、红块另有实录头戴视角与仿真右视角联合训练的历史配方。[英文 README](../README.md) · [项目网页](https://logssim.github.io/Ego2Multi-website/) · [arXiv 论文](https://arxiv.org/abs/2612.09895)

## 从打印头戴支架到真机部署

1. **打印和装配。** 打印一个开口头圈和一个相机托架，选择 ZED Mini 或 RealSense D435 对应的托架。打印文件、五金尺寸和装配说明见[硬件指南](../hardware/README.md)。
2. **采集人类示范。** 在桌面固定 AprilTag，记录字典、ID 和黑色方框实测边长。用头戴 ZED 采集同步的左右目 RGB、左目对齐深度、相机标定和设备时间戳。先试录一段，确认双手、任务物体和 marker 在画面中。 [采集代码](../ego2multi/record_zed.py)

   ```bash
   python -m ego2multi.record_zed --output recordings/lemon_001 --seconds 20
   ```

3. **按 Skill 处理数据。** 将 `episode.hdf5` 转为逐帧文件，估计每一帧头戴相机相对于桌面 marker 的位姿。再做双目手部拟合、夹爪姿态和开合估计，得到 marker 系 10 维动作，同时去除人手并投影虚拟夹爪。 [处理 Skill](../engine/shared/demonstration_pipeline/SKILL.md) · [转换和定位命令](workflows/reproduction.md#3-process-the-demonstration)
4. **Real-to-Sim 回放。** 用第一帧无遮挡 RGB-D 建立桌面、物体和目标的度量场景。在 MuJoCo 中回放共享动作，从固定侧视角渲染与头戴帧一一对应的图像。 [各任务的场景与渲染入口](workflows/reproduction.md#4-build-the-scene-and-render-the-side-view)
5. **双视角训练。** 将实录头戴视角、仿真侧视角和共享动作打包，用双视角流匹配模型训练。公开的实录与仿真配对训练配方覆盖柠檬和红块，另有三个任务的仿真训练与评估源码。 [混合视角训练](workflows/hybrid/README.md) · [仿真评估](workflows/README.md)
6. **真机双视角部署。** 固定并标定前方、侧方相机，标定桌面 marker 到机器人基座的变换。用两路实时图像和当前夹爪状态输入冻结策略，将预测动作转换到基座坐标系，再通过对应机器人的 IK 和夹爪接口执行。 [部署接口说明](workflows/reproduction.md#6-connect-the-real-robot)

当前发布版提供采集程序和分阶段源码。新录制需要配置任务、补齐外部模型权重，并按 Skill 的输入契约衔接各阶段。原始实验数据、训练权重和论文实机实验的 xArm／ARX R5 执行程序尚未随仓库发布。 [完整步骤与依赖](workflows/reproduction.md)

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
