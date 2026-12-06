# H20 上的 Python 运行环境

记录来自配对实验入口使用的两个解释器。使用隔离模式读取安装包元数据，同时保留 CUDA 构建后缀。清单可用于重建时比对版本，系统库、CUDA 驱动、虚拟环境和权重由各自来源提供。[配对实验入口](../../engine/experiments/paired_settings/env_run.py)

| 用途 | Python | PyTorch | CUDA 构建 | 安装包数 |
|---|---:|---:|---:|---:|
| 仿真与基线评测 | 3.11.13 | 2.2.0+cu121 | 12.1 | 165 |
| 训练 | 3.12.11 | 2.8.0+cu128 | 12.8 | 399 |

`sim.requirements-observed.txt` 和 `train.requirements-observed.txt` 分别记录两个环境的安装包版本。训练环境有 11 个包同时存在两份安装元数据，清单保留解释器解析到的版本，`runtime_versions.json` 记录较低优先级的版本。

`supplemental.requirements-observed.txt` 记录通过 `PYTHONPATH` 增补的包，并保留各组来源。不同组可能有同名包。仿真环境记录 MuJoCo 3.17.0，HumanEgo paper 增补目录另有 MuJoCo 3.16.0。复跑沿用对应任务入口的模块加载顺序。

## H20 路径记录

- 仿真解释器 `/opt/ego2multi/workspace/others/generalgrasp_handoff_20261030/venv/bin/python`。
- 训练解释器 `/opt/ego2multi/workspace/others/humanego/new_skill_1118/env/bin/python`。
- 共享依赖覆盖 `/opt/ego2multi/workspace/others/HumanEgo/runtime_matching`。
- HumanEgo paper 依赖覆盖 `/opt/ego2multi/workspace/others/humanego/humanego_paper_repro_20261130/runtime`。
- Stack 额外源码目录 `/opt/ego2multi/workspace/code/HumanEgo/stack_bowls_20261130/dependencies`。其 `sam2` 来自独立源码目录，`runtime_versions.json` 记录了源码指纹。
