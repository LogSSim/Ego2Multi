# Setting 2 仿真训练与测试

实验源码位于 [`engine/experiments/setting2/`](../../engine/experiments/setting2/)。历史脚本从 `/opt/ego2multi/workspace` 下的 `code/`、`data/` 和 `others/` 读取源码及实验文件。发布目录与历史目录的对照记录在 [路径映射](../../engine/workspace-layout.json)。

| 阶段 | 项目内入口 |
| --- | --- |
| Lemon 的数据准备和评估 | `lemon/scripts/prepare_lemon_setting2_arx.py`、`eval_setting2_lemon.py` |
| 红块的数据准备和评估 | `red/scripts/prepare_red_arx_setting2.py`、`eval_setting2_red.py` |
| Stack Blocks 的数据准备和评估 | `stack/scripts-v1/prepare_stack_setting2_arx.py`、`eval_setting2_stack.py` |
| 统一调度、训练与核验 | `scripts/run_setting2_arx_campaign.py`、`train_setting2_arx.py`、`audit_setting2_arx.py` |

数据生成在三个任务中分别启动。总调度等待对应的 Marker 数据清单，再安排校验、HumanEgo 打包、训练和并行评估。柠檬的 Setting 1 近目标平滑是另一个已保留的处理入口。

仿真和训练使用各自的 Python 环境。仍需提供原始录制和训练 HDF5、六份正式检查点、红块和叠块的 `.mjb` 场景，以及核验历史结果用的原始试验记录。`python3 -m ego2multi doctor` 支持指定候选数据、结果和解释器位置，适合在启动前检查文件。

在 Linux 上，从仓库根目录创建新的历史工作区。命令只拷贝仓库已有的源码和资产。补齐对应的外部文件和解释器后，由历史调度入口启动训练和并行评估。调度脚本按原配置使用四块 GPU，启动前核对设备和运行环境。

```bash
python -m ego2multi workspace /opt/ego2multi/workspace
```

```bash
python3 /opt/ego2multi/workspace/others/humanego/setting2_arx_20261203/scripts/run_setting2_arx_campaign.py
```

原 H20 结果的复验使用原始数据清单、权重、运行环境和校验回执。新运行生成自己的清单和回执。[成功率汇总](../../results/setting2_success_rates.csv)
