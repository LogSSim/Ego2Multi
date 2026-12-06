# 原版 HumanEgo 夹爪替换适配器

先用 `preprocess_original_humanego_capture.py --camera head` 完成原始 DINO/SAM2/LaMa 去手，再调用 `render_original_humanego_gripper.py`。该步骤只使用 CPU，不重复分割或修补图像。

```bash
preours/.egoforce_env/bin/python scripts/render_original_humanego_gripper.py \
  --humanego-head <原版去手目录> \
  --raw-actions <baseline/actions_marker_raw.npz> \
  --geometry <geometry/geometry.npz> \
  --output <新输出目录> --resume
```

批量输入可用 `--manifest manifest.json --output <根目录> --resume`，manifest 为 `{"episodes":[{"episode":"名称","humanego_head":"路径","raw_actions":"路径","geometry":"路径"}]}`，每条写入 `<根目录>/<episode>/head/`。输入必须是已完成的 head 去手、同源同帧的 raw marker 抓取中心动作和 head marker 几何。

调用原始 `VisualKptsEngine.process` 与 `cfg/preprocess/base/VisualKpts.yaml`。原版完整渲染器采用 X 开合、+Y 前进，和目前 HumanEgo MCP/腕部姿态一致，无额外旋转。不要换用 `process_single_gripper`，它的局部前进轴是 +Z。原配置张开宽度 0.18 m、闭合宽度 0.05 m、指长/根长各 0.08 m，是统一视觉符号，不代表安装的真机夹爪尺寸。

每帧以 `T_head_marker[i] @ T_marker_grasp_raw[i]` 投影，取同帧二值开合。观察图像不使用未来平滑动作；底层 nn_v5 骨架拟合本身仍是离线时序拟合。marker/动作无效时保留 LaMa 图像但不画夹爪，不伪造位姿。

输出：

- `frames/000000/rgb_WoArm_WArmObjKpts.png`：1280×720 去手后原版夹爪图像。
- `gripper.mp4`、`comparison.mp4`、`contact_sheet.jpg`：夹爪视频与原图/去手/夹爪对照。
- `gripper_geometry.npz`：同帧 raw 位姿、marker/head 两系四段夹爪几何、有效标记与时间戳，供点云查看器绘制合成夹爪。
- `metadata.json`：原图去手来源、代码/配置/动作/几何哈希及逐帧诊断。

点云保持相机真实深度，夹爪是独立合成几何；LaMa 不产生点云深度。原版去手的物体边缘误擦、阴影与手表残留会保留。

流水线等待入口：`run_original_humanego_gripper_batch.py --inventory ... --processing ... --clean-root ... --output ... --watch`。只有 baseline 收据通过且 head 去手完整后才开始该条渲染。
