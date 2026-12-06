# HumanEgo 桌面重建 v1

在 MuJoCo 中打开 `scene.xml` 即可查看桌面、两张 AprilTag、目标蓝圈和自由刚体柠檬。模型使用米制 marker 0 坐标，桌面为 z=0。两台相机分别叫 `head` 和 `side`。物理模式下夹爪停在工作区上方，夹爪目标为 `gripper_target`，两根手指的驱动器为 `left_drive` 和 `right_drive`。

## 在本机打开

```bash
cd '/home/operator/code/HumanEgo'
'/home/operator/anaconda3/envs/robocasa/bin/python' -m mujoco.viewer \
  --mjcf=artifacts/ego_scene_v1_20261124/scene.xml
```

下载场景包后，保留 XML 旁边的 `assets/`。在解压目录中可用安装了 MuJoCo 的 Python 运行 `python -m mujoco.viewer --mjcf=scene.xml`。

## 从两个视角取同一帧

场景包中的 `tools/render.py` 可以直接读取 `trajectory.npz`。它需要 MuJoCo、NumPy 和 SciPy。下例把侧相机移到新的 marker 系位置；省略 `--side-eye` 和 `--side-target` 会使用场景自带的机位。

```bash
MUJOCO_GL=egl python tools/render.py --scene . --frame 70 \
  --side-eye -0.48 -0.33 0.44 --side-target -0.29 0.16 0.025 \
  --out frame070.npz
```

输出含两路同步 RGB、米制光轴深度、语义掩码、当前分辨率下的内参 K 和 OpenCV 约定的 `T_marker_head`、`T_marker_side`。矩阵将相机坐标映射到 marker 坐标。默认输出 640×360，`--width 1280` 使用原始分辨率。掩码 0–4 依次表示背景、桌面、柠檬、蓝圈和夹爪。`--without-gripper` 可用于对照遮挡。

## 录制与拟合

选用 `1112_50/episode_20261112_162117_904061_f61752`，共 153 帧。场景拟合使用一台头戴 ZED 的左目 RGB、对齐深度和同一设备的左右目 AprilTag 角点。两张 100 mm 标签共同约束移动相机；蓝圈中心线由桌面上的蓝色轮廓拟合。柠檬长宽高由拿起前、放下后的轮廓和深度联合拟合。桌面颜色来自 31 帧，融合时排除手臂和移动柠檬。第二台真实 FIX 相机只在 `review.py` 的独立机位核验中使用。

三条可见桌边在 HEAD 首帧取样；近侧桌边超出视野，按可见范围向外延伸 12 cm。桌板厚度、手爪几何、质量和摩擦采用近似值。桌面未观测区域使用邻域与桌面中位颜色补齐，室内其余区域使用中性背景。接触期间的柠檬轨迹由可见轮廓与深度估计，绕长轴的转动不可辨识。原始源路径、尺寸、相机内外参和纹理覆盖率保存在 `reconstruction.json`。

## 核验文件

- `preview.mp4` 并列显示原 HEAD、同位姿仿真 HEAD 和虚拟侧视。物体按估计轨迹回放，夹爪按已有 HEAD 1118 动作回放。闭合时显示与物体尺寸相符的标称开口。
- `physics_check.mp4` 展示另一次运行。脚本控制夹爪移动和开合，MuJoCo 接触求解器推进柠檬的运动。
- `heldout_fix.jpg` 对照实拍 FIX 与同外参的仿真图。`validation.json` 记录七个静止参考帧的轮廓 IoU、中心偏差、深度偏差，以及重力下落、双指夹起、圈内释放结果。
- `trajectory.npz` 包含各帧时间戳、录制相机变换、柠檬中心与水平朝向、夹爪 SE(3) 与原始二值开合状态。

## H20 复现

代码位于 `/opt/ego2multi/workspace/code/HumanEgo/repo/preours/ego_scene_v1`。已构建的版本位于 `/opt/ego2multi/workspace/others/humanego/ego_scene_v1_20261124`。在本工作站运行以下命令可用现有 H20 Python 和软件 EGL 在新结果目录复现。数据、HEAD 标定和 1118 动作采用脚本中的本次录制默认路径。

```bash
run_h20_scene() {
  python3 '/home/operator/.codex/skills/root/scripts/run_root.py' \
    --workdir /opt/ego2multi/workspace/code/HumanEgo/repo --env MUJOCO_GL=egl \
    --env LP_NUM_THREADS=3 --env OPENBLAS_NUM_THREADS=1 \
    -- /opt/ego2multi/workspace/others/generalgrasp_handoff_20261030/venv/bin/python "$@"
}
scene_out=/opt/ego2multi/workspace/others/humanego/ego_scene_rebuild
run_h20_scene preours/ego_scene_v1/reconstruct.py --out "$scene_out"
run_h20_scene preours/ego_scene_v1/review.py --scene "$scene_out"
run_h20_scene preours/ego_scene_v1/render.py --scene "$scene_out" --frame 70 --out "$scene_out/frame070.npz"
```
