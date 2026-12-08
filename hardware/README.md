# Camera mounts

Both mounts use the ZED Mini V7 open head ring and its adjustable M6 tilt joint. Print the shared head ring and the cradle for your camera at 100% scale in millimetres. [Download the printable STL archive](https://github.com/LogSSim/Ego2Multi/releases/download/camera-mount-v1/Ego2Multi-hardware-meshes.zip)

| Mount | Printable STL paths under `hardware/` | Assembly guide |
| --- | --- | --- |
| ZED Mini V7 | `zed_mini/head_base.stl` and `zed_mini/camera_tilt_cradle.stl` | [中文说明](zed_mini/README_zh.md) |
| RealSense D435 V1 | `zed_mini/head_base.stl` and `realsense_d435/d435_camera_tilt_cradle.stl` | [中文说明](realsense_d435/README_zh.md) |

The published geometry reports cover computational checks. Both designs still require physical fit and load testing. See the assembly guides for fastener dimensions and mounting instructions.

## Restore the meshes

Extract the archive into the repository root so its `hardware/` paths match the source layout. The `optional_fit_checks/` meshes are for fit checks before printing the full assembly.

```bash
python -m zipfile -e /path/to/Ego2Multi-hardware-meshes.zip .
```

## Regenerate the meshes

Create a Python environment for the hardware tools, then run these commands from the repository root. The D435 generator uses the ZED assembly meshes for its geometry checks.

```bash
python -m pip install numpy scipy scikit-image trimesh
python hardware/zed_mini/build_mount.py
python hardware/realsense_d435/build_mount.py
```

The existing previews are in each mount directory. Install Matplotlib to regenerate them with the corresponding `render_preview.py` scripts.
