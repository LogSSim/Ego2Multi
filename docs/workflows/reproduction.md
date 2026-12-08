# Ego2Multi reproduction guide

Follow the steps in order for a new demonstration. Each step names the inputs it needs and the outputs the next step consumes. The camera capture and geometry conversion commands are separate from the archived Linux/GPU experiment scripts. [Paper, Sec. III](https://arxiv.org/html/2612.09895v1)

## 1. Print and assemble the mount

Print one `head_base.stl` and the cradle for your camera. The ZED Mini uses `camera_tilt_cradle.stl` and the RealSense D435 uses `d435_camera_tilt_cradle.stl`. The assembly guides list the M6 tilt-joint hardware and camera-specific fasteners. Check the fit and retention with the camera attached before recording. [STL download and assembly](../../hardware/README.md)

## 2. Record a demonstration

1. Fix a planar AprilTag to the table. Record its dictionary, ID and measured outer edge of the black square, excluding the white margin. Keep it visible in both rectified images during the manipulation where possible. Start with a clear view of the table, object and goal for scene reconstruction.
2. Install the ZED SDK and its matching Python API (`pyzed.sl`) on the capture computer. Run the recorder from the repository root with a head-mounted ZED connected. [ZED Python API installation](https://docs.stereolabs.com/docs/development/api-languages/python)

   ```bash
   python -m pip install numpy h5py
   python -m ego2multi.record_zed --output recordings/lemon_001 --seconds 20
   ```

3. Use a fresh directory per demonstration. Keep `episode.hdf5` as the raw source. It stores rectified left/right RGB, depth aligned to the left image in metres, calibration, and the image timestamp of each stereo pair. The default HD720 recording at 15 FPS uses about 2.8 GB for 20 seconds at full frame rate. Repeat for the other demonstrations, with the tag fixed in the same reference position. [Recorder source](../../ego2multi/record_zed.py)

## 3. Process the demonstration

First unpack the capture losslessly and estimate the moving camera's pose. Set `MARKER_SIZE_M` to your measured black-square side in metres and `MARKER_ID` to your tag ID. The example selects AprilTag 36h11 and uses only the head camera.

```bash
python -m pip install numpy h5py scipy opencv-contrib-python
SCRIPTS=engine/shared/humanego_core/scripts
MARKER_SIZE_M=0.10  # Example only. Replace with the measured side length.
MARKER_ID=0        # Replace with your tag's ID.

python "$SCRIPTS/convert_capture_hdf5.py" \
  --source-episode recordings/lemon_001 --output processed/lemon_001/frames_export
python "$SCRIPTS/head_marker_geometry.py" \
  --raw-episode processed/lemon_001/frames_export \
  --dictionary DICT_APRILTAG_36h11 --marker-id "$MARKER_ID" \
  --marker-size-m "$MARKER_SIZE_M" --object-camera-role none \
  --output processed/lemon_001/geometry
```

Use `geometry.npz` and its reprojection report to review marker tracking before fitting actions. Frames without a usable marker pose are flagged. Preserve the original frame IDs and timestamps.

Then follow the [demonstration-processing skill](../../engine/shared/demonstration_pipeline/SKILL.md) and its [runtime contract](../../engine/shared/demonstration_pipeline/references/runtime.md). The selected recipe uses WiLoR and Sapiens2 stereo fitting for the thumb–index midpoint, HaWoR for the pinch orientation, and the grasp labels and bounded smoothing described in the skill. The [stereo hand adapter](../../engine/shared/humanego_core/scripts/process_head_marker_hands.py) stages one capture for the original left-hand fitting workers. It needs their Python environments, model weights and a hand calibration for fitting. The [historical batch runner](../../engine/shared/humanego_core/scripts/run_new_skill_1118_remote.py) expects the original two-camera batch and verified baseline assets. Applying the full recipe to a new single-camera batch requires adapting the processing stages to your inputs.

Save one marker-frame action per valid timestamp (`XYZ` in metres, 6D rotation, and grasp), camera geometry and validity flags. Use the task's object prompts to segment and inpaint the arm, then render the matching virtual gripper over the recorded RGB. Retain the first clear RGB-D frame for the next stage. [Visual preprocessing code](../../engine/shared/humanego_core/preprocess/EmbodimentCleanRGB.py)

## 4. Build the scene and render the side view

Fit the tabletop, objects and goals in the shared marker frame using the first clear RGB-D frame. Verify alignment by projecting the scene back into the recorded image. In MuJoCo, replay the marker-frame gripper and object states kinematically for training data, and render a side camera using the workstation's calibrated side-camera intrinsics and marker-frame extrinsics. Save each rendered view with the ID, timestamp and action of its recorded counterpart. Closed-loop simulation evaluation uses MuJoCo contact dynamics.

From the repository root, use the workflow browser to locate task-specific scene reconstruction and replay scripts. Replace `lemon` with `red` or `stack` as needed.

```bash
python -m ego2multi plan scene --task lemon
python -m ego2multi plan sim-data --task lemon
```

## 5. Train and evaluate the policy

Prepare the task-specific view pairs, action labels, calibration, object states and dataset split. The paper initializes dual-view flow matching from the single-view marker policy, then post-trains on paired head and side observations with shared marker-frame Interaction-Centric Tokens (ICT). Save the model, its configuration and training normalization together for inference. The archived mixed-view recipes cover Lemon and Red with RGB or RGB-D variants depending on the task. [Mixed-view preparation and trainer](hybrid/README.md)

The simulation experiments use rendered data. Choose gripper-only replay for zero-shot cross-embodiment evaluation or multi-robot replay for mixed-embodiment co-training. These workflows have separate preparation, training and evaluation scripts. [Simulation workflows](README.md)

```bash
python -m ego2multi plan hybrid-train --task lemon
python -m ego2multi plan sim-train --task lemon
python -m ego2multi plan sim-eval --task lemon
```

`plan` lists the scripts and inputs. To run the archived jobs, prepare the [Linux runtimes](../environment/README.md), recreate the [expected workspace](../../README.md#reproduce-experiments), and supply the recordings, task calibration, external model weights and any workflow-specific HDF5, scene or initialization checkpoint. The paper's original material and trained policy checkpoints are external to this checkout. [Artifact provenance](../provenance/README.md)

## 6. Connect the real robot

Use a frozen policy from step 5 and calibrate the real front and side cameras in the tabletop marker frame. Measure the marker-to-base transform for the robot. In each control cycle, synchronize both image streams and read the robot's current end-effector pose and gripper opening. Inpaint the robot arm, overlay the virtual gripper in each view, and update the object tokens from available RGB-D observations. Convert each predicted marker-frame pose to the robot base, then use the robot's IK and gripper interface for execution.

Check pose directions, units and virtual-gripper reprojections on stationary recorded frames before enabling motion. The repository currently contains a HumanEgo reference for policy and controller interfaces. The paper's calibrated dual-camera xArm/ARX R5 runner, hardware adapters and workstation calibrations are outside the release. [Reference interfaces](../../engine/shared/humanego_core/inference/interfaces.py) · [Paper deployment protocol](https://arxiv.org/html/2612.09895v1)
