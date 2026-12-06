# HumanEgo RGB ACT with absolute flange actions

This run predicts direct future robot-base flange poses. It reuses the completed
HumanEgo visual dataset; image preprocessing and saved trajectory labels are
unchanged. It is independent of the completed delta-action experiment.

| Contract | Value |
| --- | --- |
| Image input | Current processed ZED-left RGB, 180 x 320 |
| State input | Current absolute flange XYZ (metres), interleaved rot6, binary grasp; 10D |
| Action | Absolute robot-base flange XYZ, absolute rot6, grasp score; 10D |
| Horizon | Future frames t+1 through t+8 |
| Grasp | 0=open, 1=closed; clip score to [0,1], execute closed at >=0.5 |
| Dataset | 50 episodes, 5799 frames, 48/1/1 train/validation/test |
| Windows | 5179/109/111 train/validation/test |
| Training | Original ACT CVAE, ResNet18, L1 + 10 KL, batch 64, 2000 epochs |
| Neural input exclusions | Depth and camera extrinsics |

Targets come directly from `target_action10[t+1:t+9]`. Only absolute XYZ is
normalized using training-episode statistics. Rot6 and grasp remain absolute.
Decoding denormalizes XYZ and projects absolute rot6 to SO(3). It neither adds
the current XYZ nor composes rotations with the current orientation. Rot6 is
`R[:, :2].reshape(6)` with row-major interleaved columns.

The input image has the real human arm removed and a virtual gripper rendered
from the same-frame current state. Deployment uses the same shared visual
engine to remove the real robot and render that virtual gripper. Its calibration
is renderer configuration, separate from neural input. See
`preprocess/EmbodimentCleanRGB.md` for the visual engine and its measured limits.
This adapts HumanEgo visual alignment to ACT; it does not reproduce the full
HumanEgo policy.

Dataset: `our_data/policy_data/act_training/prepared_humanego_object_rgb`.
Run: `our_data/policy_data/act_training/nn_v5_humanego_rgb_absolute_clean_2000`.

Start or resume the supervised local run:

```bash
'/home/operator/anaconda3/envs/humanego/bin/python' -u \
  scripts/run_grasp_act_humanego_rgb_absolute.py
```

The launcher verifies existing preprocessed episodes, source hashes, split and
absolute-action contract. It reuses a matching successful GPU preflight or runs
one if absent. It saves `best.pt`, a restartable `last.pt` every 20 epochs, and
scalar metrics to a separate SwanLab run. A lock prevents duplicate supervisors.
It resumes only from this experiment's own `last.pt`.

Regression checks are in `scripts/test_act_humanego_rgb_absolute.py` and
`scripts/test_act_rgb_absolute_policy.py`. The GPU check directory is
`our_data/policy_data/act_training/preflight_humanego_rgb_absolute_clean`.

The trained pose point is the URDF flange used by the prepared labels. It is
not a newly defined fingertip/TCP reference point. Grasp remains an independent
score and does not alter the pose decoding.
