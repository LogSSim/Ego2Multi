RGB ACT delta-action version
===========================

This version reuses the existing prepared `nn_v5` data, the same seed-7
48/1/1 whole-episode split, 8 future frames, 2000 epochs, and original ACT
ResNet18/CVAE/Transformer with its L1 + 10 KL objective. The policy consumes
only one current ZED-left RGB image plus the current base-flange encoding.
Camera extrinsics and depth payloads are never deserialized by this trainer.
Calibration is still used by the existing offline preparation of absolute
base-frame labels. No robot SDK or robot execution is imported.

The default current state is XYZ in metres, interleaved rotation6, and current
binary grasp (10 coordinates). `--pose-only-state` removes current grasp (9
coordinates). A prediction always contains 8 x 10 coordinates: delta XYZ,
relative rotation6, and an **absolute** future gripper score. Execution clips
gripper scores to [0,1] and thresholds at 0.5.

For **each** future frame k=1..8, the reference is the same observed current
flange `(p_t, R_t)`, never an earlier predicted future frame:

```
delta_p[k] = p_target[t+k] - p_observed[t]       # robot-base axes, metres
delta_R[k] = R_observed[t].T @ R_target[t+k]    # current-flange-relative SO(3)
rotation6 = delta_R[:, :2].reshape(6)          # row-major interleaved columns

p_future[k] = p_observed[t] + delta_p[k]
R_future[k] = R_observed[t] @ delta_R[k]
```

`act_delta_actions.py` implements both directions. Network 6D rotations are
projected onto SO(3) with Gram-Schmidt and a deterministic degeneracy fallback.
Rotations are never obtained by subtracting or averaging their 6 coordinates.
The resulting absolute chunk must be decoded before absolute flange IK. It
cannot be loaded into the existing absolute-output deployment unchanged.

Current XYZ normalization keeps the baseline's train-only combined absolute
state/target XYZ statistics. Delta XYZ has **separate** mean/std estimated only
from valid complete future windows in the 48 training episodes. Each of the
eight horizons has equal weight; both standard deviations have a 0.01 m floor.
Rot6 and grasp are unnormalized. No validation/test statistics are fitted.

The current causal state remains the original same-frame Sapiens2-depth/WiLoR
estimate, while future labels remain the saved stereo nn_v5 trajectory plus
100 ms smoothing. Consequently a delta includes both future motion and the
correction between those estimators; it is not a pure motion difference from
the offline target at t. Current state in a demo is still a proxy rather than
measured robot feedback. In deployment, decode against the same robot feedback
pose used as the current input, keeping that anchor for the entire chunk.

Validation and selection use **decoded absolute** position/rotation errors and
grasp F1, so numbers are comparable to the absolute baseline. In
`test_predictions.npz`, `pred/target/hold` use the existing plotter's absolute
XYZ normalization and absolute rotation6; `*_absolute` retains physical metres;
`*_delta_normalized` retains the raw action representation, and `anchor` is the
physical current pose. The hold-current baseline always means the original
unchanged absolute current pose.

The run snapshots all trainer/model/encoding/vendor dependencies and their
hashes, retains periodic restartable checkpoints, checks source/data/split and
normalization on resume, and evaluates the held-out test episode only after
training. `delta_contract_qa.json` round-trips every valid future window to
the original absolute labels before model construction.

Example command (quote paths containing `&`):

```bash
'/home/operator/anaconda3/envs/humanego/bin/python' \
  scripts/train_our_data_act_rgb_delta.py \
  --source our_data/policy_data/act_training/prepared_act/episodes \
  --output our_data/policy_data/act_training/nn_v5_zed_rgb_delta_official_2000 \
  --backbone-weights '/home/operator/.cache/torch/hub/checkpoints/resnet18-f37072fd.pth' \
  --epochs 2000 --batch-size 64 --workers 2 --checkpoint-every 20
```

Append `--check-only --benchmark-batches 64` for a real-data GPU forward/backward
preflight without optimizer updates. Unit regression tests:

```bash
'/home/operator/anaconda3/envs/humanego/bin/python' scripts/test_act_rgb_delta.py
```
