HumanEgo visual alignment with RGB delta ACT
==========================================

This is an independent visual ablation of the completed RGB delta ACT run.
It borrows HumanEgo's shared visual embodiment: remove the real arm with
Grounding DINO/SAM2 and LaMa, then render the same virtual gripper. It does
**not** reproduce HumanEgo's interaction-centric tokens, object pose inputs,
object-relative actions, or flow-matching policy.

Only the current image changes. The current causal flange proxy, nn_v5 future
labels, binary gripper, time/index/validity arrays, seed-7 48/1/1 episode split,
train-only normalization, ACT architecture, original L1+10KL objective, future
8-frame horizon, and 2000-epoch schedule stay as in the RGB delta run. The
trainer verifies every nonvisual array bitwise against `prepared_act/episodes`.
No depth or camera extrinsics payload enters the policy. It uses only one
current processed ZED-left RGB image plus XYZ, interleaved rot6, and current
gripper (10 state coordinates).

The action definition remains `act_delta_actions.py`: all eight future XYZ
displacements use robot-base axes and the same observed current anchor.
Relative rotation is `R_current.T @ R_future`; decoding is
`p_future = p_current + delta_p`, `R_future = R_current @ R_delta`. Gripper is an
absolute score, clipped to [0,1] and thresholded at 0.5. Future actions do not
integrate from earlier predictions. Metrics decode to absolute base-flange
poses before computing mm/degree errors.

Virtual gripper rendering must use the **same-frame current state**, never a
future target. The data reader requires metadata explicitly declaring this.
The trainer requires one shared visual runtime contract across all episodes,
and snapshots the preprocessor source manifest plus model/encoding/vendor
dependencies. Resume checks source, split, data, normalization and the visual
contract. Old RGB/delta/RGB-D runs are untouched.

Deployment must use the same transformation: remove the real robot arm and
render the shared virtual gripper using synchronized current flange/gripper
feedback, matching camera calibration and the saved runtime contract. Feeding
ordinary robot RGB into this clean-image policy would recreate an input gap.
Segmentation can erase nearby objects or leave arm pixels; LaMa can hallucinate
occluded object appearance. Review the per-episode comparison videos before
claiming this improves robot performance. Training loss or a held-out human
episode does not establish successful robot transfer.

The measured persistent preprocessing engine takes about 0.26 seconds per
image on this RTX 4090 (the full protected episode including QA took about
0.32 seconds per frame). This is slower than the dataset's 15 Hz. A deployment
adapter must preserve image/state timestamps and account for processing delay
when consuming the 8-frame action chunk; it cannot assume this perception
pipeline provides fresh observations at 15 Hz. Current robot-domain checks use
a rendered example, so actual robot RGB still requires mask/inpainting review.

The active task prompt protecting visible object pixels is
`yellow ball . blue ring .`, used identically in human and robot processing.
This is task configuration; a new task needs a reviewed matching prompt and
consistent reprocessing. Generic `object .` can accidentally protect robot
links, which would leave the real embodiment visible. The current human-image
preprocessing has been visually checked; **real robot-arm segmentation has
not yet been visually checked**. Check its raw/mask/clean/render panels before
deployment. Hidden object pixels are synthesized by LaMa and are not truth.

The full pipeline supervisor was started with:

```bash
'/home/operator/anaconda3/envs/humanego/bin/python' -u \
  scripts/run_grasp_act_humanego_rgb.py
```

It runs three disjoint preprocessing shards, verifies and merges them using
hard links, then runs a GPU preflight and starts 2000-epoch training. The
preflight requires the same 48/1/1 split and normalization as the completed
RGB delta run. It retains restartable checkpoints every 20 epochs and logs
scalar metrics to SwanLab. The run directory is
`our_data/policy_data/act_training/nn_v5_humanego_rgb_delta_clean_2000`.
An active supervisor holds a lock; do not start a second copy concurrently.
After an interruption, rerunning the same command validates existing artifacts
and resumes preprocessing or the last training checkpoint.

For deployment, keep the same physical current flange/gripper observation
for both virtual-gripper rendering and the 10-coordinate ACT state. All eight
future deltas decode from that same observation. The shared
`CleanRGBObservationAdapter` resizes raw RGB with `INTER_AREA` to 180x320 and
scales the raw camera intrinsics once before segmentation/inpainting/rendering.
Use RGB channel order and `domain='robot'`; do not double-scale already resized
intrinsics. Calibration remains renderer configuration rather than neural
state input. Standalone deployment also needs the shared clean-image engine,
DINO/SAM2/LaMa dependencies and the exact model hashes in `runtime_contract`;
copying just the checkpoint and ACT model source is insufficient.

Run offline regressions:

```bash
'/home/operator/anaconda3/envs/humanego/bin/python' scripts/test_act_humanego_rgb.py
```

After preprocessing has completed, a GPU forward/backward preflight without
optimizer updates is:

```bash
'/home/operator/anaconda3/envs/humanego/bin/python' \
  scripts/train_our_data_act_humanego_rgb.py \
  --source our_data/policy_data/act_training/prepared_humanego_object_rgb/episodes \
  --reference-source our_data/policy_data/act_training/prepared_act/episodes \
  --output our_data/policy_data/act_training/preflight_humanego_rgb_delta_clean \
  --backbone-weights '/home/operator/.cache/torch/hub/checkpoints/resnet18-f37072fd.pth' \
  --epochs 2000 --batch-size 64 --workers 2 --checkpoint-every 20 \
  --check-only --benchmark-batches 64
```

For training, remove the final check/benchmark arguments and use the separate
output directory `our_data/policy_data/act_training/nn_v5_humanego_rgb_delta_clean_2000`.
Append `--resume` only with an existing restartable `last.pt` in that directory.
