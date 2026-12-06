# ZED HumanEgo visual preprocessing experiment

This separate version adapts the visual representation in the released
HumanEgo preprocessing pipeline to the existing 50 ZED demonstrations. It does
not change the original recordings or any existing ACT deployment package.

The adaptation removes the human arm/hand with Grounding DINO + SAM2 and LaMa,
then projects a common virtual gripper from the **same-frame current state**.
As in HumanEgo's task configuration, the protected manipulated objects are
specified with a text prompt: this ball/ring dataset uses `yellow ball . blue ring .` in
both training and robot inference. New tasks must change that configuration
and reprocess/retrain consistently; this is not an object-agnostic mask.
Deployment must remove the real robot arm and render the same virtual gripper
from the current robot feedback. Using the new checkpoint with unprocessed
robot RGB would retain the visual mismatch this experiment is intended to test.

The implementation lives in `preprocess/HumanEgoZED.py`; the shared training and
runtime image engine is `preprocess/EmbodimentCleanRGB.py`. The source model
weights are reused from the existing local cache. No depth arrays are loaded.
Camera intrinsics, extrinsics, and the fixed pinch-to-flange transform are used
for rendering only; they are not additional ACT inputs.

```bash
/home/operator/anaconda3/envs/humanego/bin/python \
  scripts/preprocess_humanego_object_rgb.py --check-determinism
```

The output is
`our_data/policy_data/act_training/prepared_humanego_object_rgb/`:

- `episodes/*.npz`: model RGB plus unchanged state, labels, timestamps, validity,
  and camera geometry. `arm_removal_mask` and `protected_object_mask` are
  included for QA, not model inputs. Protected visible object pixels are
  preserved exactly in the cleaned image before the virtual-gripper overlay.
- `comparisons/*.mp4`: each complete episode, with original RGB, removal mask,
  LaMa output, and final virtual-gripper input side by side.
- `comparisons/<episode>/*.png`: sample frames and grasp-state transitions.
- `diagnostics/*.json`: every frame's mask, renderer, and timing diagnostics.
- `preparation_report.json`, `contract_qa.json`, `runtime_contract.json`, and
  `source_manifest.json`: completeness, exact label/state checks, the shared
  runtime contract, and source/model hashes.
- `split.json`: the existing 48/1/1 episode split, copied unchanged.

The identifier is `humanego_lama_virtual_gripper_v1`. Current-state vectors and
all future action labels remain bitwise identical to the previous prepared
data. The current state remains the existing causal human-derived flange proxy;
the target remains the offline nn_v5 smoothed trajectory. Their existing
estimator differences are not corrected by this visual experiment.

This is a **visual ablation using ACT**, not a full reproduction of HumanEgo's
object-centric interaction tokens (ICT), object tracking, or flow-matching
policy. Segmentation and inpainting can fail, especially when the hand occludes
the manipulated object. Inpainting synthesizes hidden pixels; it does not
recover the true object appearance. Inspect the supplied comparisons and use
robot-only deployment validation to assess whether the domain gap is reduced.
