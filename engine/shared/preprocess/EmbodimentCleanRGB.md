# RGB embodiment canonicalization

`EmbodimentCleanRGB.py` implements the visual alignment part of HumanEgo:

1. Grounding DINO detects human hands/arms/sleeves during preprocessing, or the
   robot arm/gripper during deployment.
2. SAM2 segments the detected regions in the current RGB frame.
3. Visible task objects receive separate `yellow ball . blue ring .` masks for this
   collection task. The task prompt is identical during training and deployment.
4. LaMa inpaints the embodiment mask while protected object pixels remain exact.
5. A common virtual gripper is projected using the **current observed state**.

This is a visual alignment experiment with the existing ACT delta policy. It
does not reproduce the paper's Interaction-Centric Tokens or change action
labels. Inpainting synthesizes missing background and cannot recover true
occluded object appearance. Segmentation can fail; inspect the saved masks and
comparisons. No detection has an explicit diagnostic, never a guessed mask.

The public API accepts uint8 RGB. State order is current base-frame flange XYZ
in metres, `R[:, :2].reshape(6)` interleaved rotation columns, and grasp state
`0=open, 1=closed`. It accepts no future target, depth image, or trajectory.

```python
# At the beginning of the executable script, before importing ML runtimes.
# This may re-execute the script once with the CUDA library paths configured.
import sys
from pathlib import Path
repo = Path("/home/operator/code/HumanEgo")
sys.path.insert(0, str(repo / "preours"))
from post_process import prepare_cuda_runtime
prepare_cuda_runtime()

from preprocess.EmbodimentCleanRGB import (
    CleanImageEngine, CleanRGBConfig, CleanRGBObservationAdapter,
)

# Load the exact config recorded in the training dataset/run.
engine = CleanImageEngine(
    device="cuda", config=CleanRGBConfig(**training_contract["config"]),
)
adapter = CleanRGBObservationAdapter(
    engine, original_K, T_base_zed, T_flange_pinch_open,
    source_image_hw=(720, 1280), policy_image_hw=(180, 320),
    expected_contract=training_contract,
)
result = adapter(current_zed_left_rgb, synchronized_current_state10, domain="robot")
policy_rgb = result["rendered_rgb"]
# Feed policy_rgb and current_state10 to ACT; apply ordinary policy image/state
# normalization afterward. Calibration config is not a network input.
```

The task-object prompt is explicit configuration, not an all-object segmentation
claim. For a different task, configure its object names and recheck both domains.
Using the generic `object .` prompt was rejected in QA because it can protect
robot links as objects, leaving robot appearance in the supposedly clean image.

Both domains use the same resize (`INTER_AREA`), mask margin, inpainting,
object-preservation rule, gripper geometry/colors, and renderer. The only
domain-specific configuration is the embodiment detection text. Train and
deployment verify the same config/model hashes, allowing a different device.
The renderer uses
`inv(T_base_zed) @ T_base_flange_current @ T_flange_pinch_open`, with pinch
X=spread, +Y=approach and Z=palm normal, matching the original `VisualKpts`
four-segment geometry. There is no additional axis swap or reflection.

Cached weights are in `preours/post_cache/hub`; the known CUDA-compatible
ONNX Runtime is isolated in `preours/post_deps`. The `humanego` Python
environment already contains Torch, Transformers, SAM2, OpenCV and SciPy.
The preprocessing driver configures CUDA library search paths before importing
ONNX Runtime. CUDA initialization failure raises an error instead of silently
switching to CPU. This module never opens a robot connection or camera.

Run the geometric and exact pixel-preservation checks with:

```bash
'/home/operator/anaconda3/envs/humanego/bin/python' scripts/test_humanego_clean_rgb.py
```

Initial real-image QA is under
`our_data/policy_data/act_training/humanego_clean_engine_qa`. Its robot-domain
smoke image is **simulated**, not a real deployment recording. Robot-domain
segmentation still needs visual inspection on actual deployment images before
claiming visual alignment on the real scene.
