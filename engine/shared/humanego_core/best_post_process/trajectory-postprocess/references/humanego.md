# HumanEgo adapter

Locate the user's checkout containing `best_post_process/run.py`. The skill is stored under `best_post_process/trajectory-postprocess/`; its processing library is the enclosing `best_post_process` Python package. If the skill folder is copied elsewhere, locate the checkout explicitly; the standalone skill folder does not include a second copy of the code.

Read `<repo>/best_post_process/README.md` for input schemas, parameters and output meanings. The runnable files are:

- `objects.py`: yellow RGB mask or supplied single-object mask, robust aligned-depth surface position and rejection gates.
- `filtering.py`: `first_grasp_cycle` phase selection; reusable `repair_trajectory(..., processing_mask=...)` numerical core.
- `run.py`: nn_v5/raw RGB-D adapter, provenance, CSV/NPZ, RGB previews and plots.
- `example_config.json`: overrides for current 15 Hz yellow-object recordings.
- `test_post_process.py`: numerical and episode-integration tests.
- `verify.py`: independently checks saved event intervals, unchanged tails, rotations and smoothing bounds.

Run from the checkout root:

```bash
python3 -m best_post_process.run \
  --batch our_data/policy_data \
  --episode <actual-episode-basename> \
  --config best_post_process/example_config.json \
  --output best_post_process/<new-result-directory>

python3 -m unittest best_post_process.test_post_process -v
python3 -m best_post_process.verify --output best_post_process/<new-result-directory>
```

Requires Python 3.11+, NumPy, SciPy, OpenCV and Matplotlib. GPU is not needed. Select concrete existing episode names from the batch; repeat `--episode` for several, or use `--all-episodes` when all are in scope. Existing episode outputs are refused. Keep new variants in new output directories.

The adapter requires `grasp/<episode>/{metadata.json,frames.jsonl,frames/*.npz}` and `nn_v5/episodes/<episode>/grasp_center_camera_nn_v5_raw.npz`. It checks exact frame IDs/timestamps, rectified left intrinsics and a camera-frame grasp center. It does not accept robot-base flange trajectories as if they were camera-frame grasp centers.

The CLI currently selects only the first complete open→closed→open cycle and preserves reopening/tail exactly. To implement a user-requested different phase policy, change the selector/adapter with behavioral tests; the numerical core already accepts a boolean processing mask. No CLI flag silently enables all stages.

For supplied masks use `--mask-root <directory>`, containing `<episode>/<frame_index:06d>.png` at original image resolution. Require a single target instance; an empty mask represents missing observation. The default color method estimates a visible surface reference, not an object center or 6DoF pose. `orientation_valid` is false; PCA axes are diagnostic.

Inspect `report.json.phase_selection`, the preserved-tail equality result, changed frames in `trajectory.csv`, `comparison.png` and `previews/`. `results_yellow_v1` predates phase scoping; `results_first_cycle_v2` uses the user's current selection. Never use the older whole-episode example as the current phase policy.

New outputs are camera grasp references. A later explicitly requested training update must recompute compatible robot transforms and all derived action encodings/provenance in a new dataset variant; replacing only one XYZ array would leave inconsistent labels.
