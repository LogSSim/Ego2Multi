<h1 align="center">📹 Ego2Multi</h1>

<p align="center"><strong>Zero-Shot Transfer from Human Egocentric Demonstrations<br>to Multi-View Robot Manipulation</strong></p>

<p align="center"><a href="https://logssim.github.io/Ego2Multi-website/"><strong>Project page</strong></a> · <a href="https://arxiv.org/abs/2612.09895"><strong>arXiv</strong></a></p>

<p align="center">
  <a href="#quick-start"><img alt="Quick start" src="docs/assets/badge-quick-start.png" height="32"></a>
  <a href="#benchmarks"><img alt="Benchmarks" src="docs/assets/badge-benchmarks.png" height="32"></a>
  <a href="hardware/README.md"><img alt="Camera mount hardware" src="docs/assets/badge-hardware.png" height="32"></a>
  <a href="docs/README_zh.md"><img alt="Chinese documentation" src="docs/assets/badge-zh.png" height="32"></a>
</p>

<p align="center">
  <img src="docs/assets/ego2multi-overview.png" width="960" alt="Ego2Multi overview. A head-mounted camera records a human demonstration, MuJoCo replays it to generate a synchronized side view, and a robot executes the policy with fixed front and side cameras.">
</p>

**Ego2Multi trains multi-view robot policies from human demonstrations recorded with a single head-mounted RGB-D camera.** It maps 3D trajectories and gripper actions into a shared tabletop marker frame, then replays them in MuJoCo to render calibrated side views. A dual-view flow-matching policy learns from synchronized observations with shared action labels. Arm inpainting and a virtual-gripper overlay give the policy a consistent visual representation across human, simulated, and robot views.

## From a head-mounted camera to a robot policy

1. **Print and assemble the camera mount.** Use the shared head ring and the cradle for your camera. The STL download and assembly instructions cover ZED Mini and RealSense D435. [Camera mount guide](hardware/README.md)
2. **Record a demonstration.** Fix a measured AprilTag to the table and record the task from the head-mounted ZED. The recorder saves synchronized stereo RGB, left-aligned depth in metres, calibration and device timestamps to `episode.hdf5`. [Recorder source](ego2multi/record_zed.py) · [Capture commands](docs/workflows/reproduction.md#2-record-a-demonstration)
3. **Extract marker-frame actions.** Convert the capture to per-frame files, estimate camera poses relative to the tag, then follow the processing skill for 3D pinch tracking, gripper pose and opening, arm removal and virtual-gripper rendering. Keep the timestamp and validity of each 10D action. [Processing skill](engine/shared/demonstration_pipeline/SKILL.md) · [Preprocessing steps](docs/workflows/reproduction.md#3-process-the-demonstration)
4. **Replay in MuJoCo.** Fit a metric scene from a clear RGB-D frame and replay the marker-frame trajectory. Render a fixed side camera at the same timestamps as the recorded head view. [Real-to-Sim steps](docs/workflows/reproduction.md#4-build-the-scene-and-render-the-side-view)
5. **Train and evaluate.** Pair the processed head view with the rendered side view and shared actions for dual-view flow matching. Simulation experiments also use fully rendered pairs. [Training workflows](docs/workflows/reproduction.md#5-train-and-evaluate-the-policy)
6. **Deploy with two real cameras.** Run the frozen policy on fixed front and side views, transform its marker-frame targets to the robot base, and execute them with the robot's IK and gripper interface. [Deployment interface](docs/workflows/reproduction.md#6-connect-the-real-robot)

The current release contains the recorder, preprocessing components, and experiment code. New captures need task configuration and the external perception weights. The paper's datasets, policy checkpoints, and xArm/ARX R5 deployment runner are outside this release. [Inputs and release coverage](docs/workflows/reproduction.md)

## Benchmarks

The paper evaluates three tasks: 🍋 **lemon into a ring**, 🟥 **red block into a bowl**, and 🧱 **block stacking**. These results use the paper's hardest front-view occlusion condition in simulation and its physical occlusion condition on real robots.

| Evaluation | Training replay | Single-view Marker | Ego2Multi |
| --- | --- | ---: | ---: |
| Simulation · Zero-shot cross-embodiment transfer (Fig. 4) | Standalone gripper replay, then transfer to four simulated arms | 8.1% | **76.6%** |
| Simulation · Mixed-embodiment co-training (Fig. 6) | Joint training on replay from four simulated robot embodiments | 13.8% | **84.2%** |
| Physical xArm and ARX R5 · Fig. 5 | Recorded head view paired with standalone-gripper side replay | 14.2% | **70.8%** |

Both simulation experiments evaluate xArm7, Franka Panda, UR5e, and ARX R5. The bundled co-training results table covers **14,400** closed-loop trials across three tasks, four robots, three policy variants, and four test conditions. The paper reports **76.7%** overall on the physical robots across clear and occluded views. [Mixed-embodiment co-training results (CSV)](results/setting2_success_rates.csv)

## Quick start

Run the workflow browser from the repository root with **Python 3.10+**. It uses the standard library.

```bash
python -m ego2multi list
python -m ego2multi plan sim-data --task lemon
python -m ego2multi plan hybrid-train --task red
python -m ego2multi doctor
```

`list` shows the workflows and supported tasks. `plan` locates the experiment scripts. `doctor` checks the availability of their sources and external inputs. Run the workflow scripts for actual training and evaluation.

| Stage | CLI entry |
| --- | --- |
| Demonstration preprocessing and trajectory fitting | `plan preprocess`, `plan trajectory` |
| MuJoCo scene reconstruction and replay rendering | `plan scene`, `plan sim-data` |
| Simulation policy training and evaluation | `plan sim-train`, `plan sim-eval` |
| Recorded head view with simulated right view | `plan hybrid-train` |

Add `--task lemon`, `--task red`, or `--task stack` where supported. Hybrid-view recipes cover Lemon and Red. [Workflow index](docs/workflows/README.md)

## Reproduce experiments

1. **Prepare the runtimes.** The archived runs used separate Linux environments for simulation and training. The simulation environment used Python 3.11.13 and PyTorch 2.2.0+cu121. The training environment used Python 3.12.11 and PyTorch 2.8.0+cu128. The environment notes record installed versions and task-specific import paths. [Runtime snapshots](docs/environment/README.md)
2. **Create the experiment workspace.** The command below copies bundled engine files into the historical layout expected by the experiment scripts. Use a fresh destination with a writable parent directory.

   ```bash
   python -m ego2multi workspace /opt/ego2multi/workspace
   ```

3. **Supply external artifacts.** Depending on the workflow, provide the original recordings and calibration, packed HDF5 episodes, checkpoints, compiled MuJoCo scenes, and matching runtime dependencies. Rechecking the historical results also requires the original experiment receipts. [Artifact provenance](docs/provenance/README.md)

To check a specific experiment before launch, point `doctor` to your actual external paths.

```bash
python -m ego2multi doctor --workflow sim-eval --task lemon --strict \
  --data-root /path/to/data/humanego \
  --output-root /path/to/others/humanego \
  --sim-python /path/to/sim/bin/python
```

The preflight flags configure the checks. The workflow scripts resolve their own runtime paths and verify artifacts during execution. [Mixed-embodiment co-training guide](docs/workflows/setting2.md) · [Hybrid-view training](docs/workflows/hybrid/README.md) · [Zero-shot cross-embodiment transfer scripts](engine/experiments/setting1/)

## Repository map

| Path | Contents |
| --- | --- |
| [`ego2multi/`](ego2multi/) | ZED recorder, workflow browser, preflight checks, and workspace setup |
| [`engine/`](engine/README.md) | Task implementations, experiment scripts, shared code, models and scene assets |
| [`docs/`](docs/) | Workflow guides, dependency snapshots, and provenance |
| [`hardware/`](hardware/) | CAD generators, geometry reports, and assembly guides |
| [`results/`](results/) | Mixed-embodiment co-training results |
| [`tests/`](tests/) | CLI and workspace setup regression tests |

Run the tests with `python -m unittest discover -s tests -v`.

## Acknowledgments

Ego2Multi builds on HumanEgo's visual representation and policy pipeline, uses MuJoCo for replay and simulation, and uses LaMa for arm inpainting. [HumanEgo](https://github.com/TX-Leo/HumanEgo) · [MuJoCo](https://github.com/google-deepmind/mujoco) · [LaMa](https://github.com/advimman/lama)

Bundled third-party code and assets retain their component licenses. The bundled HumanEgo code carries the PolyForm Noncommercial 1.0.0 license. [HumanEgo license](engine/shared/humanego_core/LICENSE)
