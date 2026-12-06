# Experiment code and assets

| Directory | Contents |
| --- | --- |
| [`tasks/`](tasks/) | Task-specific recording preparation, geometry, replay and policy scripts |
| [`experiments/`](experiments/) | Paired training stages, zero-shot cross-embodiment transfer, mixed-embodiment co-training, and earlier experiments |
| [`shared/`](shared/) | Demonstration processing, trajectory optimization, shared HumanEgo-derived code and utilities |
| [`assets/`](assets/) | Robot models and meshes used for simulation |
| [`reference_data/`](reference_data/) | Bundled configurations, calibration, manifests and reference replay records |
| [`third_party/`](third_party/) | Preserved upstream HumanEgo reference implementation and related files |

Run `python -m ego2multi plan sim-data --task lemon` from the repository root to locate a workflow's scripts. Some experiment scripts refer to the historical layout by absolute or relative path. `python -m ego2multi workspace DIRECTORY` copies the mapped files to a fresh directory using the names in [`workspace-layout.json`](workspace-layout.json). The longest matching directory prefix takes precedence. This restores the original names of experiment folders and recorded episodes for execution while preserving file contents.

The workspace contains the inputs bundled here. Add the external artifacts and runtimes documented for the relevant workflow. [Workflow index](../docs/workflows/README.md)
