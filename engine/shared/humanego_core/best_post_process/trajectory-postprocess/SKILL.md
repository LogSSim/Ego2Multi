---
name: trajectory-postprocess
description: Filter and smooth recorded manipulation trajectories with explicit grasp/release phase selection, optional object-position evidence, bounded interpolation, and before/after review. Use for offline robot or human-demonstration trajectory cleanup; live motion execution and policy training are separate tasks.
---

# Task trajectory postprocessing

Produce a separate, traceable trajectory result for the user's selected task stages. Preserve physical motion and event timing; an object-distance constraint is evidence for an outlier, not a command to pull the entire path toward an object.

## Establish the data contract

Inspect the trajectory schema and current task context for coordinate frame, units, controlled point (fingertip/grasp center, TCP or flange), timestamps, validity and gripper convention. Inspect existing task-specific processing before choosing a new method. Ask only for missing facts that affect the result, such as which object is grasped when the scene contains several.

Compare object and trajectory positions in the same calibrated frame. A flange can be far from a grasped object because of the tool offset; compare a compatible contact/grasp reference instead. A moving camera requires per-frame frame alignment. Preserve original frame identities and timestamps rather than silently resampling.

## Select the authorized phases

Use the user's stated stages, not a universal whole-episode filter. Explain the interval interpretation when natural language is ambiguous. Derive boundaries from reliable saved gripper/contact events or an explicit task segmentation; never infer real contact solely from a binary command.

For this repository's current request, process **start through first closure**, then **first closure through the following reopening**, as two separate intervals. The reopening frame and all subsequent retreat frames are copied exactly and excluded from filter context. A missing closure/reopening, an uncertain event or an event inside a frame/time gap must be reported, not silently replaced by full-episode processing. Other tasks may select different phases or multiple cycles when requested.

## Estimate the target when useful

Use actual image/geometry measurements or trusted saved object tracks. Keep object identity separate from other targets. Track the object over time when it moves. Reuse a suitable segmentation model, supplied single-instance masks, or a documented task-specific detector; color thresholds are only appropriate when the scene supports them.

Reject ambiguous identity, inadequate depth and implausible object jumps. Disable the object constraint when evidence is missing. Distinguish visible surface reference, geometric center and full pose; a symmetric object may not have observable orientation. Do not invent an object pose from the hand path and then use it to validate that same path.

## Repair and smooth

Choose thresholds in physical units and actual time, with the task speed, sample rate and object size in mind. Combine deviation from neighboring trajectory motion with reliable object proximity where available. Approach/retreat far from the object can be correct.

Repair short interior excursions or short missing gaps only when reliable original endpoints bracket them and the proposed connection is plausible. Keep source, repair reason and endpoint identities. Use time-aware linear interpolation for position by default; justify a higher-order interpolant if needed. Use SLERP/SO(3) operations for rotations, not independent Euler-component averaging.

Smooth within selected continuous valid stages, preserving event boundaries and limiting displacement. Do not propagate unresolved spikes into adjacent frames through smoothing. Preserve excluded samples exactly, including validity and event labels. Flag long/unsupported gaps, sustained drift and ambiguous motion for review instead of hiding them with interpolation.

## Deliver and validate

Write new outputs with the raw reference, changed-frame masks, phase mask, parameters, input provenance and quality metrics. Generate time plots and representative RGB/3D overlays when images are available. Check timestamp/event preservation, excluded-sample equality and valid rotations. Exercise short spikes, normal transport, missing observations, event boundaries and no-extrapolation behavior with relevant tests.

Use a small representative real recording to inspect detection and phase selection before scaling up. Report actual repair counts separately from smoothing changes and measurement coverage separately from accuracy. Explain unresolved limitations. Cleanup alone does not authorize publishing new training labels or executing robot motions; follow the user's requested scope.

For the existing HumanEgo implementation, read [references/humanego.md](references/humanego.md). For a different dataset, adapt the contract and phase selector rather than assuming the HumanEgo layout or yellow-object thresholds.
