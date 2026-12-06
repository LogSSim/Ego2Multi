#!/usr/bin/env python3
"""Read-only numerical audit of grasp transitions in saved camera trajectories.

Reports SO(3) angles separately from Euler-coordinate wrapping, and separates
the original WiLoR displacement from the additive depth-correction change.
It neither changes source trajectories nor smooths or commands a robot.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[1]


def finite_json(value):
    if isinstance(value, np.ndarray):
        return finite_json(value.tolist())
    if isinstance(value, np.generic):
        return finite_json(value.item())
    if isinstance(value, dict):
        return {str(k): finite_json(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [finite_json(v) for v in value]
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


def load(path):
    with np.load(path, allow_pickle=False) as source:
        return {key: source[key].copy() for key in source.files}


def distribution(values):
    a = np.asarray(values)
    a = a[np.isfinite(a)]
    return {"count": len(a), **({
        "min": float(a.min()), "median": float(np.median(a)),
        "p90": float(np.percentile(a, 90)), "p95": float(np.percentile(a, 95)),
        "p99": float(np.percentile(a, 99)), "max": float(a.max()),
        "mean": float(a.mean()),
    } if len(a) else {})}


def empirical_percentile(value, values):
    values = np.asarray(values)
    values = values[np.isfinite(values)]
    return 100.0 * float(np.mean(values <= value)) if len(values) else np.nan


def diff_rows(a):
    result = np.full_like(a, np.nan, dtype=np.float64)
    result[1:] = np.diff(a, axis=0)
    return result


def segment_unwrap(rpy, valid):
    """Never unwrap across invalid intervals."""
    out = rpy.copy()
    i = 0
    while i < len(rpy):
        if not valid[i]:
            i += 1
            continue
        j = i + 1
        while j < len(rpy) and valid[j]:
            j += 1
        out[i:j] = np.unwrap(rpy[i:j], axis=0)
        i = j
    return out


def audit_episode(ep):
    fused_path = ep / "sapiens2_depth_fused_actions.npz"
    wilor_path = ep / "wilor_robot_actions.npz"
    f, w = load(fused_path), load(wilor_path)
    for key in ("frame_index", "zed_image_timestamp_ns", "grasp_state", "valid"):
        np.testing.assert_array_equal(f[key], w[key])
    t, tw = f["T_camera_gripper"], w["T_camera_gripper"]
    np.testing.assert_array_equal(t[:, :3, :3], tw[:, :3, :3])
    np.testing.assert_allclose(t[:, :3, 3] - tw[:, :3, 3], f["translation_offset_m"], atol=1e-12)
    valid, ids, grasp = f["valid"], f["frame_index"], f["grasp_state"]
    n = len(ids)
    pair = np.r_[False, valid[:-1] & valid[1:]]
    dt = np.r_[np.nan, np.diff(f["zed_image_timestamp_ns"]) * 1e-9]
    assert (dt[1:] > 0).all()
    delta = diff_rows(t[:, :3, 3]) * 1000
    delta_w = diff_rows(tw[:, :3, 3]) * 1000
    delta_offset = diff_rows(f["translation_offset_m"]) * 1000
    np.testing.assert_allclose(delta[pair], (delta_w + delta_offset)[pair], atol=1e-10)
    position_step = np.linalg.norm(delta, axis=1)
    wilor_step = np.linalg.norm(delta_w, axis=1)
    offset_step = np.linalg.norm(delta_offset, axis=1)
    angle = np.full(n, np.nan)
    pair_indices = np.flatnonzero(pair)
    relative_rotations = np.einsum("nji,njk->nik", t[pair_indices - 1, :3, :3], t[pair_indices, :3, :3])
    angle[pair] = np.rad2deg(Rotation.from_matrix(relative_rotations).magnitude())
    rpy = f["action_camera_xyz_rpy_grasp"][:, 3:6]
    rpy_delta = np.rad2deg(diff_rows(rpy))
    rpy_unwrapped_delta = np.rad2deg(diff_rows(segment_unwrap(rpy, valid)))
    gap = f["pinch_distance_m"] * 1000
    gap_delta = diff_rows(gap)
    sources = f["position_source"]
    source_changed = np.r_[False, sources[:-1] != sources[1:]] & pair
    transition = np.r_[False, grasp[:-1] != grasp[1:]] & pair
    transition_indices = np.flatnonzero(transition)
    near = np.zeros(n, bool)
    for i in transition_indices:
        near[max(1, i - 3):min(n, i + 4)] = True
    near &= pair
    for a in (position_step, wilor_step, offset_step, rpy_delta, rpy_unwrapped_delta, gap_delta):
        a[~pair] = np.nan
    rows = []
    for i in range(n):
        rows.append(dict(
            row=i, frame_index=int(ids[i]), time_s=float(f["time_s"][i]),
            previous_frame_index=int(ids[i - 1]) if i else None,
            pair_valid=bool(pair[i]), dt_s=float(dt[i]),
            grasp_previous=int(grasp[i - 1]) if i else None,
            grasp_state=int(grasp[i]), grasp_state_raw=int(f["grasp_state_raw"][i]),
            grasp_changed=bool(transition[i]), near_transition_plus_minus_3=bool(near[i]),
            pinch_gap_mm=float(gap[i]), pinch_gap_step_mm=float(gap_delta[i]),
            pinch_ratio=float(f["pinch_ratio"][i]),
            position_mm=t[i, :3, 3] * 1000,
            position_step_mm=float(position_step[i]), position_delta_mm=delta[i],
            wilor_position_step_mm=float(wilor_step[i]), wilor_position_delta_mm=delta_w[i],
            depth_offset_step_mm=float(offset_step[i]), depth_offset_delta_mm=delta_offset[i],
            speed_m_s=float(position_step[i] / 1000 / dt[i]),
            rotation_step_so3_deg=float(angle[i]), angular_speed_deg_s=float(angle[i] / dt[i]),
            rpy_deg=np.rad2deg(rpy[i]), rpy_direct_delta_deg=rpy_delta[i],
            rpy_unwrapped_delta_deg=rpy_unwrapped_delta[i],
            position_source_previous=str(sources[i - 1]) if i else None,
            position_source=str(sources[i]), position_source_changed=bool(source_changed[i]),
            depth_support_count=int(f["depth_support_count"][i]),
            anchor_inlier_indices=np.flatnonzero(f["anchor_inlier"][i]),
            orientation_fallback=bool(f["pose_orientation_fallback"][i]),
            orientation_sign_flip=bool(f["pose_sign_consistency_flip"][i]),
        ))

    metrics = dict(position_step_mm=position_step, wilor_position_step_mm=wilor_step,
                   depth_offset_step_mm=offset_step, rotation_step_so3_deg=angle,
                   absolute_gap_step_mm=np.abs(gap_delta), dt_s=dt)
    strata = dict(all_steps=pair, grasp_transition_steps=transition,
                  nontransition_steps=pair & ~transition, within_three_steps_of_transition=near,
                  outside_transition_neighborhood=pair & ~near,
                  depth_source_changed=source_changed, depth_source_unchanged=pair & ~source_changed)
    summary = {name: {metric: distribution(a[mask]) for metric, a in metrics.items()}
               for name, mask in strata.items()}
    events = []
    for i in transition_indices:
        neighborhood = list(range(max(1, int(i) - 3), min(n, int(i) + 4)))
        events.append(dict(
            **rows[i],
            step_percentile_within_episode=dict(position=empirical_percentile(position_step[i], position_step),
                                               so3_rotation=empirical_percentile(angle[i], angle)),
            neighborhood_definition="Steps ending at rows i-3 through i+3; each row is previous frame -> row frame",
            neighborhood=[rows[j] for j in neighborhood],
            neighborhood_max_position_step_mm=float(np.nanmax(position_step[neighborhood])),
            neighborhood_max_rotation_step_deg=float(np.nanmax(angle[neighborhood])),
        ))
    euler_wrap = pair & np.any(np.abs(rpy_delta) > 180, axis=1)
    top = {}
    for metric in ("position_step_mm", "rotation_step_so3_deg", "depth_offset_step_mm"):
        a = metrics[metric]
        order = np.flatnonzero(pair)[np.argsort(a[pair])[::-1]][:10]
        top[metric] = [rows[i] for i in order]
    source_files = []
    for path in (fused_path, wilor_path):
        source_files.append(dict(path=str(path.resolve()), bytes=path.stat().st_size,
                                 sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
    return dict(episode=ep.name, frames=n, source_files=source_files,
                rotation_identical_to_wilor=True, grasp_identical_to_wilor=True,
                position_equals_wilor_plus_depth_offset=True,
                transition_count=len(events), closed_frames=int(np.sum(grasp == 1)),
                summary=summary, transitions=events, largest_steps=top,
                euler_branch_wraps=[rows[i] for i in np.flatnonzero(euler_wrap)],
                depth_source_transitions=[rows[i] for i in np.flatnonzero(source_changed)],
                frame_steps=rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=ROOT / "new_data")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    paths = sorted(args.data_root.glob("episode_*/sapiens2_depth_fused_actions.npz"))
    if not paths:
        raise FileNotFoundError("No sapiens2_depth_fused_actions.npz files found")
    episodes = [audit_episode(path.parent) for path in paths]
    report = dict(schema_version=1,
                  measurement="Adjacent valid poses in ZED left optical camera coordinates; no robot calibration",
                  angles="SO(3) geodesic angle of R_previous.T @ R_current; Euler unwrap is diagnostic only",
                  timing="Actual ZED nanosecond timestamps; step metrics are not a continuous-time smoothness guarantee",
                  source_integrity="Inputs read only; SHA256 digests recorded; no smoothing or reconstruction performed",
                  interpretation=[
                      "grasp_state is calculated after pose construction and does not control the saved XYZ or rotation.",
                      "gripper_open_fraction is binary 1-grasp_state, so it omits intermediate aperture states.",
                      "Both grasp and geometric pose depend on the same hand estimate; coincident events do not establish binary-state causation.",
                      "Depth source changes can add a position discontinuity even when the binary state is unchanged.",
                      "A raw Euler-angle jump near 360 degrees is a coordinate branch crossing, not a comparable physical rotation.",
                      "Without pose/contact ground truth, movement cannot be separated conclusively from model error.",
                  ], episodes=episodes)
    output = args.output or args.data_root / "gripper_transition_diagnostics" / "audit.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(finite_json(report), indent=2, allow_nan=False) + "\n")
    for e in episodes:
        print(e["episode"], "frames", e["frames"], "transitions", e["transition_count"])
        for v in e["transitions"]:
            print(f"  frame {v['previous_frame_index']}->{v['frame_index']}: "
                  f"grasp {v['grasp_previous']}->{v['grasp_state']}; "
                  f"XYZ {v['position_step_mm']:.2f} mm; SO3 {v['rotation_step_so3_deg']:.2f} deg; "
                  f"gap change {v['pinch_gap_step_mm']:.2f} mm; "
                  f"source {v['position_source_previous']}->{v['position_source']}")
    print(output)


if __name__ == "__main__":
    main()
