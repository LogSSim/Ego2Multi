"""Bounded offline radial optimization toward fixed pick and place references."""
from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
import sys

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, minimize

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from best_post_process.filtering import first_grasp_cycle, rotation_validity, segments


@dataclass(frozen=True)
class PickPlaceConfig:
    max_change_m: float = .025
    position_scale_m: float = .01
    acceleration_scale_m_s2: float = 4.
    smoothing_strength: float = .3
    max_frame_gap_s: float = .12
    monotonic_tolerance_m: float = 1e-7
    max_iterations: int = 1000

    def validate(self):
        for name in ('max_change_m', 'smoothing_strength', 'monotonic_tolerance_m'):
            if not np.isfinite(getattr(self, name)) or getattr(self, name) < 0:
                raise ValueError(f'{name} must be finite and nonnegative')
        for name in ('position_scale_m', 'acceleration_scale_m_s2', 'max_frame_gap_s'):
            if not np.isfinite(getattr(self, name)) or getattr(self, name) <= 0:
                raise ValueError(f'{name} must be finite and positive')
        if not isinstance(self.max_iterations, int) or self.max_iterations < 1:
            raise ValueError('max_iterations must be a positive integer')


def acceleration_matrix(time_s):
    count = len(time_s)
    matrix = np.zeros((max(0, count - 2), count))
    if count < 3:
        return matrix
    intervals = np.diff(time_s)
    factors = 2 / (intervals[:-1] + intervals[1:])
    centers = np.arange(count - 2)
    matrix[centers, centers] = factors / intervals[:-1]
    matrix[centers, centers + 1] = -factors * (1 / intervals[:-1] + 1 / intervals[1:])
    matrix[centers, centers + 2] = factors / intervals[1:]
    return matrix


def time_weights(time_s):
    if len(time_s) == 1:
        return np.ones(1)
    intervals = np.diff(time_s)
    weights = np.r_[intervals[0] / 2, (intervals[:-1] + intervals[1:]) / 2, intervals[-1] / 2]
    return weights / weights.sum()


def distance_metrics(position, target, tolerance):
    distances = np.linalg.norm(position - target, axis=1)
    increases = np.diff(distances)
    return dict(start_distance_m=float(distances[0]), end_distance_m=float(distances[-1]),
                increasing_pairs=int((increases > tolerance).sum()),
                max_increase_m=float(max(0., increases.max())) if len(increases) else 0.)


def optimize_phase(time_s, position, target, config=None):
    config = config or PickPlaceConfig()
    config.validate()
    time_s, position, target = np.asarray(time_s, float), np.asarray(position, float), np.asarray(target, float)
    count = len(time_s)
    if (not count or time_s.shape != (count,) or position.shape != (count, 3) or target.shape != (3,)
            or not np.isfinite(time_s).all() or not np.isfinite(position).all()
            or not np.isfinite(target).all() or (np.diff(time_s) <= 0).any()):
        raise ValueError('Require finite aligned positions, increasing times and one fixed target')
    radii = np.linalg.norm(position - target, axis=1)
    directions = np.divide(position - target, radii[:, None], out=np.zeros_like(position),
                           where=radii[:, None] > 1e-12)
    lower = np.maximum(0., radii - config.max_change_m)
    upper = radii + config.max_change_m
    lower[[0, -1]] = radii[[0, -1]]
    upper[[0, -1]] = radii[[0, -1]]
    at_target = radii <= 1e-12
    lower[at_target], upper[at_target] = 0., 0.
    required_lower = np.maximum.accumulate(lower[::-1])[::-1]
    report = dict(frames=count, fixed_endpoint_indices=[0, count - 1],
                  before=distance_metrics(position, target, config.monotonic_tolerance_m),
                  max_change_bound_m=config.max_change_m,
                  target_marker_m=target.tolist(), method='fixed-direction radial convex quadratic program')
    infeasible = required_lower > upper + 1e-10
    if infeasible.any():
        report.update(status='infeasible_bounds_or_fixed_endpoints', changed_frames=0,
                      infeasible_indices=np.flatnonzero(infeasible).tolist(),
                      bound_shortfall_m=float(np.max(required_lower - upper)),
                      after=report['before'], accepted=False)
        return position.copy(), report
    if count <= 2:
        report.update(status='unchanged_short_block', changed_frames=0, after=report['before'], accepted=True)
        return position.copy(), report
    weights = time_weights(time_s)
    fidelity = weights / config.position_scale_m**2
    acceleration = acceleration_matrix(time_s)
    acceleration_weights = (np.diff(time_s)[:-1] + np.diff(time_s)[1:]) / 2
    acceleration_weights /= acceleration_weights.sum()
    weighted = acceleration[:, :, None] * directions[None, :, :]
    weighted *= np.sqrt(acceleration_weights[:, None, None]) / config.acceleration_scale_m_s2
    smooth_matrix = weighted.transpose(0, 2, 1).reshape(-1, count)
    hessian = np.diag(fidelity) + config.smoothing_strength * smooth_matrix.T @ smooth_matrix
    linear = -fidelity * radii
    initial = np.minimum.accumulate(np.clip(radii, required_lower, upper))
    difference = np.eye(count)[:-1] - np.eye(count)[1:]
    objective_scale = max(1., float(np.max(np.diag(hessian))))

    def objective(values):
        return float((values @ hessian @ values + 2 * linear @ values) / objective_scale)

    def gradient(values):
        return 2 * (hessian @ values + linear) / objective_scale

    fit = minimize(objective, initial, jac=gradient, method='SLSQP',
                   bounds=Bounds(lower, upper),
                   constraints=LinearConstraint(difference, np.zeros(count - 1), np.full(count - 1, np.inf)),
                   options=dict(ftol=1e-12, maxiter=config.max_iterations))
    candidate = target + directions * fit.x[:, None]
    candidate[[0, -1]] = position[[0, -1]]
    changes = np.linalg.norm(candidate - position, axis=1)
    after = distance_metrics(candidate, target, config.monotonic_tolerance_m)
    accepted = (fit.success and np.isfinite(candidate).all() and after['increasing_pairs'] == 0
                and changes.max() <= config.max_change_m + 1e-8)
    if not accepted:
        report.update(status='optimizer_rejected', accepted=False, changed_frames=0,
                      optimizer_message=str(fit.message), optimizer_success=bool(fit.success),
                      attempted_after=after, after=report['before'])
        return position.copy(), report
    before_acceleration = acceleration @ position
    after_acceleration = acceleration @ candidate
    report.update(status='optimized', accepted=True, optimizer_message=str(fit.message),
                  optimizer_iterations=int(fit.nit), changed_frames=int((changes > 1e-10).sum()),
                  max_change_m=float(changes.max()), after=after,
                  acceleration_rms_before_m_s2=float(np.sqrt(np.mean(before_acceleration**2))),
                  acceleration_rms_after_m_s2=float(np.sqrt(np.mean(after_acceleration**2))))
    return candidate, report


def optimize_pick_place(time_s, frame_index, poses, pose_valid, grasp_state, grasp_valid,
                        pick_target_m, place_target_m, config=None):
    config = config or PickPlaceConfig()
    config.validate()
    time_s = np.asarray(time_s, float)
    frame_index, poses = np.asarray(frame_index), np.asarray(poses)
    pose_valid = np.asarray(pose_valid, bool)
    grasp_state, grasp_valid = np.asarray(grasp_state), np.asarray(grasp_valid, bool)
    count = len(time_s)
    if (not count or poses.shape != (count, 4, 4) or frame_index.shape != (count,)
            or pose_valid.shape != (count,) or grasp_state.shape != (count,) or grasp_valid.shape != (count,)
            or not np.issubdtype(frame_index.dtype, np.integer)
            or not np.isfinite(time_s).all() or (np.diff(time_s) <= 0).any()
            or (np.diff(frame_index) <= 0).any()):
        raise ValueError('Inconsistent trajectory identities or shape')
    for target in (pick_target_m, place_target_m):
        if np.asarray(target).shape != (3,) or not np.isfinite(target).all():
            raise ValueError('Pick and place targets must be finite fixed marker-frame XYZ')
    good = pose_valid & np.isfinite(poses).all(axis=(1, 2)) & rotation_validity(poses[:, :3, :3])
    if not np.array_equal(good, pose_valid):
        raise ValueError('A pose marked valid is nonfinite or contains a non-SO(3) rotation')
    selected, phase, selection = first_grasp_cycle(time_s, frame_index, grasp_state, grasp_valid,
                                                  config.max_frame_gap_s)
    if selection['status'] != 'selected_first_cycle':
        raise ValueError('No complete first grasp cycle: ' + selection['status'])
    optimized = poses.copy()
    changed = np.zeros(count, bool)
    target_track = np.full((count, 3), np.nan)
    reports = []
    for name, target in [('approach', np.asarray(pick_target_m, float)),
                         ('closed_transport', np.asarray(place_target_m, float))]:
        phase_mask = selected & (phase == name)
        target_track[phase_mask] = target
        blocks = segments(good & grasp_valid & phase_mask, time_s, frame_index,
                          grasp_state, config.max_frame_gap_s)
        for block in blocks:
            position, report = optimize_phase(time_s[block], poses[block, :3, 3], target, config)
            optimized[block, :3, 3] = position
            changed[block] = np.linalg.norm(position - poses[block, :3, 3], axis=1) > 1e-10
            reports.append(dict(report, phase=name, start_frame_index=int(frame_index[block[0]]),
                                end_frame_index=int(frame_index[block[-1]]),
                                source_array_indices=block.tolist()))
    np.testing.assert_array_equal(optimized[~selected], poses[~selected])
    np.testing.assert_array_equal(optimized[:, :3, :3], poses[:, :3, :3])
    np.testing.assert_array_equal(optimized[:, 3], poses[:, 3])
    rejected = [report for report in reports if not report['accepted']]
    report = dict(status='passed' if not rejected else 'partial_with_infeasible_or_rejected_blocks',
                  config=asdict(config), phase_selection=selection, blocks=reports,
                  changed_frames=int(changed.sum()), rejected_blocks=len(rejected),
                  exactly_preserved_tail_frames=int((~selected).sum()),
                  invalid_pose_frames_retained=int((~good).sum()),
                  orientation_unchanged=True, gripper_unchanged=True,
                  event_boundaries_unchanged=True, no_target_contact_or_surface_constraint=True,
                  radial_directions_unchanged=True, future_frames_used=True,
                  monotonic_scope='within each valid continuous phase block; no cross-gap or event constraints')
    return dict(T_marker_grasp=optimized, processing_mask=selected, phase=phase,
                position_changed=changed, target_position_marker_m=target_track,
                frame_index=frame_index.copy(), time_s=time_s.copy(), pose_valid=pose_valid.copy(),
                grasp_state=grasp_state.copy(), grasp_valid=grasp_valid.copy()), report
