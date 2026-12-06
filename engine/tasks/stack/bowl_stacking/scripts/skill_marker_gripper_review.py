"""Preview-only pick-phase repair and brief closure stabilization.

The binary grasp label and orientation are immutable. New variants live beside
the old exports; this module does not change training or robot inference.
"""
from __future__ import annotations

import json
import numpy as np

from skill_marker_repair import repair_span_xyz


def first_close(data):
    state = data['grasp_state']
    known = data['grasp_valid'].astype(bool)
    edges = np.flatnonzero((state[:-1] == 0) & (state[1:] == 1)
                           & known[:-1] & known[1:]) + 1
    return int(edges[0]) if len(edges) else None


def replace_xyz(source, xyz, extra, invalid=None):
    out = {k: v.copy() for k, v in source.items()}
    out['T_marker_grasp'][:, :3, 3] = xyz
    out['position_marker_m'] = xyz.copy()
    out['action'][:, :3] = xyz
    if invalid is not None:
        out['pose_valid'] &= ~invalid
        out['action_valid'] &= ~invalid
    meta = json.loads(str(out['metadata_json']))
    meta.update(extra, preview_candidate=True, offline_future_frames_used=True,
                original_grasp_and_rotation_preserved=True)
    out['metadata_json'] = np.asarray(json.dumps(meta))
    return out


def pick_only(source, targets, tolerance_m):
    """Use reliable XYZ brackets strictly BEFORE the first close edge."""
    if not 0 < tolerance_m <= .02:
        raise ValueError('Expected a 0–20 mm backtrack tolerance')
    c = first_close(source)
    if c is None:
        raise ValueError('No valid first close edge')
    pick = targets['pick']
    target = np.asarray(pick['position_marker_m'], float)
    if target.shape != (3,) or not np.isfinite(target).all() or pick['scatter_max_m'] > .03:
        raise ValueError('Unreliable pick target')
    xyz = source['position_marker_m'].copy()
    valid = source['pose_valid'] & source['action_valid']
    repaired, changed, bad, bridges = repair_span_xyz(
        xyz[:c], source['time_s'][:c], target, valid[:c], tolerance=tolerance_m)
    xyz[:c] = repaired
    unresolved = np.zeros(len(xyz), bool); unresolved[:c] = bad
    mask = np.zeros(len(xyz), bool); mask[:c] = changed
    out = replace_xyz(source, xyz, dict(stage='pick_only_xyz_interpolation',
        distance_tolerance_m=tolerance_m, phase_end_exclusive=c,
        closed_transport_distance_constrained=False), unresolved)
    out.update(xyz_repair_mask=mask, xyz_unresolved_mask=unresolved,
               closure_hold_mask=np.zeros(len(xyz), bool),
               closure_blend_mask=np.zeros(len(xyz), bool))
    pairs = valid[1:c] & valid[:c-1] & (np.diff(source['time_s'][:c]) <= .12)
    count = lambda x: int(((np.diff(np.linalg.norm(x[:c]-target, axis=1)) > tolerance_m) & pairs).sum())
    report = dict(status='needs_review' if bad.any() else 'passed', close_row=c,
        tolerance_mm=tolerance_m*1000, phase='before_first_close_only',
        changed_frames=int(mask.sum()), unresolved_rows=np.flatnonzero(unresolved),
        backtracks_before=count(source['position_marker_m']), backtracks_after=count(xyz),
        bridges=bridges, closed_transport_exactly_preserved=True,
        max_change_mm=float(np.nanmax(np.linalg.norm(xyz-source['position_marker_m'], axis=1))*1000))
    np.testing.assert_array_equal(out['action'][c:], source['action'][c:])
    return out, report


def stabilize_close(source, hold_s=.2, blend_s=.3, max_change_m=.05):
    """Hold XYZ at the last open frame, then smoothly rejoin original transport.

    The quintic blend has zero first and second derivative at both ends. It
    blends toward the moving original trajectory, matching it exactly after
    the local window. No invalid frame, marker gap, or reopening is bridged.
    """
    if hold_s <= 0 or blend_s <= 0:
        raise ValueError('Positive hold and blend durations required')
    c = first_close(source)
    if c is None:
        raise ValueError('No valid first close edge')
    times = source['time_s']; n = len(times)
    end = int(np.searchsorted(times, times[c]+hold_s+blend_s, side='left'))
    report = dict(status='skipped', close_row=c, hold_s=hold_s, blend_s=blend_s,
                  max_allowed_change_mm=max_change_m*1000)
    xyz = source['position_marker_m'].copy()
    hold = np.zeros(n, bool); blend = np.zeros(n, bool)
    if end >= n:
        reason = 'no_rejoin_frame'
    elif not source['action_valid'][c-1:end+1].all():
        reason = 'invalid_action_in_window'
    elif (np.diff(times[c-1:end+1]) > .12).any():
        reason = 'timestamp_gap'
    elif not (source['grasp_state'][c:end+1] == 1).all():
        reason = 'reopens_before_rejoin'
    else:
        elapsed = times[c:end]-times[c]
        u = np.clip((elapsed-hold_s)/blend_s, 0., 1.)
        alpha = u*u*u*(10.-15.*u+6.*u*u)
        anchor = xyz[c-1].copy()
        proposed = (1.-alpha[:, None])*anchor + alpha[:, None]*xyz[c:end]
        delta = np.linalg.norm(proposed-xyz[c:end], axis=1)
        if delta.max(initial=0) > max_change_m:
            reason = 'correction_exceeds_bound'
        else:
            xyz[c:end] = proposed
            hold[c:end] = elapsed <= hold_s+1e-9
            blend[c:end] = ~hold[c:end]
            reason = None
            report.update(status='passed', anchor_row=c-1, anchor_marker_m=anchor,
                rejoin_row=end, hold_rows=np.flatnonzero(hold), blend_rows=np.flatnonzero(blend),
                max_change_mm=float(delta.max(initial=0)*1000),
                before_close_step_mm=float(np.linalg.norm(source['position_marker_m'][c]-anchor)*1000),
                after_close_step_mm=float(np.linalg.norm(xyz[c]-anchor)*1000),
                tail_exactly_preserved=True)
    if reason:
        report['reason'] = reason
    source_meta = json.loads(str(source['metadata_json']))
    out = replace_xyz(source, xyz, dict(stage='brief_close_hold',
        closure_input_stage=source_meta.get('stage',source_meta.get('version','normal')),
        closure_hold_s=hold_s, closure_blend_s=blend_s,
        closure_stabilization_status=report['status'],
        closure_anchor='last_valid_open_frame', closed_transport_distance_constrained=False))
    out['closure_hold_mask'] = hold; out['closure_blend_mask'] = blend
    out['closure_xyz_change_mask'] = np.linalg.norm(xyz-source['position_marker_m'], axis=1) > 1e-12
    np.testing.assert_array_equal(out['action'][:, 3:], source['action'][:, 3:])
    if report['status'] == 'passed':
        np.testing.assert_array_equal(out['action'][end:], source['action'][end:])
    return out, report
