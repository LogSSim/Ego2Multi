"""Bounded release waypoint repair using a reconstructed target and simulated grip."""

import numpy as np


XYZ_CAP_M = .040
APPROACH_S = .80
HOLD_BEFORE_OPEN_S = .18
RETURN_S = .40
BASE_CLEARANCE_M = .004
APPROACH_CLEARANCE_M = .012


def smoothstep(value):
    u = np.clip(value, 0., 1.)
    return u**3 * (10. + u * (-15. + 6. * u))


def optimize_release(env, index, actions, baseline, cycle, tracks):
    """Blend to a centered, low-velocity release while keeping the measured event."""
    original = actions["T_marker_grasp"]
    if baseline["failure_stage"] != "release_or_stack" or cycle is None:
        return original, dict(status="not_a_failed_release", changed_frames=0)

    start, stop = baseline["first_source_row"], baseline["exclusive_stop_row"]
    close, reopen = cycle
    times = actions["time_s"]
    if times[reopen] - times[close] < .45 or stop <= reopen + 1:
        return original, dict(status="insufficient_release_window", changed_frames=0)
    seconds = times[start:stop] - times[reopen]
    rows = np.arange(start, stop)
    upright = tracks["red_up"] >= .92
    held = np.flatnonzero((rows >= close) & (rows < reopen) & (seconds >= -.65)
                         & tracks["bilateral"] & ~tracks["green_contact"] & upright)
    if len(held) < 2:
        return original, dict(status="insufficient_free_bilateral_grip", changed_frames=0)
    held = held[seconds[held] >= seconds[held[-1]] - .33]
    if len(held) < 2:
        return original, dict(status="insufficient_recent_bilateral_grip", changed_frames=0)

    grip = tracks["hand"][held]
    deltas = grip[:, :3, 3] - tracks["red"][held]
    local_deltas = np.einsum("ni,nij->nj", deltas, grip[:, :3, :3])
    offset = np.median(local_deltas, axis=0)
    residual = float(np.median(np.linalg.norm(local_deltas - offset, axis=1)))
    if residual > .008 or np.linalg.norm(offset) > 2 * env.half_edge:
        return original, dict(status="unreliable_grip_offset", changed_frames=0,
                              median_fit_residual_m=residual)

    # Green's settled pose is from the same RGB-D reconstruction used by the
    # baseline replay. The object-in-gripper offset is inferred from its contacts.
    target_red = tracks["green"][0] + [0., 0., 2 * env.half_edge + BASE_CLEARANCE_M]
    commands = original[start:stop]
    lead = min(APPROACH_S, times[reopen] - times[close])
    approach = smoothstep((seconds + lead) / (lead - HOLD_BEFORE_OPEN_S))
    withdraw = 1. - smoothstep(seconds / RETURN_S)
    blend = approach * withdraw
    hover = APPROACH_CLEARANCE_M * (1. - approach)
    targets = target_red + commands[:, :3, :3] @ offset
    targets[:, 2] += hover
    correction = blend[:, None] * (targets - commands[:, :3, 3])
    magnitude = np.linalg.norm(correction, axis=1)
    correction *= (XYZ_CAP_M / np.maximum(XYZ_CAP_M, magnitude))[:, None]
    result = original.copy()
    result[start:stop, :3, 3] += correction
    changed = np.linalg.norm(correction, axis=1) > 1e-9
    return result, dict(
        status="optimized", changed_frames=int(changed.sum()), limit_m=XYZ_CAP_M,
        timer_s=dict(approach=APPROACH_S, hold_before_open=HOLD_BEFORE_OPEN_S, return_to_demo=RETURN_S),
        clearance_m=dict(release=BASE_CLEARANCE_M, extra_approach=APPROACH_CLEARANCE_M),
        target_red_world_m=target_red.tolist(), tcp_offset_gripper_m=offset.tolist(),
        offset_source="bilateral contacts in the unmodified MuJoCo trace",
        offset_source_frames=actions["frame_index"][rows[held]].tolist(), median_fit_residual_m=residual,
        approach_window_first_frame=int(actions["frame_index"][rows[changed][0]]) if changed.any() else None,
        approach_window_last_frame=int(actions["frame_index"][rows[changed][-1]]) if changed.any() else None,
        release_frame=int(actions["frame_index"][reopen]),
        reopen_xyz_delta_m=correction[reopen - start].tolist(), capped_frames=int((magnitude > XYZ_CAP_M).sum()),
    )
