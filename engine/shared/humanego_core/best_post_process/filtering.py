"""Bounded excursion repair followed by time-domain position/SO(3) smoothing."""
from dataclasses import dataclass

import numpy as np
from scipy.spatial.transform import Rotation, Slerp


@dataclass(frozen=True)
class FilterConfig:
    max_bad_frames: int = 3
    max_repair_span_s: float = 0.35
    max_frame_gap_s: float = 0.12
    position_residual_m: float = 0.04
    jump_speed_m_s: float = 1.2
    bridge_speed_m_s: float = 0.8
    object_jump_speed_m_s: float = 0.45
    object_near_m: float = 0.12
    object_excess_m: float = 0.07
    object_speed_m_s: float = 1.0
    rotation_residual_deg: float = 30.0
    angular_jump_deg_s: float = 500.0
    angular_bridge_deg_s: float = 180.0
    smooth_sigma_s: float = 0.06
    max_smooth_change_m: float = 0.015
    max_smooth_change_deg: float = 8.0

    def validate(self):
        if not isinstance(self.max_bad_frames, int) or self.max_bad_frames < 1:
            raise ValueError('max_bad_frames must be a positive integer')
        for name, value in vars(self).items():
            if not np.isfinite(value) or value < 0:
                raise ValueError(f'{name} must be finite and nonnegative')
        if self.max_frame_gap_s <= 0 or self.max_repair_span_s <= 0:
            raise ValueError('Time limits must be positive')


def segments(valid, time_s, frame_index, states, max_gap_s):
    indices = np.flatnonzero(valid)
    if not len(indices):
        return []
    breaks = ((np.diff(indices) != 1)
              | (np.diff(frame_index[indices]) != 1)
              | (np.diff(time_s[indices]) > max_gap_s)
              | (np.diff(states[indices]) != 0))
    return np.split(indices, np.flatnonzero(breaks) + 1)


def rotation_distance(first, second):
    return np.rad2deg(Rotation.from_matrix(np.swapaxes(first, -1, -2) @ second).magnitude())


def rotation_validity(rotations):
    finite = np.isfinite(rotations).all(axis=(1, 2))
    valid = np.zeros(len(rotations), bool)
    selected = rotations[finite]
    valid[finite] = (np.max(np.abs(selected.transpose(0, 2, 1) @ selected - np.eye(3)),
                           axis=(1, 2)) < 1e-5) & (np.abs(np.linalg.det(selected) - 1) < 1e-5)
    return valid


def first_grasp_cycle(time_s, frame_index, states, state_valid, max_gap_s=0.12):
    """Select approach and first closed interval; reopening starts the untouched tail."""
    states = np.asarray(states)
    state_valid = np.asarray(state_valid, bool) & np.isin(states, [0, 1])
    selected = np.zeros(len(states), bool)
    phases = np.full(len(states), 'unselected', dtype='<U24')
    result = dict(status='no_complete_first_cycle', close_frame_index=None, reopen_frame_index=None,
                  selected_frames=0, preserved_frames=len(states))
    if not len(states) or not state_valid[0] or states[0] != 0:
        result['status'] = 'recording_does_not_start_open'
        return selected, phases, result
    close_index = None
    for index in range(1, len(states)):
        if not state_valid[index]:
            result['status'] = 'unknown_gripper_state_before_reopening'
            return selected, phases, result
        if states[index] == states[index - 1]:
            continue
        if (frame_index[index] - frame_index[index - 1] != 1
                or not 0 < time_s[index] - time_s[index - 1] <= max_gap_s):
            result['status'] = 'gripper_transition_inside_time_or_frame_gap'
            return selected, phases, result
        if close_index is None and states[index] == 1:
            close_index = index
        elif close_index is not None and states[index] == 0:
            selected[:index] = True
            phases[:close_index] = 'approach'
            phases[close_index:index] = 'closed_transport'
            phases[index:] = 'after_reopen_preserved'
            result.update(status='selected_first_cycle', close_frame_index=int(frame_index[close_index]),
                          reopen_frame_index=int(frame_index[index]), selected_frames=int(index),
                          preserved_frames=len(states) - int(index))
            return selected, phases, result
    return selected, phases, result


def repair_trajectory(time_s, frame_index, position, rotations, valid, states,
                      object_position=None, object_valid=None, object_radius=None,
                      config=None, processing_mask=None):
    config = config or FilterConfig()
    config.validate()
    time_s = np.asarray(time_s, float)
    frame_index = np.asarray(frame_index)
    position = np.asarray(position, float)
    rotations = np.asarray(rotations, float)
    states = np.asarray(states)
    valid = np.asarray(valid, bool)
    count = len(time_s)
    selected = np.ones(count, bool) if processing_mask is None else np.asarray(processing_mask, bool)
    if (time_s.shape != (count,) or frame_index.shape != (count,)
            or valid.shape != (count,) or states.shape != (count,)
            or position.shape != (count, 3) or rotations.shape != (count, 3, 3)
            or selected.shape != (count,)):
        raise ValueError('Trajectory arrays have inconsistent shapes')
    if (not count or not np.isfinite(time_s).all() or (np.diff(time_s) <= 0).any()
            or not np.issubdtype(frame_index.dtype, np.integer)
            or (np.diff(frame_index) <= 0).any()):
        raise ValueError('Need increasing finite timestamps and integer frame identities')
    state_valid = np.isin(states, [0, 1])
    position_valid = valid & np.isfinite(position).all(axis=1)
    orientation_valid = valid & rotation_validity(rotations)
    objects = np.full((count, 3), np.nan) if object_position is None else np.asarray(object_position, float)
    object_good = np.zeros(count, bool) if object_valid is None else np.asarray(object_valid, bool).copy()
    radius = np.zeros(count) if object_radius is None else np.asarray(object_radius, float)
    if objects.shape != (count, 3) or object_good.shape != (count,) or radius.shape != (count,):
        raise ValueError('Object arrays must align exactly with the trajectory')
    object_good &= np.isfinite(objects).all(axis=1) & np.isfinite(radius) & (radius >= 0)
    corrected = position.copy()
    corrected[~position_valid] = np.nan
    corrected_rotation = rotations.copy()
    corrected_rotation[~orientation_valid] = np.nan
    position_reason = np.where(position_valid, 0, 1).astype(np.uint8)
    rotation_reason = np.where(orientation_valid, 0, 1).astype(np.uint8)
    position_repaired = np.zeros(count, bool)
    rotation_repaired = np.zeros(count, bool)
    position_anchors = np.full((count, 2), -1, np.int64)
    rotation_anchors = np.full((count, 2), -1, np.int64)
    blocks = segments(state_valid & selected, time_s, frame_index, states, config.max_frame_gap_s)

    for block in blocks:
        for length in range(config.max_bad_frames, 0, -1):
            for offset in range(1, len(block) - length):
                interior = block[offset:offset + length]
                left_index, right_index = block[offset - 1], block[offset + length]
                window = np.r_[left_index, interior, right_index]
                duration = time_s[right_index] - time_s[left_index]
                if duration > config.max_repair_span_s + 1e-9:
                    continue
                fraction = (time_s[interior] - time_s[left_index]) / duration
                if (position_valid[[left_index, right_index]].all()
                        and not position_repaired[window].any()):
                    bridge = ((1 - fraction[:, None]) * position[left_index]
                              + fraction[:, None] * position[right_index])
                    residual = np.linalg.norm(position[interior] - bridge, axis=1)
                    missing = ~position_valid[interior]
                    bridge_speed = np.linalg.norm(position[right_index] - position[left_index]) / duration
                    entry_speed = np.linalg.norm(position[interior[0]] - position[left_index]) / (time_s[interior[0]] - time_s[left_index])
                    exit_speed = np.linalg.norm(position[right_index] - position[interior[-1]]) / (time_s[right_index] - time_s[interior[-1]])
                    temporal = (not missing.any() and (residual > config.position_residual_m).all()
                                and min(entry_speed, exit_speed) > config.jump_speed_m_s)
                    object_excursion = False
                    if not missing.any() and object_good[window].all():
                        object_speed = np.linalg.norm(np.diff(objects[window], axis=0), axis=1) / np.diff(time_s[window])
                        distance = np.maximum(0, np.linalg.norm(position[window] - objects[window], axis=1) - radius[window])
                        expected_distance = (1 - fraction) * distance[0] + fraction * distance[-1]
                        object_excursion = (distance[[0, -1]].max() <= config.object_near_m
                            and (distance[1:-1] - expected_distance > config.object_excess_m).all()
                            and (residual > config.position_residual_m).all()
                            and min(entry_speed, exit_speed) > config.object_jump_speed_m_s
                            and (object_speed <= config.object_speed_m_s).all())
                    if (bridge_speed <= config.bridge_speed_m_s
                            and (missing.all() or temporal or object_excursion)):
                        corrected[interior] = bridge
                        position_reason[interior] |= (2 if temporal else 0) | (4 if object_excursion else 0)
                        position_repaired[interior] = True
                        position_anchors[interior] = frame_index[[left_index, right_index]]
                if (orientation_valid[[left_index, right_index]].all()
                        and not rotation_repaired[window].any()):
                    bridge_rotation = Slerp([0, duration], Rotation.from_matrix(rotations[[left_index, right_index]]))(
                        time_s[interior] - time_s[left_index]).as_matrix()
                    missing = ~orientation_valid[interior]
                    bridge_speed = rotation_distance(rotations[left_index], rotations[right_index]) / duration
                    excursion = False
                    if not missing.any():
                        residual = rotation_distance(rotations[interior], bridge_rotation)
                        entry_speed = rotation_distance(rotations[left_index], rotations[interior[0]]) / (time_s[interior[0]] - time_s[left_index])
                        exit_speed = rotation_distance(rotations[interior[-1]], rotations[right_index]) / (time_s[right_index] - time_s[interior[-1]])
                        excursion = ((residual > config.rotation_residual_deg).all()
                                     and min(entry_speed, exit_speed) > config.angular_jump_deg_s)
                    if bridge_speed <= config.angular_bridge_deg_s and (missing.all() or excursion):
                        corrected_rotation[interior] = bridge_rotation
                        rotation_reason[interior] |= 2 if excursion else 0
                        rotation_repaired[interior] = True
                        rotation_anchors[interior] = frame_index[[left_index, right_index]]

    output_position_valid = position_valid | position_repaired
    output_rotation_valid = orientation_valid | rotation_repaired
    position_suspect = np.zeros(count, bool)
    rotation_suspect = np.zeros(count, bool)
    for block in blocks:
        if len(block) < 2:
            continue
        time_delta = np.diff(time_s[block])
        speed = np.linalg.norm(np.diff(corrected[block], axis=0), axis=1) / time_delta
        pairs = output_position_valid[block[:-1]] & output_position_valid[block[1:]] & (speed > config.jump_speed_m_s)
        position_suspect[block[:-1][pairs]] = True
        position_suspect[block[1:][pairs]] = True
        angle_pairs = output_rotation_valid[block[:-1]] & output_rotation_valid[block[1:]]
        if angle_pairs.any():
            starts, ends = block[:-1][angle_pairs], block[1:][angle_pairs]
            angular_speed = rotation_distance(corrected_rotation[starts], corrected_rotation[ends]) / time_delta[angle_pairs]
            rotation_suspect[starts[angular_speed > config.angular_jump_deg_s]] = True
            rotation_suspect[ends[angular_speed > config.angular_jump_deg_s]] = True
    smoothed = corrected.copy()
    smoothed_rotation = corrected_rotation.copy()
    if config.smooth_sigma_s > 0:
        for block in segments(output_position_valid & state_valid & selected & ~position_suspect, time_s, frame_index, states, config.max_frame_gap_s):
            for frame in block[1:-1]:
                neighbors = block[np.abs(time_s[block] - time_s[frame]) <= 3 * config.smooth_sigma_s]
                weights = np.exp(-0.5 * ((time_s[neighbors] - time_s[frame]) / config.smooth_sigma_s) ** 2)
                proposed = np.average(corrected[neighbors], axis=0, weights=weights)
                change = proposed - corrected[frame]
                factor = min(1., config.max_smooth_change_m / max(np.linalg.norm(change), 1e-12))
                smoothed[frame] += change * factor
        for block in segments(output_rotation_valid & state_valid & selected & ~rotation_suspect, time_s, frame_index, states, config.max_frame_gap_s):
            for frame in block[1:-1]:
                neighbors = block[np.abs(time_s[block] - time_s[frame]) <= 3 * config.smooth_sigma_s]
                weights = np.exp(-0.5 * ((time_s[neighbors] - time_s[frame]) / config.smooth_sigma_s) ** 2)
                proposed = Rotation.from_matrix(corrected_rotation[neighbors]).mean(weights=weights).as_matrix()
                change = rotation_distance(corrected_rotation[frame], proposed)
                factor = min(1., config.max_smooth_change_deg / max(float(change), 1e-12))
                smoothed_rotation[frame] = Slerp([0, 1], Rotation.from_matrix(
                    np.stack([corrected_rotation[frame], proposed])))(factor).as_matrix()
    corrected[~selected] = position[~selected]
    smoothed[~selected] = position[~selected]
    corrected_rotation[~selected] = rotations[~selected]
    smoothed_rotation[~selected] = rotations[~selected]
    output_position_valid[~selected] = valid[~selected]
    output_rotation_valid[~selected] = valid[~selected]
    position_reason[~selected] = 0
    rotation_reason[~selected] = 0
    pose_valid = output_position_valid & output_rotation_valid
    poses = np.full((count, 4, 4), np.nan)
    poses[pose_valid] = np.eye(4)
    poses[pose_valid, :3, :3] = smoothed_rotation[pose_valid]
    poses[pose_valid, :3, 3] = smoothed[pose_valid]
    far = object_good & position_valid & (
        np.linalg.norm(position - objects, axis=1) - radius > config.object_near_m)
    return dict(position_camera_m=smoothed, repaired_position_camera_m=corrected,
                rotation_matrix=smoothed_rotation, repaired_rotation_matrix=corrected_rotation,
                T_camera_grasp=poses, position_valid=output_position_valid,
                orientation_valid=output_rotation_valid, pose_valid=pose_valid,
                position_reason=position_reason, rotation_reason=rotation_reason,
                position_repaired=position_repaired, rotation_repaired=rotation_repaired,
                position_anchor_frame_index=position_anchors, rotation_anchor_frame_index=rotation_anchors,
                object_far_diagnostic=far, processing_mask=selected,
                review_required=selected & (position_suspect | rotation_suspect | ~pose_valid | ~state_valid))
