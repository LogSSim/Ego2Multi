"""Place a verified grasp using observed ring coordinates and a latched open retreat."""

from collections import deque
from dataclasses import dataclass

import numpy as np
from scipy.spatial.transform import Rotation


SIDE_SOURCES = {1, 'side', 'right', 'right_fallback'}


@dataclass(frozen=True)
class PlacementConfig:
    approach_radius_m: float = .100
    release_xy_m: float = .018
    release_position_m: float = .012
    release_angle_deg: float = 10.
    release_center_m: float = .053
    approach_center_m: float = .070
    retreat_m: float = .050
    ring_consistency_m: float = .040
    max_grasp_offset_error_m: float = .028
    held_pose_max_age_s: float = .80
    release_hold_s: float = .20
    max_open_seat_s: float = .43
    approach_timeout_s: float = 1.55
    lower_timeout_s: float = 1.05


def center(value):
    if value is None:
        return None
    pose = np.asarray(value, dtype=float)
    xyz = pose[:3, 3] if pose.shape == (4, 4) else pose
    if xyz.shape != (3,) or not np.isfinite(xyz).all():
        return None
    return xyz.copy()


def plain_source(source):
    return source.item() if isinstance(source, np.generic) else source


class PlacementExecutor:
    def __init__(self, trial, canonical_offset, config, allow_side):
        self.trial = trial
        self.canonical_offset = canonical_offset
        self.config = config
        self.allow_side = allow_side
        self.rings = deque(maxlen=7)
        self.held_samples = deque(maxlen=5)
        self.state = 'idle'
        self.last_load_time = None
        self.attempt = None
        self.ring_samples = 0
        self.ring_rejected = 0
        self.held_samples_total = 0

    def observe(self, env, ring_pose, fruit_pose, ring_source, fruit_source):
        ring_source, fruit_source = plain_source(ring_source), plain_source(fruit_source)
        if not self.allow_side and (ring_source in SIDE_SOURCES or fruit_source in SIDE_SOURCES):
            raise ValueError('Single-front placement received a side observation')
        ring = center(ring_pose)
        if ring is not None:
            consistent = (not self.rings or
                          np.linalg.norm(ring - self.ring_center()) <= self.config.ring_consistency_m)
            if consistent:
                self.rings.append((self.trial.frames, ring, ring_source))
                self.ring_samples += 1
            else:
                self.ring_rejected += 1
        fruit = center(fruit_pose)
        trial = self.trial
        attempt = trial.attempt or {}
        if fruit is None or not trial.grasp or 'force_verified_frame' not in attempt:
            return
        if trial.phase != 'learned_carry' and self.state not in ('approach', 'lower'):
            return
        hand = env.hand_pose(trial.data)
        local = hand[:3, :3].T @ (fruit - hand[:3, 3])
        if np.linalg.norm(local - self.canonical_offset) <= self.config.max_grasp_offset_error_m:
            self.held_samples.append((float(trial.data.time), local))
            self.held_samples_total += 1

    def ring_center(self):
        return np.median([item[1] for item in self.rings], axis=0) if self.rings else None

    def held_offset(self):
        earliest = self.trial.data.time - self.config.held_pose_max_age_s
        fresh = [value for time, value in self.held_samples if time >= earliest]
        if fresh:
            measured = np.median(fresh, axis=0)
            return measured, 'rgbd'
        return self.canonical_offset.copy(), 'canonical'

    def note_phase(self, state):
        self.state = state
        self.phase_time = float(self.trial.data.time)
        self.attempt['events'].append({'phase': state, 'frame': self.trial.frames, 'time_s': self.phase_time})

    def plausible_load(self):
        trial = self.trial
        if trial.gate is not None and trial.gate.steps:
            self.last_load_time = float(trial.data.time)
        return self.last_load_time is not None and trial.data.time - self.last_load_time <= .22

    def start(self, hand, ring, held, offset_source, trigger):
        trial = self.trial
        self.goal_ring = ring
        self.offset = held
        self.rotation = trial.upright.copy()
        fruit = hand[:3, 3] + hand[:3, :3] @ held
        approach = ring.copy()
        approach[2] = max(ring[2] + self.config.approach_center_m, fruit[2])
        release = ring + [0., 0., self.config.release_center_m]
        self.above_tcp = approach - self.rotation @ held
        self.release_tcp = release - self.rotation @ held
        self.attempt = {
            'status': 'running', 'trigger': trigger, 'takeover_frame': trial.frames, 'events': [],
            'ring_center_m': ring.tolist(), 'ring_observation_frame': self.rings[-1][0],
            'ring_source': self.rings[-1][2], 'held_offset_tcp_m': held.tolist(), 'held_offset_source': offset_source,
            'start_fruit_center_m': fruit.tolist(), 'approach_tcp_m': self.above_tcp.tolist(),
            'release_tcp_m': self.release_tcp.tolist(), 'previous_native_phase': trial.phase,
        }
        trial.enter('robust_placement')
        if np.linalg.norm(fruit[:2] - ring[:2]) <= .045 and fruit[2] >= ring[2] + .035:
            self.note_phase('lower')
        else:
            self.note_phase('approach')

    def consider(self, env, grasp):
        trial = self.trial
        anchored = trial.attempt is not None and 'force_verified_frame' in trial.attempt
        if (self.state != 'idle' or not anchored or not trial.grasp or
                trial.phase not in ('learned_carry', 'reach_learned_release')):
            return
        recent_load = self.plausible_load()
        ring = self.ring_center()
        if ring is None or not recent_load:
            return
        hand = env.hand_pose(trial.data)
        held, source = self.held_offset()
        fruit = hand[:3, 3] + hand[:3, :3] @ held
        xy = np.linalg.norm(fruit[:2] - ring[:2])
        if fruit[2] - ring[2] < .030:
            return
        if (not grasp or trial.phase == 'reach_learned_release') and xy <= .150:
            self.start(hand, ring, held, source, 'learned_open_near_ring')
        elif xy <= self.config.approach_radius_m:
            self.start(hand, ring, held, source, 'held_fruit_near_ring')

    def jaw_opening(self, env):
        arm = env.controller
        current = self.trial.data.qpos[arm.jaw_qpos]
        opened = np.asarray(arm.jaw_presets[0])
        travel = opened - self.jaw_at_release
        squared = float(travel @ travel)
        if squared <= 1e-10:
            return 1.
        return float(np.clip((current - self.jaw_at_release) @ travel / squared, 0., 1.))

    def abort(self, reason):
        self.attempt['status'] = reason
        self.note_phase('aborted')
        self.trial.enter(self.attempt['previous_native_phase'])

    def advance(self, env, grasp):
        self.consider(env, grasp)
        if self.state in ('idle', 'aborted'):
            return False
        trial, cfg = self.trial, self.config
        elapsed = trial.data.time - self.phase_time
        hand = env.hand_pose(trial.data)
        if self.state in ('approach', 'lower'):
            fruit = hand[:3, 3] + hand[:3, :3] @ self.offset
            xy = float(np.linalg.norm(fruit[:2] - self.goal_ring[:2]))
            angle = Rotation.from_matrix(self.rotation @ hand[:3, :3].T).magnitude()
            # A short force dip is normal during motion. Do not replace the
            # learned transport after the finger load has stayed absent.
            if not self.plausible_load():
                self.abort('grasp_load_not_retained')
                return False
            if self.state == 'approach':
                if xy <= .034:
                    self.note_phase('lower')
                    elapsed = 0.
                elif elapsed >= cfg.approach_timeout_s:
                    self.abort('ring_approach_timeout')
                    return False
                else:
                    trial.motion(env, self.above_tcp, self.rotation, True, .20, trial.measure_grip)
                    return True
            if self.state == 'lower':
                tcp_error = float(np.linalg.norm(hand[:3, 3] - self.release_tcp))
                fruit_height = float(fruit[2] - self.goal_ring[2])
                if (xy <= cfg.release_xy_m and tcp_error <= cfg.release_position_m and
                        angle <= np.deg2rad(cfg.release_angle_deg) and .034 <= fruit_height <= .079):
                    self.jaw_at_release = trial.data.qpos[env.controller.jaw_qpos].copy()
                    self.retreat_tcp = hand[:3, 3] + [0., 0., cfg.retreat_m]
                    self.attempt.update(actual_open_frame=trial.frames, actual_open_tcp_m=hand[:3, 3].tolist(),
                                        release_xy_error_mm=xy * 1000, release_estimated_fruit_height_mm=fruit_height * 1000,
                                        release_tcp_error_mm=tcp_error * 1000, release_wrist_error_deg=float(np.rad2deg(angle)))
                    trial.attempt.update(actual_open_frame=trial.frames, actual_open_tcp_m=hand[:3, 3].tolist(),
                                         release_error_mm=tcp_error * 1000, placement_release=True)
                    self.note_phase('open_seat')
                elif self.state == 'lower' and elapsed >= cfg.lower_timeout_s:
                    self.abort('ring_release_pose_timeout')
                    return False
                else:
                    trial.motion(env, self.release_tcp, self.rotation, True, .16, trial.measure_grip)
                    return True
        if self.state == 'open_seat':
            opening = self.jaw_opening(env)
            elapsed = trial.data.time - self.phase_time
            if elapsed < cfg.release_hold_s or (opening < .55 and elapsed < cfg.max_open_seat_s):
                trial.motion(env, self.release_tcp, self.rotation, False, .14)
                return True
            self.attempt['opening_fraction_at_retreat'] = opening
            self.note_phase('retreat_open')
        if self.state == 'retreat_open' and hand[2, 3] >= self.retreat_tcp[2] - .010:
            self.attempt['status'] = 'open_retreat_clearance_reached'
            self.note_phase('settle_open')
        trial.motion(env, self.retreat_tcp, self.rotation, False, .17)
        return True

    def report(self):
        return {
            'state': self.state, 'ring_observations_cached': self.ring_samples,
            'ring_observations_rejected': self.ring_rejected, 'held_offset_observations': self.held_samples_total,
            'attempt': self.attempt,
        }


def robust_placement_trial(base, *, allow_side=True, config=None):
    """Wrap a native early-grasp trial class with a shared placement executor."""
    from embodiment_scene import LEMON_OFFSET_TCP_M

    offset = np.asarray(LEMON_OFFSET_TCP_M, dtype=float)
    settings = PlacementConfig() if config is None else config

    class PlacementTrial(base):
        def __init__(self, env, *args, **kwargs):
            super().__init__(env, *args, **kwargs)
            self.robust_placement = PlacementExecutor(self, offset, settings, allow_side)

        def observe_placement(self, env, ring_pose, fruit_pose, *, ring_source=None, fruit_source=None):
            self.robust_placement.observe(env, ring_pose, fruit_pose, ring_source, fruit_source)

        def advance(self, env, xyz, rotation, grasp):
            if not self.robust_placement.advance(env, grasp):
                super().advance(env, xyz, rotation, grasp)

        def report(self, env):
            row = super().report(env)
            row['placement_controller'] = self.robust_placement.report()
            return row

    return PlacementTrial
