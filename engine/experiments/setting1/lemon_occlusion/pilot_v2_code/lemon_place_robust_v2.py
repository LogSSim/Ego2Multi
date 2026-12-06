"""Allow an already-centered held lemon to open at the reached, safe tool pose."""

from dataclasses import dataclass

import numpy as np
from scipy.spatial.transform import Rotation

from lemon_place_robust import PlacementConfig as BasePlacementConfig
from lemon_place_robust import PlacementExecutor, robust_placement_trial as base_placement_trial


@dataclass(frozen=True)
class PlacementConfig(BasePlacementConfig):
    realized_release_delay_s: float = .30
    realized_release_xy_m: float = .022
    realized_release_min_height_m: float = .034
    realized_release_max_height_m: float = .080
    realized_release_angle_deg: float = 24.


class RealizedPlacementExecutor(PlacementExecutor):
    def check_realized_release(self, env):
        cfg, trial = self.config, self.trial
        if self.state != 'lower' or trial.data.time - self.phase_time < cfg.realized_release_delay_s:
            return
        hand = env.hand_pose(trial.data)
        position, rotation = hand[:3, 3], hand[:3, :3]
        fruit = position + rotation @ self.offset
        xy = float(np.linalg.norm(fruit[:2] - self.goal_ring[:2]))
        height = float(fruit[2] - self.goal_ring[2])
        error = float(np.linalg.norm(position - self.release_tcp))
        angle = float(np.rad2deg(Rotation.from_matrix(self.rotation @ rotation.T).magnitude()))
        original_ready = (
            xy <= cfg.release_xy_m and error <= cfg.release_position_m and
            angle <= cfg.release_angle_deg and .034 <= height <= .079
        )
        centered_and_clear = (
            xy <= cfg.realized_release_xy_m and cfg.realized_release_min_height_m <= height <= cfg.realized_release_max_height_m
            and angle <= cfg.realized_release_angle_deg
        )
        if original_ready or not centered_and_clear or not self.plausible_load():
            return

        # Freeze the physically reached tool pose while opening. Reapplying the
        # unattained planned attitude at release can move the fruit off center.
        self.release_tcp, self.rotation = position.copy(), rotation.copy()
        self.retreat_tcp = self.release_tcp + [0., 0., cfg.retreat_m]
        self.jaw_at_release = trial.data.qpos[env.controller.jaw_qpos].copy()
        self.attempt.update(
            release_mode='realized_pose', actual_open_frame=trial.frames, actual_open_tcp_m=position.tolist(),
            actual_open_rotation=rotation.tolist(), release_xy_error_mm=1000 * xy,
            release_estimated_fruit_height_mm=1000 * height, release_tcp_error_mm=1000 * error,
            release_wrist_error_deg=angle,
        )
        trial.attempt.update(actual_open_frame=trial.frames, actual_open_tcp_m=position.tolist(),
                             release_error_mm=1000 * error, placement_release=True)
        self.note_phase('open_seat')

    def advance(self, env, grasp):
        self.check_realized_release(env)
        used = super().advance(env, grasp)
        if self.attempt and 'actual_open_frame' in self.attempt:
            self.attempt.setdefault('release_mode', 'planned_pose')
        return used


def robust_placement_trial(base, *, allow_side=True, config=None):
    settings = PlacementConfig() if config is None else config
    wrapped = base_placement_trial(base, allow_side=allow_side, config=settings)

    class RealizedPlacementTrial(wrapped):
        def __init__(self, env, *args, **kwargs):
            super().__init__(env, *args, **kwargs)
            offset = self.robust_placement.canonical_offset
            self.robust_placement = RealizedPlacementExecutor(self, offset, settings, allow_side)

    return RealizedPlacementTrial
