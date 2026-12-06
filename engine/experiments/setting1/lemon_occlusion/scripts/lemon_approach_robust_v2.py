"""Choose a reachable Lemon pregrasp while retaining the native guard and controller."""

from dataclasses import dataclass
from types import SimpleNamespace

import numpy as np
from scipy.spatial.transform import Rotation, Slerp


@dataclass
class Pregrasp:
    waypoints: list
    rotation: np.ndarray
    pick: np.ndarray
    pad_floor: float
    clearance_z: float
    route: str
    heading_delta_deg: float
    tilt_deg: float
    jaw_swap: bool
    metrics: dict


def _evaluate_route(arm, initial, waypoints):
    """Check path continuity from the actual controller's current joint branch."""
    from embodiment_scene import TABLE_CLEARANCE_M
    from eval_embodiment import MAX_JOINT_SPEED

    q, xyzh, orientation = initial
    stages = []
    for name, goal, target_rotation, speed in waypoints:
        movement = np.linalg.norm(goal - xyzh)
        turn = (Rotation.from_matrix(orientation).inv() * Rotation.from_matrix(target_rotation)).magnitude()
        count = max(1, int(np.ceil(movement / .033)), int(np.ceil(turn / np.deg2rad(22.))))
        interpolate = Slerp([0., 1.], Rotation.from_matrix(np.stack((orientation, target_rotation))))
        error = []
        angle = []
        clearance = TABLE_CLEARANCE_M
        min_margin = np.inf
        joint_time = 0.
        total_jump = 0.
        for fraction in np.arange(1., count + 1) / count:
            position = xyzh + fraction * (goal - xyzh)
            attitude = interpolate(fraction).as_matrix()
            _, target, distance, residual = arm.solve(q, position, attitude, iterations=28)
            jump = float(np.max(np.abs(target - q)))
            joint_time += jump / MAX_JOINT_SPEED
            total_jump += jump
            min_margin = min(min_margin, float(np.min(np.minimum(target - arm.limits[:, 0], arm.limits[:, 1] - target))))
            for probe in ((q + target) * .5, target):
                arm.ik_data.qpos[arm.qpos] = probe
                clearance = min(clearance, arm.table_clearance.signed_distance())
            error.append(float(distance))
            angle.append(float(np.rad2deg(residual)))
            q = target
        seconds = max(movement / speed, turn / np.deg2rad(95.), joint_time)
        stages.append(dict(phase=name, terminal_pos_m=error[-1], terminal_angle_deg=angle[-1],
                           path_pos_m=max(error), path_angle_deg=max(angle), minimum_table_clearance_m=float(clearance),
                           minimum_joint_margin_rad=float(min_margin), seconds=float(seconds), joint_motion_rad=total_jump))
        xyzh, orientation = goal, target_rotation
    feasible = all(s['terminal_pos_m'] <= .005 and s['terminal_angle_deg'] <= 5.
                   and s['path_pos_m'] <= .014 and s['path_angle_deg'] <= 12.
                   and s['minimum_table_clearance_m'] >= -.0005 and s['seconds'] <= 2.1
                   for s in stages)
    score = sum(2 * s['path_pos_m'] + .002 * s['path_angle_deg']
                + 3 * max(0., TABLE_CLEARANCE_M - s['minimum_table_clearance_m'])
                + .15 * max(0., .045 - s['minimum_joint_margin_rad'])
                + .004 * s['seconds'] + .0015 * s['joint_motion_rad'] for s in stages)
    return dict(feasible=bool(feasible), score=float(score), stages=stages)


def _routes(hand, upright, pick, height):
    lift = np.r_[hand[:2, 3], height]
    hover = np.r_[pick[:2], height]
    initial = hand[:3, :3]
    descend = ('descend', pick, upright, .08)
    yield 'turn_while_lifting', [('raise', lift, upright, .17), ('align', hover, upright, .17), descend]
    yield 'lift_then_turn_across', [('raise', lift, initial, .15), ('align', hover, upright, .17), descend]
    yield 'lift_translate_then_turn', [('raise', lift, initial, .15), ('align', hover, initial, .17),
                                     ('align', hover, upright, .15), descend]


def _orientations(hand, fruit_pose, tilt_deg):
    from embodiment_waypoints import grasp_rotation

    axis = fruit_pose[:2, 0]
    alternated_tilt = hand[:3, :3] @ np.diag([1., -1., -1.])
    exchange_jaws = np.diag([-1., 1., -1.])
    seen = set()
    # Search exact face geometry first. Slightly relaxed headings and tilts are last.
    variants = [(0., tilt_deg, False), (0., tilt_deg, True)]
    variants += [(angle, tilt_deg, False) for angle in (-15., 15., -28., 28.)]
    variants += [(0., t, reverse) for t in (max(0., tilt_deg - 10.), min(75., tilt_deg + 10.))
                 for reverse in (False, True)]
    for angle, tilt, reverse in variants:
        heading = Rotation.from_euler('z', angle, degrees=True).as_matrix()[:2, :2] @ axis
        ref = alternated_tilt if reverse else hand[:3, :3]
        normal = grasp_rotation(ref, heading, tilt)
        for swap, r in ((False, normal), (True, normal @ exchange_jaws)):
            key = tuple(np.round(r, 6).ravel())
            if key not in seen:
                seen.add(key)
                yield r, angle, tilt, swap, reverse


def select_pregrasp(env, data, fruit_pose, profile, original_waypoints, original_rotation, original_pick,
                    original_floor, original_height):
    """Return the native route unchanged when it is reachable, otherwise test nearby routes."""
    from embodiment_scene import LEMON_OFFSET_TCP_M
    from embodiment_waypoints import pad_tcp_floors

    controller = env.controller
    arm = type(controller)(env.model, env.robot)
    hand = env.hand_pose(data)
    geometry = SimpleNamespace(controller=arm, model=env.model, support=env.support, jaw_map=env.jaw_map)
    seed = controller.commanded_joints.get(id(data), data.qpos[controller.qpos]).copy()
    command_rotation = Rotation.from_quat(data.mocap_quat[0][[1, 2, 3, 0]]).as_matrix()
    initial = (seed, data.mocap_pos[0].copy(), command_rotation)

    def check(legs):
        arm.ik_data.qpos[:] = data.qpos
        arm.ik_data.qpos[arm.jaw_qpos] = arm.jaw_presets[0]
        return _evaluate_route(arm, initial, legs)

    original = check(original_waypoints)
    plan = Pregrasp(original_waypoints, original_rotation, original_pick, original_floor, original_height,
                   'original', 0., profile.tilt_deg, False, original)
    if original['feasible']:
        return plan, dict(original=original, tested_routes=1, feasible_alternatives=0,
                          feasible_unswapped_alternatives=0)

    best = None
    tested = 1
    feasible = 0
    unswapped = 0
    for rotation, heading, tilt, _, reverse in _orientations(hand, fruit_pose, profile.tilt_deg):
        # The deployed wrist is held into placement. Preserve the initially
        # preferred jaw ordering independently of the pose generator's sign.
        swap = bool(rotation[:, 0] @ original_rotation[:, 0] < 0.)
        same = np.allclose(rotation, original_rotation)
        floor = original_floor if same else max(pad_tcp_floors(geometry, rotation))
        pick = original_pick if same else fruit_pose[:3, 3] - rotation @ LEMON_OFFSET_TCP_M
        if not same:
            pick[2] = max(pick[2] + profile.grasp_height_offset_mm / 1000, floor + .0005)
        height = max(hand[2, 3], .115, pick[2] + .080)
        variants = list(_routes(hand, rotation, pick, height))
        if same or swap or reverse:
            variants += list(_routes(hand, rotation, pick, height + .018))[1:]
        for route, legs in variants:
            metrics = check(legs)
            tested += 1
            if not metrics['feasible']:
                continue
            feasible += 1
            unswapped += int(not swap)
            catch = metrics['score'] + .0007 * abs(heading) + .0007 * abs(tilt - profile.tilt_deg)
            catch += .008 * reverse + .010 * max(0, len(legs) - len(original_waypoints))
            rank = (swap, catch)
            if best is None or rank < best[0]:
                best = rank, Pregrasp(legs, rotation, pick, floor, float(legs[0][1][2]), route, heading, tilt, swap, metrics)
        if same and best is not None:
            # A geometric re-route with the qualified original jaw attitude is the first choice.
            break
    return (best[1] if best is not None else plan), dict(original=original, tested_routes=tested,
                                                       feasible_alternatives=feasible,
                                                       feasible_unswapped_alternatives=unswapped)


def robust_approach_trial(base_trial, *, mode='auto'):
    """Decorate the existing early Lemon Trial without changing grasp/carry/release behavior."""
    if mode not in ('auto', 'original'):
        raise ValueError(f'Unknown Lemon approach mode {mode}')

    class RobustApproach(base_trial):
        def start_approach(self, env, estimate):
            from eval_lemon_xarm_grasp_adapter import INITIAL_LIFT_M

            first_event = len(self.attempt['events'])
            super().start_approach(env, estimate)
            if mode == 'original':
                return
            _, fruit_pose = estimate
            plan, diagnostics = select_pregrasp(env, self.data, fruit_pose, self.profile, self.approach,
                                               self.upright, self.pick, self.attempt['pad_floor_m'], self.clearance_z)
            self.attempt['robust_approach'] = dict(route=plan.route, heading_delta_deg=plan.heading_delta_deg,
                                                   tilt_deg=plan.tilt_deg, jaw_swap=plan.jaw_swap,
                                                   original_kept=plan.route == 'original',
                                                   chosen=plan.metrics, **diagnostics)
            if plan.route == 'original':
                return
            self.approach, self.upright, self.pick = plan.waypoints, plan.rotation, plan.pick
            self.clearance_z = plan.clearance_z
            self.initial_lift = self.pick + [0., 0., INITIAL_LIFT_M]
            self.approach_step = self.approach_settle = 0
            self.attempt.update(raise_mode=plan.route, clearance_z_m=self.clearance_z, pad_floor_m=plan.pad_floor,
                                approach_rotation=self.upright.tolist(), pick_tcp_m=self.pick.tolist(),
                                initial_lift_tcp_m=self.initial_lift.tolist())
            del self.attempt['events'][first_event:]
            self.enter(self.approach[0][0])

    return RobustApproach
