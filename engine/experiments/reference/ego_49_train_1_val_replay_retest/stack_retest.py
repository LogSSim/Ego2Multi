"""Retest PiPER stack releases with causal camera feedback and native TCP settling."""
import sys

import numpy as np
from scipy.spatial.transform import Rotation

import native_stack2000 as original
from piper49 import register

register()
from stack_physics import StackTrial

evaluator = original.legacy.evaluator
BasePool = evaluator.ScenarioPool


class PlacementTrial(StackTrial):
    def __init__(self, env, case, initial):
        super().__init__(env, case["index"], initial)
        self.observed_target = None
        self.block_offset = None
        self.close_start_z = None
        self.hand_lifted = False
        self.release = None
        self.phase = None
        self.phase_frame = None

    def observe_blocks(self, env, poses, valid, hand, grasp):
        if valid[0]:
            self.observed_target = (self.frames, poses[0, :3, 3].copy())
        if grasp and valid[1]:
            offset = hand[:3, :3].T @ (poses[1, :3, 3] - hand[:3, 3])
            if np.linalg.norm(offset) <= 1.5 * env.edge:
                self.block_offset = offset

    def start_release(self, env, xyz, hand):
        if self.observed_target is None or self.release is not None:
            return
        stamp, green = self.observed_target
        if self.frames - stamp > 16:
            return
        offset = env.release_offset if self.block_offset is None else self.block_offset
        axes = hand[:3, :3]
        held_block = xyz + axes @ offset
        if np.linalg.norm(held_block[:2] - green[:2]) > .115:
            return
        goal = green + np.array([0., 0., env.edge + .004]) - axes @ offset
        hover = goal + np.array([0., 0., .055])
        self.release = dict(requested_frame=self.frames, goal_m=goal.tolist(),
                            xy_correction_mm=float(1000 * np.linalg.norm(goal[:2] - xyz[:2])))
        self.goal, self.hover, self.axes = goal, hover, axes
        self.phase, self.phase_frame = "hover", self.frames

    def advance(self, env, xyz, rotation, grasp, **kwargs):
        hand = env.hand_pose(self.data)
        if grasp and not self.grasp and self.phase is None:
            self.close_start_z = hand[2, 3]
            self.hand_lifted = False
            self.block_offset = None
        if self.grasp and self.close_start_z is not None:
            self.hand_lifted |= hand[2, 3] - self.close_start_z >= .027
            if not grasp and self.hand_lifted and self.phase is None:
                self.start_release(env, xyz, hand)
        if self.phase is None:
            return super().advance(env, xyz, rotation, grasp, **kwargs)
        elapsed = self.frames - self.phase_frame
        if self.phase == "hover" and (np.linalg.norm(hand[:3, 3] - self.hover) <= .013 or elapsed >= 18):
            self.phase, self.phase_frame = "lower", self.frames
        if self.phase == "lower":
            position_error = float(np.linalg.norm(hand[:3, 3] - self.goal))
            angle_error = Rotation.from_matrix(self.axes.T @ hand[:3, :3]).magnitude()
            if (position_error <= .009 and angle_error <= np.deg2rad(12)) or self.frames - self.phase_frame >= 18:
                self.release["release_frame"] = self.frames
                self.release["measured_tcp_error_mm"] = position_error * 1000
                self.phase, self.phase_frame = "open", self.frames
        if self.phase == "hover":
            return super().advance(env, self.hover, self.axes, True, **kwargs)
        if self.phase == "lower":
            return super().advance(env, self.goal, self.axes, True, **kwargs)
        if self.frames - self.phase_frame >= 12:
            self.phase = None
        return super().advance(env, self.goal, self.axes, False, **kwargs)

    def report(self, env):
        return {**super().report(env), "native_release_alignment": self.release}


def create_trial(rig, case, initial):
    from stack_test_bank import set_spawn

    set_spawn(rig, case["red_spawn_xy_m"], case["green_spawn_xy_m"])
    return PlacementTrial(rig, case, initial)


class PlacementPool(BasePool):
    def __init__(self, args, bank):
        super().__init__(args, bank)
        for episode, (env, _) in self.items.items():
            info = bank["native_models"][args.robot][episode]
            env.release_offset = np.asarray(info["source_offset_tcp_m"])
            self.attach_observer(env)

    @staticmethod
    def attach_observer(env):
        observe = env.objects
        env.retarget_trials = {}

        def objects(front, other, depth, hand, grasp, **kwargs):
            poses, valid, seen = observe(front, other, depth, hand, grasp, **kwargs)
            trial = env.retarget_trials[id(env.data)]
            trial.observe_blocks(env, poses, valid, hand, grasp)
            return poses, valid, seen

        env.objects = objects

    def reset(self, case, args):
        env, trial = super().reset(case, args)
        env.retarget_trials[id(trial.data)] = trial
        return env, trial


if __name__ == "__main__":
    if sys.argv[sys.argv.index("--robot") + 1] != "piper" or sys.argv[sys.argv.index("--method") + 1] != "ours":
        raise ValueError("The release retest is configured for PiPER and Ours")
    import native_stack

    native_stack.create_trial = create_trial
    evaluator.ScenarioPool = PlacementPool
    evaluator.ROBOTS = ("piper",)
    evaluator.policy_for = original.trained
    evaluator.main()
