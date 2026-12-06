"""Retest Stack Setting 1 with a contact-gated hold at the learned pickup pose."""

from __future__ import annotations

import argparse
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch


MIN_HOLD_S = .20
MAX_HOLD_S = 1.35
MAX_ESTIMATE_S = .60


def controller_factory():
    import numpy as np
    from embodiment_waypoints import StablePinch, pad_tcp_floors

    class PickupHold:
        def __init__(self, trial, offset, fps, mode):
            self.trial = trial
            self.offset = np.asarray(offset)
            self.fps = fps
            self.mode = mode
            self.phase = 'policy_before'
            self.observation_frame = None
            self.center = None
            self.evidence = {'triggered': False, 'force_verified': False}

        def observe(self, poses, valid):
            if self.mode == 'feedback_pose' and valid[1] and np.isfinite(poses[1, :3, 3]).all():
                self.center = self.trial.frames, np.asarray(poses[1, :3, 3]).copy()

        def step(self, env, xyz, rotation, grasp, watch=False):
            trial = self.trial
            if not watch:
                trial.advance(env, xyz, rotation, bool(grasp))
                return
            original = env.contact
            last = trial.data.time

            def contact(data):
                nonlocal last
                contacts, table_hit = original(data)
                if data is trial.data and data.time > last + 1e-8:
                    last = float(data.time)
                    self.gate.measure(data, contacts)
                return contacts, table_hit

            # StackTrial's own observe_substep implements the official lift/support checks.
            with patch.object(env, 'contact', contact):
                trial.advance(env, xyz, rotation, bool(grasp))

        def start(self, env, xyz, rotation):
            trial = self.trial
            self.anchor, self.rotation = np.array(xyz), np.array(rotation)
            self.evidence.update(triggered=True, close_request_frame=trial.frames,
                                 learned_pickup_tcp_m=self.anchor.tolist())
            self.phase = 'hold'
            if self.mode == 'feedback_pose' and self.center is not None:
                frame, center = self.center
                if trial.frames - frame <= MAX_ESTIMATE_S * self.fps:
                    # Keep the reachable learned wrist, and only adjust within a bounded
                    # neighborhood of its real command. No ground-truth pose is read.
                    desired = center + np.r_[0., 0., .10 * env.edge] - self.rotation @ self.offset
                    shift = desired - self.anchor
                    shift[:2] *= min(1., .022 / max(np.linalg.norm(shift[:2]), 1e-12))
                    shift[2] = np.clip(shift[2], -.023, .008)
                    self.anchor += shift
                    self.anchor[2] = max(self.anchor[2], max(pad_tcp_floors(env, self.rotation)) + .0005)
                    self.evidence.update(estimated_pickup_center_m=center.tolist(), estimate_frame=frame,
                                         bounded_shift_mm=(1000 * (self.anchor - xyz)).tolist())
                    self.phase = 'seat_open'
                    self.seat = round(.20 * self.fps)
            self.evidence['held_pickup_tcp_m'] = self.anchor.tolist()
            self.gate = None

        def advance(self, env, xyz, rotation, grasp):
            trial = self.trial
            if self.phase == 'policy_before' and grasp:
                self.start(env, xyz, rotation)
            if self.phase == 'seat_open':
                if self.seat > 0:
                    self.seat -= 1
                    self.step(env, self.anchor, self.rotation, False)
                    return
                self.phase = 'hold'
            if self.phase == 'hold':
                if self.gate is None:
                    self.gate = StablePinch(env, trial.data.time)
                    self.evidence['actual_close_frame'] = trial.frames
                self.step(env, self.anchor, self.rotation, True, watch=True)
                duration = trial.data.time - self.gate.start
                accepted = self.gate.ready and duration >= MIN_HOLD_S - 1e-8
                if accepted or duration >= MAX_HOLD_S - 1e-8:
                    self.phase = 'await_replan'
                    self.wait_frame = self.observation_frame
                    self.evidence.update(force_verified=bool(accepted), force_gate_timeout=not accepted,
                                         hold_duration_s=float(duration), force_gate_end_frame=trial.frames)
                return
            if self.phase == 'await_replan':
                if self.observation_frame == self.wait_frame:
                    self.step(env, self.anchor, self.rotation, True, watch=True)
                    return
                self.phase = 'policy_after'
                self.evidence['resumed_learned_transport_frame'] = trial.frames
            self.step(env, xyz, rotation, grasp)

        def report(self):
            if self.evidence['triggered'] and self.gate is not None:
                self.evidence.update(first_bilateral_force_s=self.gate.first_loaded_s,
                                     first_stable_force_s=self.gate.first_stable_s,
                                     peak_weaker_pad_force_n=self.gate.peak_weaker_n)
            return dict(final_phase=self.phase, attempt=self.evidence)

    return PickupHold


def run(args):
    import cv2
    import mujoco
    import numpy as np
    import torch
    import evaluate_native_stack as evaluator
    from eval_graph import attach
    from settings import CAL, SCENE, read, sha, write
    from training_region_stack import BANK, BOX, SOURCE

    cfg = SimpleNamespace(robot=args.robot, method='ours', condition='fixed', source=SOURCE, bank=BANK,
                          calibration=CAL, reference_scene=SCENE / 'reconstruction.json',
                          native_training=False, out=args.out.resolve())
    bank = read(BANK)
    official = read(BOX / 'final/results.json')
    original, = (r for r in official['cells'] if
                 (r['task'], r['setting'], r['robot'], r['method'], r['condition'])
                 == ('stack', 'free', args.robot, 'ours', 'fixed'))
    assert read(BOX / 'reference.json')['passed'] and len(bank['placements']) == 100
    assert sha(BANK) == original['placements_sha256']
    selected = bank['placements'][args.first:args.stop]
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision('high')
    torch.manual_seed(0)
    wrapper = evaluator.policy_for(cfg)
    attach(wrapper.policy)
    manifest = SOURCE / 'ours_input/manifest.json'
    assert sha(wrapper.checkpoint) == original['checkpoint_sha256']
    assert sha(manifest) == bank['source_manifest_sha256']
    cfg.out.mkdir(parents=True, exist_ok=False)

    Pickup = controller_factory()
    reset_original = evaluator.ScenarioPool.reset
    observe_original = wrapper.module.observe

    def reset(pool, case, cfg):
        env, trial = reset_original(pool, case, cfg)
        assert not env.model.opt.disableflags & int(mujoco.mjtDisableBit.mjDSBL_CONTACT)
        setup = bank['native_models'][args.robot][case['source_episode']]
        hold = Pickup(trial, setup['source_offset_tcp_m'], wrapper.fps, args.variant)
        trial.pickup = hold
        advance_original, report_original = trial.advance, trial.report
        hold.native_advance = advance_original

        def advance(rig, p, rotation, grasp):
            with patch.object(trial, 'advance', hold.native_advance):
                hold.advance(rig, p, rotation, grasp)

        def report(rig):
            return dict(report_original(rig), early_grasp=hold.report())

        trial.advance, trial.report = advance, report
        return env, trial

    def observe(env, trial, *values):
        trial.pickup.observation_frame = trial.frames
        if args.variant == 'feedback_hold':
            return observe_original(env, trial, *values)
        original = env.tokens

        def tapped(hand, grasp, poses, valid, board, stats, view):
            trial.pickup.observe(poses, valid)
            return original(hand, grasp, poses, valid, board, stats, view)

        with patch.object(env, 'tokens', tapped):
            return observe_original(env, trial, *values)

    with patch.object(evaluator.ScenarioPool, 'reset', reset), patch.object(wrapper.module, 'observe', observe):
        evaluator.evaluate(cfg, bank, selected, wrapper)
    rows = read(cfg.out / 'trials.json')
    assert [r['episode'] for r in rows] == [case['id'] for case in selected]
    metrics = ('success', 'lifted', 'two_finger_contact', 'placed_stable', 'gripper_table_contact', 'calibrated')
    counts = {name: sum(row[name] for row in rows) for name in metrics}
    native_cases = bank['native_models'][args.robot]
    receipt = dict(task='stack', setting='free', variant=args.variant, robot=args.robot, method='ours', condition='fixed',
                   first=args.first, stop=args.stop, trials_sha256=sha(cfg.out / 'trials.json'),
                   placements_sha256=sha(BANK), checkpoint_sha256=sha(wrapper.checkpoint), manifest_sha256=sha(manifest),
                   native_models_sha256={name: n['native_model_sha256'] for name, n in native_cases.items()},
                   native_guard='official', physics_contacts_enabled=True, mujoco=mujoco.__version__, counts=counts,
                   adapter=dict(min_hold_s=MIN_HOLD_S,max_hold_s=MAX_HOLD_S, force_n=1.0, force_hold_s=.12,
                                preserve_wrist=True, learned_green_target=True, bounded_rgbd_xyz=args.variant=='feedback_pose'),
                   code_sha256=sha(Path(__file__)))
    write(cfg.out / 'receipt.json', receipt)
    print(receipt, flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--robot', choices=('xarm7', 'aloha2', 'panda', 'ur5e'), required=True)
    p.add_argument('--variant', choices=('feedback_hold', 'feedback_pose'), required=True)
    p.add_argument('--first', type=int, default=0)
    p.add_argument('--stop', type=int, default=100)
    p.add_argument('--out', type=Path, required=True)
    args = p.parse_args()
    if not 0 <= args.first < args.stop <= 100:
        p.error('Require 0 <= first < stop <= 100')
    run(args)


if __name__ == '__main__':
    main()
