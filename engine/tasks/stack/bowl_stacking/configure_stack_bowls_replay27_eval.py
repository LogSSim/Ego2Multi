from install_stack_bowls_replay27 import patch


def main():
    patch('preours/stack_bowls/evaluate.py',[
        ('import cv2\n', 'import cv2\nimport mujoco\n'),
        ('from bowls import UPPER', 'from bowls import UPPER\nfrom fixed_lower_replay import PIN'),
        ('def load_policy(path, profile):', '''class ReplayPolicyRig(BowlRig):
    close_ramp_s = .240

    def begin_hand_motion(self, data, goal, quaternion, closed):
        if closed:
            return True
        super().begin_hand_motion(data, goal, quaternion, closed)
        return False

    def set_hand_target(self, data, position, quaternion, fraction, ramp):
        super().set_hand_target(data, position, quaternion, fraction, ramp)
        if ramp:
            data.ctrl[:] = np.maximum(self.closed_positions,
                                      data.ctrl + self.closed_positions*self.dt/self.close_ramp_s)


def pin_lower_bowl(env, trial, pin, anchor):
    settled = trial.data.joint('lower_bowl_free').qpos.copy()
    if anchor is None:
        anchor = settled
        env.model.eq_data[pin,3:10] = settled
    # All closed-loop trials use the same physical lower-bowl position. The
    # shared model must hold that one anchor across batched MjData instances.
    if not np.allclose(settled,anchor,rtol=0.,atol=1e-4):
        raise ValueError('Seeded trials disagree on the common lower-bowl anchor')
    trial.data.eq_active[pin] = True
    return anchor


def load_policy(path, profile):'''),
        ('''    random=np.random.default_rng(SPAWN_SEED)
    placements=random.uniform(*env.bounds,size=(args.trials,2))
''','''    if 'test_placements_xy' in reset:
        placements = np.asarray(reset['test_placements_xy'],float)
        if placements.ndim!=2 or placements.shape[1]!=2 or len(placements)<args.trials:
            raise ValueError('Insufficient frozen test placements')
        placements = placements[:args.trials]
    else:
        placements = np.random.default_rng(SPAWN_SEED).uniform(*env.bounds,size=(args.trials,2))
    pin = mujoco.mj_name2id(env.model,mujoco.mjtObj.mjOBJ_EQUALITY,PIN)
    if args.match_success_replay and pin<0:
        raise ValueError('Expected the lower-bowl weld from the successful replay scene')
    weld_anchor = None
'''),
        ('        trial.texture=env.table.texture_for(real_board) if args.condition==\'moved\' else fixed',
         '''        if args.match_success_replay:
            weld_anchor = pin_lower_bowl(env,trial,pin,weld_anchor)
        trial.texture=env.table.texture_for(real_board) if args.condition=='moved' else fixed'''),
        ("        write_preview(env,trials,output/'rollouts.mp4')",
         "        write_preview(env,trials,output/'rollouts.mp4')\n        env.scene.data=trials[-1].data"),
        ("        rows.append(dict(trial.report(env),calibrated=trial.board_from_world is not None,observations=trial.obs_log))",
         '''        rows.append(dict(trial.report(env),calibrated=trial.board_from_world is not None,observations=trial.obs_log,
                         tcp_minus_upper_at_first_close_mm=None if trial.first_close is None else
                         (1000*np.asarray(trial.first_close)).tolist(),
                         motion_limit_frames=trial.limits_applied))'''),
        ("    summary=dict(status='complete',profile=args.profile",'''    summary=dict(status='complete',scene_sha256=sha(args.scene/'scene.xml'),
                 lower_bowl_fixed=args.match_success_replay,
                 close_ramp_ms=240 if args.match_success_replay and not args.robot else None,
                 frozen_independent_placements='test_placements_xy' in reset,
                 profile=args.profile'''),
        ("    p.add_argument('--video',action='store_true')",
         "    p.add_argument('--video',action='store_true')\n    p.add_argument('--match-success-replay',action='store_true')"),
        ("        env=BowlRig(a.scene,a.calibration,reset['upper_xy_bounds'])",
         "        rig = ReplayPolicyRig if a.match_success_replay else BowlRig\n        env=rig(a.scene,a.calibration,reset['upper_xy_bounds'])"),
    ])


if __name__=='__main__':
    main()
