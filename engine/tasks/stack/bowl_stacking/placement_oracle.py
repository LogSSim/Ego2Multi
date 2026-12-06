"""A/B replay with an oracle-guided placement after the last recorded closed frame."""
import json
from pathlib import Path

import numpy as np

from bowls import LOWER, UPPER, initial_bowls
from new_skill_1118_remote_runtime import read, sha, write
from replay import action_span
from simulation import BowlRig, BowlTrial

ROOT = Path('/opt/ego2multi/workspace/others/humanego/stack_bowls_20261130')
OUT = ROOT / 'trajectory_audit/grip_hold'
SCENE = ROOT / 'calibration120_with_distractors/scene'


def setup_through_close(rig, row, index):
    name = row['episode']
    path = ROOT / 'object_tracks' / f'{name}.npz'
    track = read(path)
    actions = read(ROOT / 'actions' / name / 'actions_marker_ours.npz')
    props = json.loads(path.with_suffix('.json').read_text())['distractors']
    start, stop, full = action_span(actions)
    assert full and row['open']
    release = row['open']['source_row']
    initial = initial_bowls(track['T_marker_object'], track['object_valid'])
    rig.distractor_layout, rig.lower_xy = props, initial[LOWER, :2, 3]
    initial[UPPER, 2, 3] = rig.shapes[UPPER]['height_m'] + .001
    pose = actions['T_marker_grasp']
    ticks = np.rint((actions['head_image_timestamp_ns'] - actions['head_image_timestamp_ns'][start]) /
                    (1e9 * rig.dt)).astype(int)
    trial = BowlTrial(rig, index, initial[UPPER, :2, 3], pose[start], 251125,
                      initial_lemon_pose=initial[UPPER])
    for k in range(start + 1, release):
        trial.advance(rig, pose[k, :3, 3], pose[k, :3, :3], actions['grasp_state'][k],
                      limit_motion=False, steps=int(ticks[k] - ticks[k - 1]), measure_table_force=True)
    assert trial.grasp == 1 and trial.lift_best + 1e-9 >= .10
    saved = ROOT / 'physical_replay' / f'{name}.npz'
    if saved.is_file():
        recorded = read(saved)['qpos'][release-1]
        np.testing.assert_array_equal(trial.data.qpos, recorded)
    return trial, pose[release - 1, :3, :3]


def intervention(rig, trial, rotation):
    d = trial.data
    waypoints = []

    def step(delta, closed, speed=.004, hold=2):
        start = d.mocap_pos[0].copy()
        n = max(1, int(np.ceil(np.linalg.norm(delta)/speed)))
        for t in np.linspace(0, 1, n+1)[1:]:
            trial.advance(rig, start + t*delta, rotation, closed)
        for _ in range(hold):
            trial.advance(rig, start + delta, rotation, closed)
        waypoints.append(dict(goal=start+delta, upper=rig.upper_position(d).copy(),
                              gripper=rig.hand_pose(d)[:3,3].copy(), closed=closed))

    before = rig.stack(d, trial.settled[2])
    lift_goal = max(.171, rig.upper_position(d)[2]+.010)
    dz = np.r_[0., 0., lift_goal-rig.upper_position(d)[2]]
    step(dz, True)
    for _ in range(2):
        xy = d.body('lower_bowl_body').xpos[:2] - rig.upper_position(d)[:2]
        step(np.r_[xy,0.], True)
    lower_pos = d.body('lower_bowl_body').xpos.copy()
    delta = (lower_pos + np.r_[0.,0.,.069])-rig.upper_position(d)
    step(delta, True)
    after = rig.stack(d, trial.settled[2])
    step(np.zeros(3), False, hold=4)
    step(np.array([0.,0.,.08]), False, hold=36)
    return dict(before=before, after=after, waypoints=waypoints, report=trial.report(rig))


def run():
    split=json.loads((ROOT/'training_dataset/split.json').read_text())
    names=split['train']+split['validation']
    cases = json.loads((OUT/'lemon.json').read_text())['rows']
    cases = [r for r in cases if r['lifted'] and r['complete_grasp_cycle'] and not r['success']]
    rig = BowlRig(SCENE, ROOT/'calibration.simulation.json', np.array([[-.43,.18],[-.20,.40]]))
    rows=[]
    try:
        for row in cases:
            trial, rotation = setup_through_close(rig,row,names.index(row['episode']))
            results=intervention(rig,trial,rotation)
            print(json.dumps(dict(episode=row['episode'],
                                  before_xy_mm=results['before']['horizontal_offset_m']*1000,
                                  after_xy_mm=results['after']['horizontal_offset_m']*1000,
                                  success=results['report']['success'],
                                  stable_release_s=results['report']['stable_release_s'])),flush=True)
            rows.append(dict(episode=row['episode'], **results))
    finally:
        rig.close()
    write(OUT/'placement_oracle.json',dict(episodes=len(rows),scene_sha256=sha(SCENE/'scene.xml'),
          controlled_changes='After the original last closed frame, translate the gripper with simulated bowl position feedback, retain rotation, then release.',
          successes=sum(r['report']['success'] for r in rows), rows=rows))


if __name__=='__main__':
    run()

