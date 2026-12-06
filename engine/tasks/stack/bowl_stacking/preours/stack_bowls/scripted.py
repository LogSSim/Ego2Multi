"""Verify physical rim grasp and nesting from known initial bowl positions."""

import argparse
import json
from pathlib import Path
import sys

import numpy as np

from geometry import ROOT
sys.path.insert(0,str(ROOT))
from new_skill_1118_remote_runtime import sha, write
from simulation import BowlRig, BowlTrial
from eval_rollout import write_preview


SEED = 251125


def scripted_trial(env, index, xy):
    radial = np.array([1.,0.,0.])
    up = np.array([0.,0.,1.])
    angle = .31
    x = np.cos(angle)*radial-np.sin(angle)*up
    y = -np.sin(angle)*radial-np.cos(angle)*up
    tangent = np.cross(x,y)
    rotation = np.column_stack([x,y,tangent])
    grasp = np.r_[xy,.055]+.057*radial-.0175*y-.018*tangent
    initial = np.eye(4)
    initial[:3,:3] = rotation
    initial[:3,3] = grasp+.070*up
    trial = BowlTrial(env,index,xy,initial,SEED)

    def move(target, closed, frames):
        start = trial.data.mocap_pos[0].copy()
        for fraction in np.arange(1,frames+1)/frames:
            trial.advance(env,start+fraction*(target-start),rotation,closed)

    move(grasp,False,12)
    move(grasp,True,6)
    move(grasp+.114*up,True,18)
    actual_bowl = env.upper_position(trial.data).copy()
    actual_hand = env.hand_pose(trial.data)[:3,3]
    above_lower = actual_hand+np.r_[env.lower_xy,actual_bowl[2]]-actual_bowl
    distance = np.linalg.norm(above_lower-trial.data.mocap_pos[0])
    move(above_lower,True,max(28,int(np.ceil(distance/.009))))
    actual_bowl = env.upper_position(trial.data).copy()
    actual_hand = env.hand_pose(trial.data)[:3,3]
    release = actual_hand+np.r_[env.lower_xy,.129]-actual_bowl
    move(release,True,8)
    move(release,False,4)
    retreat = release+.080*up
    move(retreat,False,14)
    move(retreat,False,35)
    return trial


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('scene','calibration','reset','out'):
        parser.add_argument('--'+key,type=Path,required=True)
    parser.add_argument('--trials',type=int,default=50)
    args = parser.parse_args()
    if args.trials<1:
        parser.error('Provide at least one trial')
    reset = json.loads(args.reset.read_text())
    env = BowlRig(args.scene,args.calibration,reset['upper_xy_bounds'])
    env.lower_xy = np.asarray(reset['lower_xy'])
    placements = np.random.default_rng(SEED).uniform(*env.bounds,size=(args.trials,2))
    rows,representatives = [],[]
    try:
        for index,xy in enumerate(placements):
            try:
                trial = scripted_trial(env,index,xy)
                if trial.success and len(representatives)<3:
                    representatives.append(trial)
                row = trial.report(env)
            except ValueError as error:
                row = dict(trial=index,initial_upper_xy_m=xy,success=False,lifted=False,error=str(error))
            rows.append(row)
            print(json.dumps(dict(trial=index,success=row['success'],lifted=row['lifted'])),flush=True)
        args.out.mkdir(parents=True,exist_ok=True)
        write(args.out/'summary.json',dict(trials=len(rows),successes=sum(row['success'] for row in rows),
            lifted=sum(row['lifted'] for row in rows),known_initial_pose=True,
            seed=SEED,scene_xml_sha256=sha(args.scene/'scene.xml'),results=rows))
        if representatives:
            write_preview(env,representatives,args.out/'rollouts.mp4')
    finally:
        env.close()


if __name__=='__main__':
    main()
