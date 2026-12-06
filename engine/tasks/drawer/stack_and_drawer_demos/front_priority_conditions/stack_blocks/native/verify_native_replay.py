"""Replay the reference controller with the frozen native models and enlarged support block."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing
from pathlib import Path

import mujoco
import numpy as np

from native_stack import NativeStackRig, known_pose_trial
from transport import digest, json_write


def replay(job):
    robot, episode, setup, cases, source, bank, output = job
    path = bank.parent / setup["native_model"]
    if digest(path) != setup["native_model_sha256"]:
        raise ValueError(f"Changed native model {path}")
    rig = NativeStackRig(source/"replay"/episode, robot, mujoco.MjModel.from_binary_path(str(path)))
    rig.controller.reset_q = np.array(setup["reset_q"])
    rig.controller.reference_ik_score = setup["reference_ik_score"]
    initial, offset = np.array(setup["initial"]), np.array(setup["source_offset_tcp_m"])
    rows = []
    try:
        for case in cases:
            trial = known_pose_trial(rig, case, initial, offset)
            score = trial.report(rig)
            np.testing.assert_allclose(trial.settled, case["initial_by_robot"][robot]["red_settled_xyz_m"], atol=1e-9, rtol=0)
            if trial.data.warning.number.any():
                raise RuntimeError(f"Solver warning in {robot}/{case['id']}")
            name = output/robot/(case["id"]+".npz")
            name.parent.mkdir(parents=True,exist_ok=True)
            np.savez_compressed(name,qpos=np.asarray(trial.pose_trace),commands=np.asarray(trial.actions))
            rows.append(dict(robot=robot,episode=case["id"],success=bool(score["success"]),
                             lift_mm=score["max_lift_mm"],stable_release_s=score["stable_release_s"],
                             table_contact=score["gripper_table_contact"],trace_sha256=digest(name)))
            rig.controller.commanded_joints.pop(id(trial.data),None)
    finally:
        rig.close()
    return rows


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ("source","bank","out"):
        parser.add_argument("--"+key,type=Path,required=True)
    parser.add_argument("--workers",type=int,default=12)
    args=parser.parse_args()
    b=json.loads(args.bank.read_text())
    jobs=[(robot,episode,setup,[r for r in b["placements"] if r["source_episode"]==episode],
           args.source,args.bank,args.out)
          for robot,models in b["native_models"].items() for episode,setup in models.items()]
    rows=[]
    with ProcessPoolExecutor(args.workers,mp_context=multiprocessing.get_context("spawn")) as pool:
        for result in pool.map(replay,jobs):
            rows.extend(result)
    cells={}
    for robot in b["native_models"]:
        group=[r for r in rows if r["robot"]==robot]
        assert {r["episode"] for r in group}=={r["id"] for r in b["placements"]} and len(group)==100
        cells[robot]={"successes":sum(r["success"] for r in group),"trials":len(group)}
    json_write(args.out/"summary.json",dict(placements_sha256=digest(args.bank),by_robot=cells,results=rows))
    print(cells,flush=True)


if __name__=="__main__":
    main()
