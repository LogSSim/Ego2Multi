"""Shard a four-body Lemon-style benchmark using the verified red SR100 runner."""
import argparse
import fcntl
import json
from pathlib import Path
import sys


SR100=Path(__file__).resolve().parents[1]/"sr100_20261201"
sys.path.insert(0,str(SR100))
import run_red100 as core


ARM_NAMES=("arx_r5",)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("old","new","calibration","reference-scene","placements","marker-manifest","human-manifest",
                "marker-checkpoint","human-checkpoint","native-manifest","geometry","menagerie","models","out"):
        p.add_argument("--"+key,type=Path,required=True)
    p.add_argument("--marker-pythonpath",required=True)
    p.add_argument("--human-pythonpath",required=True)
    p.add_argument("--robot",choices=ARM_NAMES,required=True)
    p.add_argument("--gpus",type=int,nargs="+",required=True)
    p.add_argument("--workers-per-gpu",type=int,default=3)
    args=p.parse_args()
    data=json.loads((args.models/"resets.json").read_text())
    if data["placements_sha256"]!=core.sha(args.placements):
        raise ValueError("Cached native starts use another placement bank")
    actual=data["robots"][args.robot]
    original_check=core.check_shard

    def check(a,job,bank,hashes,*,verify_traces=False):
        adjusted=[dict(row,red_settled_xyz_m=actual[row["id"]]["red"],
                       bowl_settled_xyz_m=actual[row["id"]]["bowl"]) for row in bank]
        rows,summary=original_check(a,job,adjusted,hashes,verify_traces=verify_traces)
        if job[0] in ("marker_single","ours") and summary.get("arm_conditioning")!="masked_unseen":
            raise ValueError("R5 result did not use the masked embodiment token")
        for row,planned in zip(rows,bank[job[2]:job[3]]):
            reset=row["reset"]
            if (reset["planned_red_xy_m"],reset["planned_bowl_xy_m"])!=(planned["red_spawn_xy_m"],
                                                                     planned["bowl_spawn_xy_m"]):
                raise ValueError(f"Native test {row['episode']} used another red or bowl pose")
        return rows,summary

    def invoke(a,job):
        method,condition,start,stop=job
        baseline=method=="humanego"
        cmd=[sys.executable,"-u",str(Path(__file__).with_name("evaluate_native_red.py")),
             "--method",method,"--robot",a.robot,
             "--old",str(a.old),"--new",str(a.new),"--calibration",str(a.calibration),
             "--reference-scene",str(a.reference_scene),"--placements",str(a.placements),
             "--manifest",str(a.human_manifest),"--native-manifest",str(a.native_manifest),
             "--checkpoint",str(a.human_checkpoint if baseline else a.marker_checkpoint),
             "--geometry",str(a.geometry),"--menagerie",str(a.menagerie),"--models",str(a.models),
             "--condition",condition,"--trial-start",str(start),"--trial-stop",str(stop),
             "--out",str(core.job_dir(a.out,*job))]
        return cmd,a.human_pythonpath if baseline else a.marker_pythonpath

    core.invocation,core.check_shard=invoke,check
    (args.out/"logs").mkdir(parents=True,exist_ok=True)
    with (args.out/"run.lock").open("w") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        core.run(args)


if __name__=="__main__":
    main()
