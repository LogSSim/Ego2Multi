"""Run and verify the paired 100-placement red block in bowl evaluation."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
import fcntl
import hashlib
import io
import json
import os
from pathlib import Path
import queue
import subprocess
import sys
import time

import numpy as np


METHODS = ("marker_single", "ours", "humanego")
CONDITIONS = ("fixed", "moved", "fixed_screen", "fixed_black")
CONDITION_LABELS = ("固定 Marker，无遮挡", "重摆 Marker，无遮挡", "前视小灰块", "前视大黑块")
RANGES = ((0, 24), (24, 48), (48, 72), (72, 96), (96, 100))
COLUMNS = ("humanego", "marker_single", "ours")
LABELS = dict(humanego="HumanEgo（相机系）", marker_single="单前视 RGB（Marker-ICT）",
              ours="Ours（前视 RGB + 侧面 RGB-D）")


def read(path):
    return json.loads(path.read_text())


def sha(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def write(path, value):
    scratch = path.with_name(path.name+".partial")
    scratch.write_text(value,encoding="utf-8")
    scratch.replace(path)


def job_dir(out, method, condition, start, stop):
    return out/method/condition/f"{start:03}-{stop:03}"


def invocation(args, job):
    method,condition,start,stop = job
    here = Path(__file__).resolve().parent
    baseline = method=="humanego"
    cmd = [sys.executable,"-u",str(here/("evaluate_red_humanego.py" if baseline else "evaluate_red_flow.py"))]
    cmd += ["--old",str(args.old),"--new",str(args.new),"--calibration",str(args.calibration),
            "--reference-scene",str(args.reference_scene),"--placements",str(args.placements),
            "--manifest",str(args.human_manifest if baseline else args.marker_manifest),
            "--checkpoint",str(args.human_checkpoint if baseline else args.marker_checkpoint),
            "--condition",condition,"--trial-start",str(start),"--trial-stop",str(stop),
            "--out",str(job_dir(args.out,*job))]
    if not baseline:
        cmd += ["--layout","fix" if method=="marker_single" else "fix_right"]
    return cmd,args.human_pythonpath if baseline else args.marker_pythonpath


def check_shard(args, job, bank, hashes, *, verify_traces=False):
    method,condition,start,stop = job
    folder = job_dir(args.out,*job)
    summary = read(folder/"summary.json")
    rows = read(folder/"trials.json")
    if (summary["condition"],summary["trial_start"],summary["trial_stop"],summary["trials"],
        summary["placements_sha256"],summary["checkpoint_sha256"]) != (
            condition,start,stop,stop-start,hashes["placements"],hashes[method]):
        raise ValueError(f"Wrong shard identity at {folder}")
    if len(rows)!=summary["trials"] or sum(row["success"] for row in rows)!=summary["successes"]:
        raise ValueError(f"Outcome counts disagree at {folder}")
    if method=="marker_single" and (summary["layout"]!="fix" or summary["right_depth_observations"]!=0):
        raise ValueError("The single-view Marker-ICT control used side-camera data")
    if method=="ours" and (summary["layout"]!="fix_right" or not summary["right_depth"]):
        raise ValueError("The Ours policy is missing right RGB-D")
    for row, placement in zip(rows,bank[start:stop]):
        if row["episode"]!=placement["id"] or row["reset"]["source_episode"]!=placement["source_episode"]:
            raise ValueError(f"Wrong placement identity in {folder}")
        for actual,expected in (("red_initial_xyz_m","red_settled_xyz_m"),
                                ("bowl_initial_xyz_m","bowl_settled_xyz_m")):
            np.testing.assert_allclose(row["reset"][actual],placement[expected],atol=1e-9,rtol=0)
        if row["success"] and (not row["two_finger_contact"] or row["lift_with_two_fingers_s"]<.1-1e-8
                               or row["stable_release_s"]<.5-1e-8 or row["max_lift_mm"]<30-1e-6):
            raise ValueError(f"Successful trial has no qualified physical grasp at {folder}")
        if verify_traces:
            with np.load(folder/(row["episode"]+".npz"),allow_pickle=False) as trace:
                if not len(trace["qpos"])==len(trace["commands"])+1==row["frames"]+1:
                    raise ValueError(f"Trace length is inconsistent at {folder}")
                if not all(np.isfinite(trace[key]).all() for key in ("qpos","commands")):
                    raise ValueError(f"Nonfinite physical trace at {folder}")
    return rows, summary


def execute(args, gpu, job, bank, hashes):
    method,condition,start,stop = job
    score_path = job_dir(args.out,*job)/"summary.json"
    if score_path.exists():
        return check_shard(args,job,bank,hashes)[1]
    cmd,ppath = invocation(args,job)
    env = dict(os.environ,PYTHONPATH=ppath,CUDA_VISIBLE_DEVICES=str(gpu),CUDA_DEVICE_ORDER="PCI_BUS_ID",
               MUJOCO_GL="egl",PYOPENGL_PLATFORM="egl",OMP_NUM_THREADS="2",OPENBLAS_NUM_THREADS="1",
               MKL_NUM_THREADS="1")
    stem = f"{method}_{condition}_{start:03}-{stop:03}"
    for attempt in (1,2):
        log = args.out/"logs"/f"{stem}.{attempt}.log"
        print(f"start gpu={gpu} {stem} attempt={attempt}",flush=True)
        began = time.monotonic()
        with log.open("w") as stream:
            proc = subprocess.run(["nice","-n","8",*cmd],stdout=stream,stderr=subprocess.STDOUT,env=env)
        print(f"exit gpu={gpu} {stem} status={proc.returncode} elapsed_s={time.monotonic()-began:.1f}",flush=True)
        if proc.returncode == 0:
            return check_shard(args,job,bank,hashes)[1]
    raise RuntimeError(f"{stem} failed twice, see {log}")


def write_result(args, bank, hashes):
    table = {}
    trials_stream = io.StringIO()
    trials_csv = csv.writer(trials_stream)
    trials_csv.writerow(("method","condition","trial_id","source_episode","success","lift","placement",
                         "red_x_m","red_y_m","bowl_x_m","bowl_y_m"))
    for method in COLUMNS:
        for condition in CONDITIONS:
            rows = []
            boards = []
            for start,stop in RANGES:
                group,_ = check_shard(args,(method,condition,start,stop),bank,hashes,verify_traces=True)
                rows.extend(group)
            for row in rows:
                reset = row["reset"]
                boards.append(reset["board_true"])
                trials_csv.writerow((method,condition,row["episode"],reset["source_episode"],
                                     int(row["success"]),int(row["lifted"]),int(row["placed_stable"]),
                                     *reset["red_initial_xyz_m"][:2],*reset["bowl_initial_xyz_m"][:2]))
            if len(rows)!=100:
                raise ValueError(f"Expected 100 outcomes for {method}/{condition}")
            table[method,condition] = dict(n=len(rows),successes=sum(r["success"] for r in rows),
                                          lifted=sum(r["lifted"] for r in rows),
                                          stable_placement=sum(r["placed_stable"] for r in rows),boards=boards)
    for condition in CONDITIONS:
        if not all(table[method,condition]["boards"]==table["ours",condition]["boards"] for method in COLUMNS):
            raise ValueError(f"The paired markers differ under {condition}")
    output = io.StringIO()
    writer = csv.writer(output)
    writer.writerow(("method","condition","successful_trials","total_trials","success_rate",
                     "lifted_trials","stable_placement_trials"))
    report = ["# 红块入碗 · 100 摆位闭环仿真", "",
              "| 方法 | "+" | ".join(CONDITION_LABELS)+" |","|---|"+"---:|"*4]
    for method in COLUMNS:
        scores = [table[method,c] for c in CONDITIONS]
        for condition,r in zip(CONDITIONS,scores):
            writer.writerow((method,condition,r["successes"],r["n"],r["successes"]/r["n"],
                             r["lifted"],r["stable_placement"]))
        report.append("| "+LABELS[method]+" | "+" | ".join(f'{r["successes"]}/{r["n"]}（{r["successes"]}%）' for r in scores)+" |")
    report += ["", "每格测试同一组 100 个不同摆位。每条留出录像的仿真场景派生 20 个摆位，"
                   "在策略运行前通过物理复位核验。单前视 Marker-ICT 和 Ours 共用 Lemon 流程训练的 48 轮权重。"
                   "四种条件对齐了红块和碗的初始位姿及 Marker 位置。"]
    write(args.out/"COMPARISON.md","\n".join(report)+"\n")
    write(args.out/"comparison.csv",output.getvalue())
    write(args.out/"trials.csv",trials_stream.getvalue())


def run(args):
    layouts = read(args.placements)
    bank = layouts["placements"]
    if len(bank)!=100 or len({r["id"] for r in bank})!=100 or [r["index"] for r in bank]!=list(range(100)):
        raise ValueError("Expected an ordered placement bank of 100 unique trials")
    if layouts["manifest_sha256"]!=sha(args.marker_manifest):
        raise ValueError("Placement bank references a different replay training manifest")
    marker = sha(args.marker_checkpoint)
    hashes = dict(marker_single=marker,ours=marker,humanego=sha(args.human_checkpoint),placements=sha(args.placements))
    jobs = [(method,condition,start,stop) for condition in CONDITIONS for start,stop in RANGES for method in METHODS]
    pending = queue.Queue()
    done_counts = {f"{m}/{c}":0 for m in METHODS for c in CONDITIONS}
    for job in jobs:
        pending.put(job)

    def worker(gpu):
        while True:
            try:
                job = pending.get_nowait()
            except queue.Empty:
                return
            try:
                events.put((job,execute(args,gpu,job,bank,hashes),None))
            except Exception as e:
                events.put((job,None,str(e)))

    def status(state, errors):
        value = dict(state=state,completed_trials=sum(done_counts.values()),target_trials=1200,
                     per_cell=done_counts,checkpoint_sha256=hashes,failed_shards=errors)
        write(args.out/"status.json",json.dumps(value,indent=2)+"\n")

    events = queue.Queue()
    errors = {}
    status("running",errors)
    lanes = [gpu for gpu in args.gpus for _ in range(args.workers_per_gpu)]
    with ThreadPoolExecutor(max_workers=len(lanes)) as pool:
        workers = [pool.submit(worker,gpu) for gpu in lanes]
        for _ in jobs:
            job,result,error = events.get()
            method,condition,start,stop = job
            if error:
                errors[f"{method}/{condition}/{start:03}-{stop:03}"] = error
            else:
                done_counts[f"{method}/{condition}"] += result["trials"]
            status("running",errors)
        for result in as_completed(workers):
            result.result()
    if errors:
        status("failed",errors)
        raise RuntimeError(f"{len(errors)} evaluation shards failed")
    try:
        write_result(args,bank,hashes)
    except Exception as e:
        status("failed",{"audit":str(e)})
        raise
    status("complete",{})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("old","new","calibration","reference-scene","placements","marker-manifest","human-manifest",
                "marker-checkpoint","human-checkpoint","out"):
        p.add_argument("--"+key,type=Path,required=True)
    p.add_argument("--marker-pythonpath",required=True)
    p.add_argument("--human-pythonpath",required=True)
    p.add_argument("--gpus",type=int,nargs="+",required=True)
    p.add_argument("--workers-per-gpu",type=int,default=4)
    args = p.parse_args()
    if args.workers_per_gpu<1 or len(args.gpus)!=len(set(args.gpus)):
        p.error("Use a positive worker count and unique GPU indices")
    (args.out/"logs").mkdir(parents=True,exist_ok=True)
    with (args.out/"run.lock").open("w") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        run(args)
