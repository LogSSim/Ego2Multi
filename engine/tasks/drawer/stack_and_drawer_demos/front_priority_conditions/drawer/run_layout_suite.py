"""Run and audit all paired Drawer conditions with the frozen checkpoint and reset bank."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
from queue import Empty, Queue
import subprocess
import time

from conditions import CONDITIONS
from measure import load_json, write_json
from verify_results import aggregate, sha


def main(root, checks, gpus):
    cfg = load_json(root/"experiment.json")
    data, run = Path(cfg["processed"]), root/"run"
    while not checks.exists():
        time.sleep(5)
    evidence = load_json(checks)
    for name in CONDITIONS:
        result = evidence["conditions"][name]
        if result["trials"] != 100 or result["successes"] < evidence["threshold_pct"]:
            raise RuntimeError(f"Replay gate failed for {name}: {result}")
    bank_sha = sha(data/"placements.json")
    checkpoint = {"humanego":run/"training_humanego/latest.pt", "single":run/"training_marker/policy.pt",
                  "dual":run/"training_marker/policy.pt"}
    weights = {k:sha(v) for k,v in checkpoint.items()}
    protocol = dict(methods=list(checkpoint), conditions=CONDITIONS, placements_sha256=bank_sha,
                    checkpoints=weights, humanego_init_frames=10, humanego_latch_radius_m=.16,
                    control_hz={"humanego":10,"single":15,"dual":15}, layout_checks_sha256=sha(checks),
                    training_occluder_center_m=evidence["occluder_training_center_m"],
                    code_sha256={name:sha(Path(__file__).with_name(name)) for name in
                                 ("evaluate.py","conditions.py","observations.py","drawer_sim.py","pose_source.py")})
    protocol_path = root/"evaluation_protocol.json"
    if protocol_path.exists() and load_json(protocol_path)!=json.loads(json.dumps(protocol)):
        raise ValueError("Existing layout evaluation uses another protocol")
    write_json(protocol_path,protocol)
    work = Queue()
    for condition in CONDITIONS:
        for method in checkpoint:
            for shard in range(2):
                work.put((condition,method,shard))
    write_json(root/"status.json",dict(stage="evaluating",expected_shards=work.qsize()))

    def worker(gpu):
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu),CUDA_DEVICE_ORDER="PCI_BUS_ID",
                   MUJOCO_GL="egl",PYOPENGL_PLATFORM="egl",MUJOCO_EGL_DEVICE_ID="0",
                   OMP_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1",MKL_NUM_THREADS="1",LP_NUM_THREADS="2",
                   DRAWER_PAPER_RUNTIME=cfg["paper_runtime"],PYTHONPATH=cfg["task_code"]+":"+cfg["paper_path"])
        while True:
            try:
                condition,method,shard = work.get_nowait()
            except Empty:
                return
            out = run/"evaluation"/method/condition/f"shard_{shard}"
            summary = out/"summary.json"
            if summary.exists():
                receipt = load_json(summary)
                if (receipt["checkpoint_sha256"],receipt["placement_sha256"],receipt["trials"]) != (weights[method],bank_sha,50):
                    raise ValueError(f"Incompatible previous shard {summary}")
                continue
            cmd = [cfg["sim"],"-u",str(Path(cfg["task_code"])/"evaluate.py"),"--run",str(run),"--data",str(data),
                   "--upstream",cfg["upstream"],"--checkpoint",str(checkpoint[method]),"--method",method,
                   "--condition",condition,"--shards","2","--shard",str(shard),"--batch","6",
                   "--humanego-init-frames","10","--out",str(out)]
            with (root/"logs"/f"{method}_{condition}_{shard}.log").open("a") as log:
                subprocess.run(cmd,cwd=root,env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
            print(method,condition,shard,load_json(summary)["successes"],flush=True)

    with ThreadPoolExecutor(max_workers=len(gpus)) as pool:
        list(pool.map(worker,gpus))
    results = aggregate(run,data,conditions=CONDITIONS,layout_checks=checks)
    write_json(root/"status.json",dict(stage="complete",trials=results["evaluations"]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,required=True)
    parser.add_argument("--checks",type=Path,required=True)
    parser.add_argument("--gpus",nargs="+",type=int,required=True)
    args = parser.parse_args()
    main(args.root,args.checks,args.gpus)
