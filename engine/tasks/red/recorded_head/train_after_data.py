"""Wait for the verified batch, then run pinned ACT training and the held-out test."""
import argparse
from datetime import datetime, timezone
import fcntl
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time
import traceback

from new_skill_1118_remote_runtime import sha, write
from verify_dataset51 import verify


def read_json(path):
    return json.loads(path.read_text()) if path.is_file() else {}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("out","data","previous","trainer","vendor","backbone"):
        p.add_argument("--"+key,type=Path,required=True)
    a=p.parse_args()
    run=a.out/"act_head_rgbd_100ep"
    run.mkdir(exist_ok=True)
    lock=(run/"job.lock").open("w")
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    status=run/"job.json"
    def state(stage,**values):
        write(status,dict(stage=stage,utc=datetime.now(timezone.utc).isoformat(),**values))
    deadline=time.monotonic()+43000
    try:
        transfer=a.out/"pipeline_status.json"
        while time.monotonic()<deadline:
            t=read_json(transfer)
            if t.get("originals_verified")==30:
                break
            state("waiting_for_verified_originals",new_originals_verified=t.get("originals_verified",0))
            time.sleep(20)
        else:
            raise TimeoutError("H20 originals still incomplete")
        state("rehashing_originals")
        if read_json(a.out/"verification.json").get("status")!="verified":
            verify(a.out,a.data,a.previous)
        dataset=a.out/"dataset"
        while time.monotonic()<deadline:
            record=read_json(dataset/"preparation_report.json")
            if record.get("status")=="passed":
                break
            status_read=read_json(dataset/"status.json")
            if status_read.get("errors"):
                raise RuntimeError(f"Dataset packaging requires repair: {status_read['errors']}")
            state("waiting_for_prepared_dataset",prepared=status_read.get("prepared",0))
            time.sleep(20)
        else:
            raise TimeoutError("Training inputs never reached verification")
        assert record["episode_count"]==51 and record["split_counts"]=={"train":41,"validation":5,"test":5}
        assert sha(dataset/"split.json")==record["split_sha256"]
        assert sha(a.backbone).startswith("f37072fd")
        command=[sys.executable,"-u",str(a.trainer),"--source",str(dataset/"episodes"),
                 "--vendor",str(a.vendor),"--epochs","100","--workers","4","--device","cuda:0",
                 "--target-version","lemon_close090_marker","--use-depth","--allow-offline-observations",
                 "--camera-names","head_left","--split-counts","41","5","5","--split-file",str(dataset/"split.json"),
                 "--checkpoint-every","10","--backbone-weights",str(a.backbone)]
        check=command+["--batch-size","128","--output",str(run/"preflight"),
                      "--check-only","--benchmark-batches","64","128"]
        state("preflight",command=check,preparation_sha256=sha(dataset/"preparation_report.json"))
        result=read_json(run/"preflight/verification.json")
        if not result.get("passed"):
            with (run/"preflight.log").open("a") as log:
                subprocess.run(check,check=True,stdout=log,stderr=subprocess.STDOUT)
            result=read_json(run/"preflight/verification.json")
        assert result["passed"] and result["depth_loaded"] and result["gradient_l1"]["camera_extrinsic_input"]>0
        expected={name:v["prepared_npz_sha256"] for name,v in record["episodes"].items()}
        assert read_json(run/"preflight/input_sha256.json")==expected
        batches=[row["batch_size"] for row in result["benchmarks"] if row["passed"]]
        if not batches:
            raise RuntimeError("Both tested ACT batch sizes failed the preflight")
        batch=max(batches)
        train=command+["--batch-size",str(batch),"--output",str(run)]
        current=read_json(run/"status.json")
        if current.get("status")!="complete":
            if (run/"last.pt").is_file():
                train.append("--resume")
            state("training",command=train,batch_size=batch)
            with (run/"training.log").open("a") as log:
                subprocess.run(train,stdout=log,stderr=subprocess.STDOUT,check=True)
        current=read_json(run/"status.json")
        metrics=read_json(run/"metrics.json")
        assert current["status"]=="complete" and "test" in metrics and (run/"best.pt").is_file()
        state("training_and_offline_test_complete",batch_size=batch,checkpoint=str(run/"best.pt"),
              checkpoint_sha256=sha(run/"best.pt"),metrics=str(run/"metrics.json"))
    except Exception as err:
        state("failed",error=repr(err))
        traceback.print_exc()
        raise


if __name__=="__main__":
    main()
