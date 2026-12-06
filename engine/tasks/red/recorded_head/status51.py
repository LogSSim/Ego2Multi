"""Summarize the task's current, independently published artifacts."""
from datetime import datetime
import json
from pathlib import Path
import sys
from zoneinfo import ZoneInfo

folder=Path(sys.argv[1])
transfer=folder/"transfer"
def read(path):
    return json.loads(path.read_text()) if path.is_file() else {}
pipe=read(folder/"pipeline_status.json")
vis=read(folder/"visual_status.json")
dataset=read(folder/"dataset/status.json")
train=read(folder/"act_head_rgbd_100ep/job.json")
fit=read(folder/"act_head_rgbd_100ep/status.json")
test=read(folder/"sim_test/summary.json")
smoke=read(folder/"training_smoke/verification.json")
def failed_log(name):
    path=folder/"logs"/name
    if not path.is_file():
        return False
    with path.open("rb") as log:
        log.seek(max(0,path.stat().st_size-8192))
        return b"Traceback (most recent call last)" in log.read()
smoke_error=not smoke and failed_log("training_smoke.log")
test_error=test.get("status")!="complete" and failed_log("sim_evaluation.log")
compressed=0
packs={"head":0,"fix":0}
for item in transfer.glob("episode_*"):
    if item.suffix not in (".pack",".partial") or ".json" in item.name:
        continue
    compressed+=item.stat().st_size if item.is_file() else 0
    if item.suffix==".pack":
        packs[item.name.split(".")[1]]+=1
errors={}
for key,message in pipe.get("transfer_errors",{}).items():
    ep,role=key.split(":")
    receipt=folder/"head_input"/ep/"head_verified.json" if role=="head" else transfer/f"{ep}.verified.json"
    if not receipt.is_file():
        errors[key]=message
receipts=folder/"visual"
visual_errors={}
for state in sorted(folder.glob("visual_status_*.json")):
    visual_errors.update(read(state).get("failures",{}))
result=dict(clock=datetime.now(ZoneInfo("Asia/Shanghai")).strftime("%H:%M:%S"),
            received_bytes=compressed,packs=packs,verified_HEAD=pipe.get("head_verified"),
            new_originals=pipe.get("originals_verified"),new_actions=pipe.get("extracted"),
            prepared_visuals=len(list(receipts.glob("episode_*.json"))),prepared_dataset=dataset.get("prepared",0),
            transfer_errors=errors,action_errors=pipe.get("action_errors",{}),visual_errors=visual_errors,
            dataset_errors=dataset.get("errors",{}),train_stage=train.get("stage"),train_error=train.get("error"),
            epoch=fit.get("epoch"),target_epochs=fit.get("epochs"),
            test_done=test.get("tested",0),test_status=test.get("status"),
            smoke_status=smoke.get("status"),smoke_error=smoke_error,test_error=test_error)
print(json.dumps(result,ensure_ascii=False))
