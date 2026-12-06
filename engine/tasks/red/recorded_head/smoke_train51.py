"""Exercise the normal trainer with actual task inputs before the full run."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import time

from new_skill_1118_remote_runtime import write

p=argparse.ArgumentParser()
for key in ("out","trainer","vendor","backbone"):
    p.add_argument("--"+key,type=Path,required=True)
a=p.parse_args()
directory=a.out/"training_smoke"
directory.mkdir(exist_ok=True)
dest=directory/"inputs"/"episodes"
dest.mkdir(parents=True,exist_ok=True)
all_train=json.loads((a.out/"dataset/split.json").read_text())["train"]
episodes=a.out/"dataset/episodes"
deadline=time.monotonic()+7200
while time.monotonic()<deadline:
    available=[ep for ep in all_train if (episodes/f"{ep}.npz").is_file()
               and (a.out/"dataset/receipts"/f"{ep}.json").is_file()]
    if len(available)>=3:
        break
    time.sleep(15)
else:
    raise TimeoutError("No actual task inputs reached the smoke preflight")
selected=available[:3]
split=dict(train=selected[:1],validation=selected[1:2],test=selected[2:])
for ep in selected:
    item=dest/f"{ep}.npz"
    if not item.exists():
        item.symlink_to(episodes/item.name)
write(dest.parent/"split.json",split)
contract=json.loads((a.out/"visual/contract.json").read_text())
write(dest.parent/"preparation_report.json",dict(status="passed",task="put red block in bowl",
      target_recipe="ours_hawor_pinch_v1",camera_names=["head_left"],coordinate_frame="desk_marker",
      visual_preprocessing_id=contract["id"],visual_preprocessing_contract=contract))
args=[sys.executable,"-u",str(a.trainer),"--source",str(dest),"--output",str(directory/"model"),
      "--vendor",str(a.vendor),"--epochs","1","--batch-size","32","--workers","0","--device","cuda:0",
      "--target-version","lemon_close090_marker","--allow-offline-observations","--use-depth",
      "--camera-names","head_left","--split-counts","1","1","1","--split-file",str(dest.parent/"split.json"),
      "--backbone-weights",str(a.backbone)]
subprocess.run(args,check=True)
metrics=json.loads((directory/"model/metrics.json").read_text())
assert (directory/"model/best.pt").is_file() and metrics["test_evaluations_this_run"]==1
write(directory/"verification.json",dict(status="passed",isolated_from_full_training=True,
      episodes=selected,checkpoint=str(directory/"model/best.pt")))
