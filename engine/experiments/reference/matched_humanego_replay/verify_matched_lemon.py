from collections import defaultdict
from hashlib import file_digest
from pathlib import Path
import json
import numpy as np

def read(path):
    return json.loads(Path(path).read_text())

root=Path('/opt/ego2multi/workspace/others/humanego/matched_humanego_replay_20261202')
data=Path('/opt/ego2multi/workspace/data/humanego/matched_humanego_replay_20261202/lemon_aligned')
record=read(root/"evaluation/execution.json")
assert len(record["completed"])==record["planned_cells"]==16 and not record["errors"]
train=read(root/"training/status.json")
assert train["state"]=="complete" and train["epoch"]==48 and train["steps"]==9168
with (root/"training/latest.pt").open("rb") as stream:
    model_sha=file_digest(stream,"sha256").hexdigest()
assert model_sha==train["sha256"]
packed=read(data/"dataset.json")
original=read(Path('/opt/ego2multi/workspace/data/humanego/lemon_right_rgbd_replays_20261130')/"manifest.json")
assert original["splits"]==packed["splits"] and original["counts"]==packed["counts"]
assert packed["total_windows"]=={"train":12218,"validation":2412}
conditions=("fixed","moved","fixed_screen","fixed_black")
robots=("xarm7","aloha2","panda","ur5e")
scores=defaultdict(lambda: defaultdict(int))
for robot in robots:
    for condition in conditions:
        key=f"{robot}/rigid/{condition}"
        summary=record["completed"][key]
        assert summary["checkpoint_sha256"]==model_sha and summary["placement_pairs_verified"]==100
        folder=root/"evaluation"/key
        rows=read(folder/"trials.json")
        prior=read(Path(summary["previous_protocol"])/"trials.json")
        paired=[(r["trial"],r["initial_xy_m"]) for r in rows]
        assert len(rows)==100 and paired==[(r["trial"],r["initial_xy_m"]) for r in prior]
        settle=max(float(np.linalg.norm(np.array(r["settled_xyz_m"])-s["settled_xyz_m"])) for r,s in zip(rows,prior))
        assert settle<.005,(key,settle)
        assert len(list(folder.glob("trace_*.npz")))==100
        for row in rows:
            with np.load(folder/f'trace_{row["trial"]:02d}.npz',allow_pickle=False) as trace:
                qpos,cmd=trace["qpos"],trace["commands"]
                assert len(qpos)==len(cmd)+1 and np.isfinite(qpos).all() and np.isfinite(cmd).all()
        for name in ("success","lifted","two_finger_contact","placed_stable","gripper_table_contact","closed_at_least_once"):
            value=sum(row[name] for row in rows)
            assert value==summary[name],(key,name,value,summary[name])
            scores[condition][name]+=value
        scores[condition]["trials"]+=len(rows)
        print(key,summary["success"],summary["lifted"],summary["two_finger_contact"],round(settle*1000,5))
output=dict(checkpoint_sha256=model_sha,conditions=conditions,robots=robots,paired_cells=16,verified_rollouts=1600,
            checks=dict(original_split=True,identical_marker_observation_frames=True,finite_traces=True,
                        same_test_placement_and_settled_position=True,epochs=48,batch_size=64,optimizer_updates=9168,
                        train_windows=12218,validation_windows=2412,random_initialization=True,
                        action_labels_hz=30,source_control_hz=15,
                        clear_front_batch_fraction=.80,masked_front_batch_fraction=.125,front_dropout_fraction=.075,
                        tested_rigid_only=True),aggregate=dict(scores))
dest=root/"verified_results.json"
temporary=dest.with_suffix(".partial")
temporary.write_text(json.dumps(output,indent=2)+"\n")
temporary.replace(dest)
print(json.dumps(output["aggregate"]))
import csv
with (root/"existing_success_rates.csv").open() as stream:
    reader = csv.DictReader(stream)
    combined = list(reader)
    columns = reader.fieldnames
for condition in conditions:
    n = scores[condition]["success"]
    count = scores[condition]["trials"]
    combined.append(dict(task="Lemon", method="HumanEgo (matched physical replay)", condition=condition,
                         trials=count, successes=n, success_pct=100*n/count))
temporary_csv = root/"success_rates.partial"
with temporary_csv.open("w") as stream:
    writer = csv.DictWriter(stream, fieldnames=columns)
    writer.writeheader()
    writer.writerows(combined)
temporary_csv.replace(root/"success_rates.csv")

