"""Cross-check training and the exact five planned model rollouts."""
import json
from pathlib import Path
import sys

import numpy as np

from new_skill_1118_remote_runtime import sha,write

p=Path(sys.argv[1])
run=p/"act_head_rgbd_100ep"
sim=p/"sim_test"
load=lambda f:json.loads(f.read_text())
original=load(p/"verification.json")
dataset=load(p/"dataset/preparation_report.json")
split=load(p/"dataset/split.json")
job=load(run/"job.json")
fit=load(run/"status.json")
metrics=load(run/"metrics.json")
test=load(sim/"summary.json")
assert original["status"]=="verified" and original["episodes"]==51 and original["original_files"]==255
assert (dataset["total_frames"],dataset["valid_frames"],dataset["episode_count"])==(8725,8725,51)
assert all(original["per_episode"][ep]["original_files"]["episode.hdf5"]==item["source_hdf5_sha256"]
           for ep,item in dataset["episodes"].items())
assert all(dataset["episodes"][ep]["prepared_npz_sha256"]==digest
           for ep,digest in load(run/"input_sha256.json").items())
assert sorted(set(sum(split.values(),[])))==sorted(original["per_episode"])
assert sum(len(group) for group in split.values())==51
assert split==load(run/"split.json")
assert job["stage"]=="training_and_offline_test_complete" and fit["status"]=="complete" and fit["epoch"]==100
checkpoint=run/"best.pt"
digest=sha(checkpoint)
assert digest==job["checkpoint_sha256"]==test["checkpoint_sha256"]
assert (metrics["test_evaluations_this_run"],test["status"],test["tested"],test["requested"])==(1,"complete",5,5)
assert [item["episode"] for item in test["results"]]==split["test"]
queries=0
for item in test["results"]:
    assert item["checkpoint_epoch"]==metrics["best_epoch"]
    assert item["checkpoint_sha256"]==digest
    name=item["episode"]
    assert item["source_action_sha256"]==dataset["episodes"][name]["source_action_sha256"]
    folder=sim/name
    assert item["scene_xml_sha256"]==sha(folder/"scene.xml")
    assert (folder/"rollout.mp4").stat().st_size>1000
    count=item["inference_queries"]
    assert count==item["frames"] and count>0
    with np.load(folder/"trace.npz",allow_pickle=False) as trace:
        assert trace["predicted_chunks"].shape==(count,8,10)
        assert trace["feedback_state10"].shape==(count,10)
        assert np.isfinite(trace["qpos"]).all() and trace["qpos"].shape[0]==count+1
        assert np.all(trace["valid_depth_pixel_count"]>0)
        np.testing.assert_allclose(trace["commands"][:,:3],trace["predicted_chunks"][:,0,:3],rtol=0,atol=1e-8)
        np.testing.assert_array_equal(trace["commands"][:,-1],trace["predicted_chunks"][:,0,9])
    queries+=count
assert test["successes"]==sum(row["success"] for row in test["results"])
assert test["recorded_replay_successes"]==sum(row["recorded_replay_success"] for row in test["results"])
value=dict(status="verified",original_episodes=51,act_input_frames=8725,trained_epochs=100,
           checkpoint_sha256=digest,checkpoint_bytes=checkpoint.stat().st_size,best_epoch=metrics["best_epoch"],
           recorded_replay_successes=test["recorded_replay_successes"],policy_successes=test["successes"],
           held_out_rollouts=5,verified_inference_commands=queries)
write(p/"completion_verification.json",value)
print(json.dumps(value),flush=True)
