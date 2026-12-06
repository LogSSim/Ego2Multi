"""Confirm the 8-step run used the same frozen checkpoint and scenes."""
import json
from pathlib import Path
import sys
import numpy as np

from new_skill_1118_remote_runtime import write

out=Path(sys.argv[1])
load=lambda path:json.loads(path.read_text())
test=out/"sim_test_chunk8"
control=load(out/"sim_test/summary.json")
summary=load(test/"summary.json")
accepted=out/"completion_verification.json"
proof=load(accepted)
assert summary["status"]=="complete" and summary["tested"]==5 and summary["execution_steps"]==8
assert summary["checkpoint_sha256"]==control["checkpoint_sha256"]==proof["checkpoint_sha256"]
assert len(summary["results"])==len(control["results"])==5
frames=0
queries=0
for row,one_step in zip(summary["results"],control["results"]):
    assert row["episode"]==one_step["episode"]
    assert row["recorded_replay_success"]==one_step["recorded_replay_success"]
    assert row["scene_xml_sha256"]==one_step["scene_xml_sha256"]
    assert row["source_action_sha256"]==one_step["source_action_sha256"]
    assert row["checkpoint_epoch"]==proof["best_epoch"]
    folder=test/row["episode"]
    with np.load(folder/"trace.npz",allow_pickle=False) as trace:
        count=row["frames"]
        query=row["inference_queries"]
        assert query==(count+7)//8
        assert trace["predicted_chunks"].shape==(query,8,10)
        assert trace["feedback_state10"].shape==(query,10)
        assert trace["qpos"].shape[0]==count+1 and np.isfinite(trace["qpos"]).all()
        assert np.all(trace["valid_depth_pixel_count"]>0)
        np.testing.assert_array_equal(trace["inference_steps"],np.arange(0,count,8))
        expected=trace["predicted_chunks"].reshape(-1,10)[:count]
        np.testing.assert_allclose(trace["commands"][:,:3],expected[:,:3],rtol=0,atol=1e-8)
        np.testing.assert_array_equal(trace["commands"][:,-1],expected[:,9])
    frames+=count
    queries+=query
proof.update(chunk8_policy_successes=summary["successes"],chunk8_held_out_rollouts=5,
             chunk8_verified_commands=frames,chunk8_inference_queries=queries,
             same_checkpoint_and_scene_hashes=True)
write(accepted,proof)
print(json.dumps(proof),flush=True)
for row in summary["results"]:
    print(row["episode"],row["success"],row["closed_at_least_once"],row["two_finger_contact"],
          round(row["max_lift_mm"],2),row["recorded_replay_success"],flush=True)
