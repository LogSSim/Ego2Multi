"""Verify replay provenance, Flow Matching training, and the paired closed-loop evaluations."""
import argparse
import csv
import hashlib
import json
from itertools import product
from pathlib import Path

import h5py
import numpy as np


def load(path):
    return json.loads(path.read_text())


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream,"sha256").hexdigest()


def verify_replays(args, manifest):
    replay = [r for folder in (args.original,args.out/"recorded_new")
              for r in load(folder/"summary.json")["results"]]
    records = {r["episode"]:r for r in replay}
    chosen = manifest["splits"]["train"]+manifest["splits"]["validation"]
    assert len(replay)==len(records)==51
    assert set(chosen+manifest["held_out"]+manifest["replay_failures"])==set(records)
    assert not (set(chosen) & set(manifest["held_out"]))
    receipts = load(args.data/"receipts.json")
    assert set(chosen)==set(manifest["counts"])==set(receipts)
    for ep in chosen:
        receipt = receipts[ep]
        assert records[ep]["success"]
        assert receipt["source_actions_sha256"]==records[ep]["source_actions_sha256"]
        assert receipt["scene_xml_sha256"]==records[ep]["scene_xml_sha256"]
        path = args.data/(ep+".h5")
        assert sha(path)==receipt["h5_sha256"]
        folder = Path(receipt["source_scene"])
        assert sha(folder/"trace.npz")==receipt["trace_sha256"]
        with h5py.File(path,"r") as h, np.load(folder/"trace.npz") as archive:
            assert h["rgb"].shape==(manifest["counts"][ep],2,180,320,3)
            assert h["y_action"].shape==(len(h["rgb"]),50,10)
            assert h["ict"].shape==(len(h["rgb"]),4,8,20)
            np.testing.assert_array_equal(h["commands"][:],archive["commands"])
            np.testing.assert_array_equal(h["qpos"][:],archive["qpos"])
            assert np.isfinite(h["ict"][:]).all()
            assert np.isfinite(h["y_action"][:]).all()
    return dict(recordings=len(records),successes=sum(r["success"] for r in replay),
                failures=manifest["replay_failures"],
                episodes={split:len(v) for split,v in manifest["splits"].items()},
                windows={split:sum(manifest["counts"][e] for e in v) for split,v in manifest["splits"].items()},
                right_depth_windows=sum(r["depth_windows"] for r in receipts.values()),
                reference_camera_calibration=manifest["preparation"]["reference_calibration_sha256"])


def verify_training(out, manifest_sha):
    status = load(out/"status.json")
    config = load(out/"config.json")
    history = [json.loads(line) for line in (out/"epochs.jsonl").read_text().splitlines()]
    assert status["state"]=="complete" and status["sha256"]==sha(out/"policy.pt")
    assert config["data_manifest_sha256"]==manifest_sha
    assert config["initialization"]=="random" and config["selection"]=="fixed final EMA epoch"
    assert config["epochs"]==status["epoch"]==48 and config["batch"]==64 and config["lr"]==2e-4
    assert [r["epoch"] for r in history]==list(range(1,49))
    assert np.isfinite([r["loss"] for r in history]).all()
    return dict(checkpoint=str(out/"policy.pt"),checkpoint_sha256=status["sha256"],epochs=48,
                updates=status["steps"],loss_first=history[0]["loss"],loss_last=history[-1]["loss"])


def verify_evaluation(root, manifest, checkpoint_sha256):
    rows = []
    for layout, condition in [*product(("fix","fix_right"),("fixed","moved","fixed_screen","fixed_black")),
                              ("fix_right_no_depth","fixed_black")]:
        path = root/layout/condition
        summary = load(path/"summary.json")
        result = load(path/"trials.json")
        assert summary["checkpoint_sha256"]==checkpoint_sha256
        assert [trial["episode"] for trial in result]==summary["held_out"]==manifest["held_out"]
        assert summary["trials"]==len(result)==summary["calibrated"]==5
        assert summary["successes"]==sum(t["success"] for t in result)
        assert summary["maximum_seconds"]==14 and summary["policy_hz"]==15
        assert summary["replan_frames"]==8 and summary["solver_steps"]==20
        for trial in result:
            with np.load(path/(trial["episode"]+".npz"),allow_pickle=False) as trace:
                qpos, commands = trace["qpos"], trace["commands"]
                assert len(qpos)==len(commands)+1==trial["frames"]+1
                assert np.isfinite(qpos).all() and np.isfinite(commands).all()
            if trial["success"]:
                assert trial["lifted"] and trial["placed_stable"] and trial["two_finger_contact"]
                assert trial["max_lift_mm"]>=30 and trial["lift_with_two_fingers_s"]>=.1-1e-8
                assert trial["stable_release_s"]>=.5-1e-8
        columns = ("condition","trials","successes","success_rate","lifted","stable_placement","right_depth_observations")
        rows.append(dict(layout=layout,**{column:summary[column] for column in columns}))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("data","out","original"):
        parser.add_argument("--"+name,type=Path,required=True)
    args = parser.parse_args()
    manifest_path = args.data/"manifest.json"
    manifest = load(manifest_path)
    replay = verify_replays(args,manifest)
    training = verify_training(args.out/"training",sha(manifest_path))
    tests = verify_evaluation(args.out/"evaluation",manifest,training["checkpoint_sha256"])
    report = dict(status="verified",recorded_replay=replay,training=training,closed_loop=tests)
    (args.out/"audit.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    with (args.out/"closed_loop.csv").open("w",newline="") as stream:
        writer = csv.DictWriter(stream,fieldnames=list(tests[0]))
        writer.writeheader()
        writer.writerows(tests)
    print(json.dumps(report),flush=True)


if __name__=="__main__":
    main()
