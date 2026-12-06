"""Replay each capture exactly once, saving a trace and the per-episode physical outcome."""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import fcntl
import json
from pathlib import Path
import time

import cv2
import numpy as np

from h20_pipeline import verified_action
from new_skill_1118_remote_runtime import read, sha, write
from replay_block import BlockScene, build_scene, replay, video

CSV_FIELDS = ("episode", "success", "lifted", "two_finger_contact", "placed_stable",
              "resting_in_bowl", "stacked_start", "complete_grasp_cycle", "valid_actions",
              "replayed_source_frames", "source_frames", "max_lift_mm", "stable_release_s",
              "gripper_table_contact", "contacted_bowl", "error")


def summary(out, expected, results):
    total = len(expected)
    rows = [results[ep] for ep in expected if ep in results]
    executed = sum("error" not in r for r in rows)
    count = lambda key: sum(bool(r.get(key)) for r in rows)
    succeeded = count("success")
    complete = len(rows) == total
    result = dict(mode="recorded_1118", expected=total, processed=len(rows), replayed=executed,
                  missing_or_unreplayable=len(rows)-executed, complete=complete, successes=succeeded,
                  success_rate=succeeded/total if complete else None,
                  success_rate_on_replayed=succeeded/executed if executed else None,
                  dual_contact=count("two_finger_contact"), sustained_lift=count("lifted"),
                  stable_placement=count("placed_stable"), complete_grasp_cycle=count("complete_grasp_cycle"),
                  table_contact=count("gripper_table_contact"), success_without_table_contact=sum(
                      bool(r.get("success")) and not r.get("gripper_table_contact") for r in rows),
                  source_frames=sum(r.get("source_frames",0) for r in rows),
                  valid_action_frames=sum(r.get("valid_actions",0) for r in rows),
                  replayed_action_frames=sum(r.get("replayed_source_frames",0) for r in rows),
                  updated_utc=datetime.now(timezone.utc).isoformat(), results=rows)
    write(out/"summary.json", result)
    partial=out/"trials.csv.partial"
    with partial.open("w") as file:
        table=csv.DictWriter(file,CSV_FIELDS,extrasaction="ignore")
        table.writeheader()
        table.writerows(rows)
    partial.replace(out/"trials.csv")
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("fixture","root","dimensions","out"):
        p.add_argument("--"+name,type=Path,required=True)
    p.add_argument("--timeout",type=int,default=24000)
    a=p.parse_args()
    cv2.setNumThreads(1)
    expected=list(json.loads((a.root/"transfer/inventory.json").read_text())["episodes"])
    dimensions=json.loads(a.dimensions.read_text())
    a.out.mkdir(parents=True,exist_ok=True)
    with (a.out/"replay.lock").open("w") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        start=time.monotonic()
        fixed={}
        previous={}
        for ep in expected:
            path=a.out/ep/"result.json"
            if path.is_file():
                previous[ep]=json.loads(path.read_text())
        while True:
            # A processing exception remains eligible for automatic recovery
            # until the input pipeline has finished its attempt on every source.
            feed=json.loads((a.root/"pipeline_status.json").read_text()) if (a.root/"pipeline_status.json").is_file() else {}
            for index,ep in enumerate(expected):
                hit=verified_action(a.root,ep)
                if hit is None:
                    if feed.get("complete") and ep in feed.get("action_errors",{}):
                        fixed[ep]=dict(episode=ep,success=False,error=feed["action_errors"][ep])
                    continue
                folder,geometry=hit
                actions=folder/"actions_marker_ours.npz"
                action_hash=sha(actions)
                geometry_hash=sha(geometry)
                if (ep in fixed and fixed[ep].get("source_actions_sha256")==action_hash
                        and fixed[ep].get("reset_geometry_sha256")==geometry_hash):
                    continue
                if ep in previous and previous[ep].get("source_actions_sha256")==action_hash and previous[ep].get("reset_geometry_sha256")==geometry_hash:
                    fixed[ep]=previous[ep]
                    continue
                tile=a.out/ep
                tile.mkdir(exist_ok=True)
                record=json.loads(geometry.read_text())
                env=None
                try:
                    build_scene(a.fixture,tile,record,dimensions)
                    env=BlockScene(tile)
                    sequence=read(actions)
                    trial,row=replay(env,index,sequence)
                    np.savez_compressed(tile/"trace.npz", qpos=trial.pose_trace, commands=trial.actions,
                                        source_action_timestamps_ns=sequence["head_image_timestamp_ns"],
                                        source_action_frames=sequence["frame_index"])
                    row["scene_xml_sha256"]=sha(tile/"scene.xml")
                except (ValueError, KeyError) as error:
                    row=dict(success=False,error=str(error))
                finally:
                    if env is not None:
                        env.close()
                row.update(episode=ep,source_actions_sha256=action_hash,reset_geometry_sha256=geometry_hash)
                write(tile/"result.json",row)
                fixed[ep]=row
                print(json.dumps(dict(episode=ep, success=row["success"], error=row.get("error"),
                                      lifted=row.get("lifted"), max_lift_mm=row.get("max_lift_mm"))),flush=True)
            result=summary(a.out,expected,fixed)
            if result["complete"]:
                eligible=[r for r in result["results"] if "error" not in r]
                samples=[]
                for pool in (eligible, [r for r in eligible if r["success"]], [r for r in eligible if not r["success"]],
                             [r for r in eligible if r.get("stacked_start")]):
                    if pool and pool[0]["episode"] not in samples:
                        samples.append(pool[0]["episode"])
                for ep in samples:
                    tile=a.out/ep
                    replay_frames=np.load(tile/"trace.npz")["qpos"]
                    outcome="success" if fixed[ep]["success"] else "failed"
                    video(tile,tile/"preview.mp4",replay_frames,f"Recorded 1118  {ep.split('_')[2]}  {outcome}")
                write(a.out/"preview_manifest.json",dict(episodes=samples, files=[str(a.out/ep/"preview.mp4") for ep in samples]))
                print(f"Replay complete: {result['successes']}/{result['expected']} ({result['replayed']} replayed)",flush=True)
                return
            if time.monotonic()-start>a.timeout:
                raise TimeoutError("Replay wait exceeded configured run time")
            time.sleep(10)


if __name__=="__main__":
    main()
