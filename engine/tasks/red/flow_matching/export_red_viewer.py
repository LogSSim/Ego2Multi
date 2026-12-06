"""Extend the verified recorded point-cloud viewer to the 30 new captures."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
from pathlib import Path

from export_replay_clouds import export_episode
from new_skill_1118_remote_runtime import write


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "old-viewer", "new-replay", "out", "template"):
        parser.add_argument("--"+name, type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    replay = json.loads((args.new_replay/"summary.json").read_text())
    if not replay["complete"] or replay["replayed"]!=30:
        raise ValueError("The new capture replay inventory is incomplete")
    previous = json.loads((args.old_viewer/"validation.json").read_text())["episodes_data"]
    if len(previous)!=21:
        raise ValueError("The previous 21-capture viewer inventory is incomplete")
    source = args.old_viewer/"pointcloud"/"head"
    output = args.out/"pointcloud"/"head"
    output.mkdir(parents=True,exist_ok=True)
    for row in previous:
        name = row["episode"]
        path = output/name
        if not path.exists():
            path.symlink_to(source/name,target_is_directory=True)
    extended = []
    with ProcessPoolExecutor(4) as pool:
        pending = []
        for result in replay["results"]:
            result_path = output/result["episode"]/"validation.json"
            if result_path.is_file():
                receipt = json.loads(result_path.read_text())
                if receipt["source_action_sha"]==result["source_actions_sha256"]:
                    extended.append(receipt)
                    continue
            pending.append(pool.submit(export_episode,args.root,args.out,args.template,result))
        for future in as_completed(pending):
            extended.append(future.result())
    reports = sorted(previous+extended,key=lambda x:x["episode"])
    if len(reports)!=51 or len({r["episode"] for r in reports})!=51:
        raise ValueError("Expected 51 distinct viewer captures")
    tasks = {r["episode"]+"_head":dict(episode=r["episode"],camera="head",
             viewer=f'pointcloud/head/{r["episode"]}/viewer.html',status="complete") for r in reports}
    write(args.out/"pointcloud_status.json",dict(status="complete",tasks=tasks))
    write(args.out/"validation.json",dict(status="verified",episodes=len(reports),
          frames=sum(r["frames"] for r in reports),skeleton_frames=sum(r["skeleton_frames"] for r in reports),
          points=sum(r["point_count"] for r in reports),episodes_data=reports))
    link = f'pointcloud/head/{extended[0]["episode"]}/viewer.html'
    (args.out/"index.html").write_text("<!doctype html><html lang='zh-CN'><meta charset='utf-8'>"
        "<title>红块入碗 · 51 条实测点云</title>"
        f"<meta http-equiv='refresh' content='0; URL={link}'><a href='{link}'>打开点云回放</a></html>")


if __name__=="__main__":
    main()
