"""Combine paired native-arm CSVs and write the four-arm success-rate report."""
import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path


ARMS=dict(xarm7="xArm7",aloha2="ALOHA 2",panda="Franka Panda",ur5e="UR5e")
METHODS=dict(humanego="HumanEgo baseline",marker_single="单视角 Marker-ICT",ours="Ours 前视 RGB + 侧视 RGB-D")
CONDS=dict(fixed="固定 Marker，无遮挡",moved="重摆 Marker，无遮挡",
           fixed_screen="前视小灰块",fixed_black="前视大黑块")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--runs",type=Path,required=True)
    p.add_argument("--placements",type=Path,required=True)
    a=p.parse_args()
    seen=defaultdict(list)
    totals=defaultdict(int)
    trace_ids=[item["id"] for item in json.loads(a.placements.read_text())["placements"]]
    for arm in ARMS:
        folder=a.runs/arm
        with (folder/"comparison.csv").open(newline="") as stream:
            for row in csv.DictReader(stream):
                if int(row["total_trials"])!=100:
                    raise ValueError(f"Expected 100 closed-loop trials per native cell in {folder}")
                m,c=row["method"],row["condition"]
                seen[arm,m].append(row)
                totals[m,c]+=int(row["successful_trials"])
        with (folder/"trials.csv").open(newline="") as stream:
            indices=defaultdict(list)
            for row in csv.DictReader(stream):
                indices[row["method"],row["condition"]].append(row["trial_id"])
            if set(indices)!={(m,c) for m in METHODS for c in CONDS} or any(v!=trace_ids for v in indices.values()):
                raise ValueError(f"Native placement identifiers differ in {folder}")
    if len(seen)!=12 or any(len(values)!=4 for values in seen.values()):
        raise ValueError("Missing methods, conditions, or native arms")
    with (a.runs/"per_arm.csv").open("w",newline="") as output:
        fields=["robot",*seen["xarm7","humanego"][0].keys()]
        writer=csv.DictWriter(output,fieldnames=fields)
        writer.writeheader()
        for (arm,_),rows in seen.items():
            writer.writerows(dict(robot=arm,**row) for row in rows)
    with (a.runs/"comparison.csv").open("w",newline="") as out:
        writer=csv.writer(out)
        writer.writerow(["method","condition","successful_trials","total_trials","success_rate"])
        for m in METHODS:
            for c in CONDS:
                s=totals[m,c]
                writer.writerow([m,c,s,400,s/400])
    tab=["| 方法 | "+" | ".join(CONDS.values())+" |","|---|"+"---:|"*4]
    for m,title in METHODS.items():
        tab.append("| "+title+" | "+" | ".join(f"{totals[m,c]}/400" for c in CONDS)+" |")
    report=["# 红块入碗四臂跨本体仿真","",
            "xArm7、ALOHA 2、Franka Panda 和 UR5e 各使用同一批 100 个留出摆位。每格合计 400 轮。"
            "单视角 Marker-ICT 与 Ours 共用四臂物理回放联合训练的 48 轮权重。","",*tab,"",
            "## 逐臂结果","",
            "| 本体 | 方法 | "+" | ".join(CONDS.values())+" |","|---|---|"+"---:|"*4]
    for arm,name in ARMS.items():
        for m,title in METHODS.items():
            successes={r["condition"]:int(r["successful_trials"]) for r in seen[arm,m]}
            report.append(f"| {name} | {title} | "+" | ".join(f"{successes[c]}/100" for c in CONDS)+" |")
    (a.runs/"RESULTS.md").write_text("\n".join(report)+"\n",encoding="utf-8")
    print("Verified 4800 paired native-arm trials",flush=True)


if __name__=="__main__":
    main()
