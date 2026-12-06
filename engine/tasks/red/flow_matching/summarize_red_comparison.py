"""Publish a paired baseline/Ours SR table as the detached runs finish."""
import argparse
import csv
import json
import os
from pathlib import Path


CONDITIONS = ("fixed","moved","fixed_screen","fixed_black")


def load(path):
    return json.loads(path.read_text())


def atomic(path, text):
    temporary = path.with_name(f"{path.name}.{os.getpid()}.partial")
    temporary.write_text(text,encoding="utf-8")
    temporary.replace(path)


def results(root):
    rows = []
    matched = True
    for condition in CONDITIONS:
        summary = root/condition/"summary.json"
        if not summary.is_file():
            matched = False
            continue
        value = load(summary)
        trials = load(root/condition/"trials.json")
        placements = [(t["episode"],t["reset"]["red_initial_xyz_m"],t["reset"]["bowl_initial_xyz_m"]) for t in trials]
        if len(trials)!=value["trials"] or len(trials)!=5 or sum(t["success"] for t in trials)!=value["successes"]:
            raise ValueError(f"Closed-loop counts differ for {summary}")
        rows.append((condition,value,placements))
    return dict(items={head:(summary,placements) for head,summary,placements in rows},complete=matched)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,required=True)
    args = parser.parse_args()
    root = args.root
    human = results(root/"humanego_baseline"/"evaluation")
    ours = results(root/"scale_matched"/"evaluation"/"fix_right")
    labels = {"fixed":"固定 marker，无遮挡","moved":"重摆 marker，无遮挡",
              "fixed_screen":"前视小灰块","fixed_black":"前视大黑块"}
    progress = {}
    for name, evaluation in (("humanego",human),("ours",ours)):
        row = {condition:summary for condition,(summary,_) in evaluation["items"].items()}
        progress[name] = dict(complete=evaluation["complete"],scores=row)
    atomic(root/"comparison_status.json",json.dumps(progress,indent=2,allow_nan=False)+"\n")
    if not human["complete"] or not ours["complete"]:
        print("Paired metrics will be written when both evaluations finish.",flush=True)
        return
    summary = {}
    for condition in CONDITIONS:
        a,ap = human["items"][condition]
        b,bp = ours["items"][condition]
        if ap!=bp:
            raise ValueError(f"Independent policies used different reset placements for {condition}")
        summary[condition] = (a,b)
    with (root/f"comparison.{os.getpid()}.partial").open("w",newline="",encoding="utf-8") as stream:
        table = csv.writer(stream)
        table.writerow(("condition","baseline_successes","baseline_trials","ours_successes","ours_trials"))
        for condition,(a,b) in summary.items():
            table.writerow((condition,a["successes"],a["trials"],b["successes"],b["trials"]))
    (root/f"comparison.{os.getpid()}.partial").replace(root/"comparison.csv")
    header = "# 红块入碗闭环仿真\n\n原始动作物理回放成功 50/51。两种模型在相同的 5 个留出摆位上测试。\n\n"
    table = ["| 条件 | HumanEgo baseline | Ours 前视 RGB + 侧面 RGB-D |","|---|---:|---:|"]
    for condition,(a,b) in summary.items():
        table.append(f'| {labels[condition]} | {a["successes"]}/{a["trials"]} | {b["successes"]}/{b["trials"]} |')
    appendix = ("\n\nHumanEgo 使用 400 轮 Flow Matching，输入单路 RGB 和首帧相机系 ICT。"
                "Ours 使用 320 条训练和 64 条验证物理回放训练 48 轮，侧面深度通过物体几何进入 marker 系 ICT。"
                "所有评测使用红块双指夹爪仿真。\n")
    atomic(root/"COMPARISON.md",header+"\n".join(table)+appendix)
    print(f"Paired metrics written to {root/'comparison.csv'}",flush=True)


if __name__=="__main__":
    main()
