"""Export the nested 49/100 replay comparison with exact denominators."""
import argparse
import csv
import json
from pathlib import Path

TASKS = {"stack": "Stack Blocks", "lemon": "Lemon", "red": "Red Block in Bowl"}
ROBOTS = {"piper": "AgileX PiPER", "xarm7": "xArm7", "arx_r5": "ARX R5", "panda": "Franka Panda"}
CONDITIONS = {"fixed": "无障碍", "moved": "移动 marker", "fixed_screen": "小遮挡", "fixed_black": "大遮挡"}


def read(path, default=None):
    return json.loads(path.read_text()) if path.is_file() else default


def table(stream, headers, rows):
    print("| " + " | ".join(headers) + " |", file=stream)
    print("| " + " | ".join(["---"] * len(headers)) + " |", file=stream)
    for row in rows:
        print("| " + " | ".join(map(str, row)) + " |", file=stream)
    print(file=stream)


def snapshot(output, data):
    path = output / "early_native_rates.csv"
    early = []
    if path.is_file():
        with path.open() as stream:
            early = list(csv.DictReader(stream))
    return dict(evaluation=read(output / "evaluation_status.json", {}),
                training={task: read(output / "fit" / task / "status.json", {}) for task in TASKS},
                early_native=early,
                data={task: read(data / task / "data_receipt.json", {}) for task in TASKS})


def render(state, stream):
    evaluation = state["evaluation"]
    rows = {(r["phase"], r["task"], r["robot"], r["condition"]): r for r in evaluation.get("cells", [])}

    def counts(phase, task, robot="free_gripper", condition="fixed"):
        cell = rows.get((phase, task, robot, condition))
        if cell is None:
            return "—"
        return f'{cell["previous_success"]}/{cell["trials"]} → {cell["success"]}/{cell["trials"]}'

    print("# Ours 从 49 条扩到 100 条回放\n", file=stream)
    if not evaluation.get("complete"):
        print("进行中的评测。分母表示已完成次数。\n", file=stream)
    print("每格为同一测试起点的 49 条训练结果 → 100 条训练结果。原验证回放保留 1 条。\n", file=stream)
    print("## 无障碍自由夹爪\n", file=stream)
    table(stream, ["任务", "旧版步数", "原 49 条最终步数", "2,000 轮"],
          ([title, *(counts(phase, task) for phase in ("aligned", "matched", "final"))]
           for task, title in TASKS.items()))
    print("## 自由夹爪干扰组\n", file=stream)
    table(stream, ["训练预算", "任务", *list(CONDITIONS.values())[1:]], (
        [label, title, *(counts(phase, task, condition=condition) for condition in list(CONDITIONS)[1:])]
        for phase, label in (("matched", "同更新步数"), ("final", "2,000 轮")) for task, title in TASKS.items()))
    print("## 四本体仿真\n", file=stream)
    early = {(int(r["sample"]), r["task"], r["robot"]): r for r in state.get("early_native", [])}

    def early_counts(task, robot):
        values = [early.get((sample, task, robot)) for sample in (49, 100)]
        if not all(values):
            return "—"
        return " → ".join(f'{r["successes"]}/{r["trials"]}' for r in values)

    table(stream, ["任务", "本体", "旧版步数，无障碍", "原 49 条最终步数，无障碍", *CONDITIONS.values()], (
        [title, name, early_counts(task, robot), counts("matched", task, robot),
         *(counts("final", task, robot, condition) for condition in CONDITIONS)]
        for task, title in TASKS.items() for robot, name in ROBOTS.items()))
    print("## 训练进度\n", file=stream)
    table(stream, ["任务", "训练回放", "原始训练演示", "已训练轮数", "已更新步数"], (
        [title, state["data"][task].get("train_replays", "—"), state["data"][task].get("training_captures", "—"),
         state["training"][task].get("epoch", "—"), state["training"][task].get("steps", "—")]
        for task, title in TASKS.items()))
    if evaluation.get("errors") or evaluation.get("blocked"):
        print("有评测分片或训练检查点需要排查，详情见状态记录。", file=stream)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--output-root", type=Path)
    inputs.add_argument("--status", type=Path)
    parser.add_argument("--data", type=Path)
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    state = read(args.status) if args.status else snapshot(args.output_root, args.data)
    if args.report:
        with args.report.open("w") as file:
            render(state, file)
    else:
        print(json.dumps(state, ensure_ascii=False))
