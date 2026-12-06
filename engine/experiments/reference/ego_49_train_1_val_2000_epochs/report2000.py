"""Read experiment receipts and write a count-based Markdown report."""
import argparse
import json
from pathlib import Path

TASKS = {"stack": "Stack Blocks", "lemon": "Lemon", "red": "Red Block in Bowl"}
METHODS = ("humanego", "ours")
ROBOTS = {"piper": "AgileX PiPER", "xarm7": "xArm7", "arx_r5": "ARX R5", "panda": "Franka Panda"}
CONDITIONS = {"fixed": "无障碍", "moved": "移动 marker", "fixed_screen": "小遮挡", "fixed_black": "大遮挡"}
PHASES = ("pilot", "aligned", "final")


def read(path, default=None):
    return json.loads(path.read_text()) if path.is_file() else default


def snapshot(run):
    results = read(run / "evaluation_status.json", {})
    fits = {}
    for task in TASKS:
        fits[task] = {}
        for method in METHODS:
            run_dir = run / "fit" / task / method
            exit_file = run / f"{task}_{method}_train.exit"
            fits[task][method] = dict(
                status=read(run_dir / "status.json", {}),
                protocol=read(run_dir / "protocol.json", {}),
                validation=read(run_dir / "validation.json"),
                exit=int(exit_file.read_text()) if exit_file.is_file() and exit_file.stat().st_size else None,
                checkpoints={phase: read(run / "weights" / phase / task / method / "verified.json")
                             for phase in ("aligned", "final")},
            )
    return dict(results=results, training=fits)


def render(data, stream):
    results = data["results"]
    rows = {(row["task"], row["phase"], row["robot"], row["method"], row["condition"]): row
            for row in results.get("cells", [])}

    def paired(task, phase, robot, condition):
        values = [rows.get((task, phase, robot, method, condition)) for method in METHODS]
        return " · ".join(f'{row["successes"]}/{row["trials"]}' if row else "—" for row in values)

    def table(headers, values):
        print("| " + " | ".join(headers) + " |", file=stream)
        print("| " + " | ".join("---" for _ in headers) + " |", file=stream)
        for row in values:
            print("| " + " | ".join(map(str, row)) + " |", file=stream)
        print(file=stream)

    print("# H20 跨本体实验 SR\n", file=stream)
    if not results.get("complete"):
        print("这是进行中的快照。分母为已完成次数，完整单元格为 100 次。\n", file=stream)
    print("每个条件下，单元格左侧为 HumanEgo baseline，右侧为双视角 Ours。数值为成功次数 / 评测次数。\n",
          file=stream)
    print("## 虚拟夹爪无障碍\n", file=stream)
    table(["任务", "48 轮", "旧高分版步数", "2,000 轮"], (
        [title, *(paired(task, phase, "free_gripper", "fixed") for phase in PHASES)]
        for task, title in TASKS.items()))
    print("## 2,000 轮虚拟夹爪干扰测试\n", file=stream)
    table(["任务", *list(CONDITIONS.values())[1:]], (
        [title, *(paired(task, "final", "free_gripper", condition) for condition in list(CONDITIONS)[1:])]
        for task, title in TASKS.items()))
    print("## 2,000 轮四本体测试\n", file=stream)
    gates = results.get("gate", {})
    for task, title in TASKS.items():
        if task not in gates:
            print(f"- {title} 正在等待无障碍虚拟夹爪评分。", file=stream)
            continue
        cell = gates[task]
        description = "进入四本体评测" if cell["eligible"] else "低于四本体评测门槛"
        scores = paired(task, "final", "free_gripper", "fixed")
        print(f"- {title} 虚拟夹爪无障碍 {scores}，{description}。", file=stream)
    print(file=stream)
    if any(cell["eligible"] for cell in gates.values()):
        table(["任务", "本体", *CONDITIONS.values()], (
            [title, name, *(paired(task, "final", robot, condition) for condition in CONDITIONS)]
            for task, title in TASKS.items() if gates.get(task, {}).get("eligible")
            for robot, name in ROBOTS.items()))
    print("## 训练状态\n", file=stream)

    def status(cell):
        entry = cell["status"]
        if not entry:
            return "—"
        return f'{entry["epoch"]:,} 轮 / {entry["steps"]:,} 步'

    train = data.get("training", {})
    table(["任务", "HumanEgo baseline", "双视角 Ours"], (
        [title, *(status(train[task][method]) for method in METHODS)]
        for task, title in TASKS.items()))
    print("数据划分、步数和过门槛规则见 [实验口径](SETTING.md)。", file=stream)
    if results.get("failed_shards") or results.get("unavailable_checkpoints"):
        print("\n有评测分片或检查点报错。具体记录见 [状态及权重校验](status.json)。", file=stream)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    paths = parser.add_mutually_exclusive_group(required=True)
    paths.add_argument("--run", type=Path)
    paths.add_argument("--status", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    data = snapshot(args.run) if args.run else read(args.status)
    if args.output:
        with args.output.open("w") as stream:
            render(data, stream)
    else:
        print(json.dumps(data, ensure_ascii=False))


if __name__ == "__main__":
    main()
