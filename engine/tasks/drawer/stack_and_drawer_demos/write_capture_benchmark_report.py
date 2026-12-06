"""Publish the Chinese comparison after both H20 experiment drivers have exited."""
import argparse
import csv
import fcntl
import hashlib
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from prepare_new_capture_batch import read, write


TASKS = {"stack_blocks": "Stack Blocks", "drawer": "Drawer"}
METHODS = ("HumanEgo", "单前视 Marker", "双视角 RGB-D")
STACK_CONDITIONS = {"fixed": "固定 Marker，无遮挡", "moved": "重摆 Marker，无遮挡",
                    "fixed_screen": "前视小灰块", "fixed_black": "前视大黑块"}
ROBOTS = {"xarm7": "xArm7", "aloha2": "ALOHA 2", "panda": "Franka Panda", "ur5e": "UR5e"}


def wait_for_driver(root):
    status = root / "status.json"
    exit_file = root / "driver.exit"
    while True:
        stage = read(status)["stage"]
        if stage == "failed":
            raise RuntimeError(f"{root.name} failed: {read(status)}")
        if exit_file.is_file():
            if stage == "complete" and exit_file.read_text().strip() == "0":
                return
            raise RuntimeError(f"{root.name} exited with {exit_file.read_text().strip()} at {stage}")
        pid = int((root / "driver.pid").read_text())
        try:
            argv = Path(f"/proc/{pid}/cmdline").read_bytes().split(b"\0")
        except FileNotFoundError:
            if exit_file.exists() or int((root / "driver.pid").read_text()) != pid:
                continue
            raise RuntimeError(f"The driver for {root.name} exited without recording its status")
        if os.fsencode(root) not in argv and os.fsencode(root / "experiment.json") not in argv:
            if exit_file.exists():
                continue
            raise ValueError(f"Unexpected experiment driver for {root.name}")
        time.sleep(10)


def score(wins, total):
    pct = f"{100 * wins / total:.2f}".rstrip("0").rstrip(".")
    return f"{wins}/{total}（{pct}%）"


def row(*items):
    return "| " + " | ".join(map(str, items)) + " |"


def render(data):
    stack, drawer = data["stack_blocks"], data["drawer"]
    result = ["# Stack Blocks 与 Drawer 仿真结果", "", "## 示范回放", "",
              row("任务", "录制批次", "原始动作直放", "几何校准后回放"), "| --- | --- | ---: | ---: |"]
    for task, title in TASKS.items():
        r = data[task]["replay"]
        for group, direct, calibrated, total in [
                ("旧批", r["prior_direct"], r["prior_qualified"], r["prior_trials"]),
                ("新增", r["original"], r["qualified"], r["trials"]),
                ("合计", r["original"] + r["prior_direct"], r["combined_successes"], r["combined_trials"])]:
            result.append(row(title, group, score(direct, total), score(calibrated, total)))
    rates = {d["replay"]["threshold_pct"] for d in data.values()}
    if len(rates) != 1:
        raise ValueError("The two experiments used different replay thresholds")
    result.extend(["", f"训练门槛为完整录制清单的 {rates.pop()}%。回放失败的录制计入分母。"
                   "Stack Blocks 按实测摆位校准抓取或释放路径，保留原始旋转、开合和时间戳。"
                   "Drawer 按实测把手、滑轨与推入时序重定向。",
                   "", "## 策略闭环成功率", "", row("任务与条件", *METHODS), "| --- | ---: | ---: | ---: |"])
    for task, methods, conditions in [
            ("stack_blocks", ("humanego", "single_fix", "ours"), STACK_CONDITIONS),
            ("drawer", ("humanego", "single", "dual"), {"clear": "无遮挡", "occluded": "前视遮挡"})]:
        cells = {(c["method"], c["condition"]): score(c["successes"], c["trials"]) for c in data[task]["cells"]}
        for key, label in conditions.items():
            result.append(row(f"{TASKS[task]} · {label}", *(cells[m, key] for m in methods)))
    shape = " × ".join(f"{x * 1000:.1f}" for x in stack["green_block_size_m"])
    result.extend(["", f"Stack Blocks 的绿色承接块长宽各增加 2 mm，尺寸为 {shape} mm。"
                   "四种本体各在原来的 100 组摆位上评估，每格汇总 400 轮，第二路使用固定右侧 RGB-D。"
                   "Drawer 使用原来的 100 组摆位和虚拟双指夹爪，第二路为固定在复位姿态的 HEAD RGB-D。",
                   "", "## Stack Blocks 分本体结果", "", row("本体", "策略", *STACK_CONDITIONS.values()),
                   "| --- | --- | ---: | ---: | ---: | ---: |"])
    group = {(c["robot"], c["method"], c["condition"]): score(c["successes"], c["trials"])
             for c in stack["by_body"]}
    for robot, title in ROBOTS.items():
        for method, label in zip(("humanego", "single_fix", "ours"), METHODS, strict=True):
            result.append(row(title, label, *(group[robot, method, k] for k in STACK_CONDITIONS)))
    result.extend(["", "## 训练设置", "", row("任务", "进入训练的独立示范数", "训练窗口", "验证窗口", "轮数", "每模型梯度更新数"),
                   "| --- | ---: | ---: | ---: | ---: | ---: |"])
    for task, title in TASKS.items():
        item = data[task]
        t = item["training"]
        demos = sum(r["role"] == "train" and r["calibrated"] for r in item["episodes"])
        result.append(row(title, demos, t["train_windows"], t["validation_windows"], t["epochs"], t["gradient_updates"]))
    result.extend(["", "HumanEgo 与 Marker 均从随机初始化训练，使用相同的回放、窗口、数据划分和更新次数。"
                   "同一任务的两个 Marker 视角共用权重。两项 H20 实验退出码均为 0。", ""])
    return "\n".join(result)


def publish_text(path, contents):
    temp = path.with_suffix(path.suffix + ".partial")
    temp.write_text(contents, encoding="utf-8")
    temp.replace(path)


def publish(root):
    audit = Path(__file__).with_name("verify_capture_benchmark.py")
    result = json.loads(subprocess.check_output([sys.executable, str(audit), str(root)], text=True))
    write(root / "combined_verified.json", result)
    publish_text(root / "RESULTS_zh.md", render(result))
    stream = io.StringIO()
    writer = csv.writer(stream)
    writer.writerow(["批次", "Ego 录制 ID", "原始划分", "原始动作直接回放", "路径校准后回放", "校准后失败阶段"])
    for episode in result["stack_blocks"]["episodes"]:
        writer.writerow(["旧批" if episode["previous"] else "新增", episode["episode"], episode["role"],
                         "成功" if episode["direct"] else "失败", "成功" if episode["calibrated"] else "失败",
                         episode["failure"] or ""])
    publish_text(root / "stack_blocks_replay_inventory.csv", stream.getvalue())
    files = ("combined_verified.json", "RESULTS_zh.md", "stack_blocks_replay_inventory.csv")
    return {name: hashlib.sha256((root / name).read_bytes()).hexdigest() for name in files}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--after-drivers", action="store_true")
    args = parser.parse_args()
    root = args.root.resolve(strict=True)
    state = root / "combined_report_status.json"
    with (root / "combined_report.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            if args.after_drivers:
                write(state, dict(stage="waiting_for_experiment_exit", pid=os.getpid()))
                for task in TASKS:
                    wait_for_driver(root / task)
            write(state, dict(stage="verifying", pid=os.getpid()))
            files = publish(root)
            write(state, dict(stage="complete", sha256=files))
            print(root / "RESULTS_zh.md", flush=True)
        except Exception as error:
            write(state, dict(stage="failed", error=str(error)))
            raise


if __name__ == "__main__":
    main()
