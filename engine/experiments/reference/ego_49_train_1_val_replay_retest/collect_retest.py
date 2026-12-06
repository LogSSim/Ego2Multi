"""Collect native replay and matched closed-loop retest metrics."""
import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path
from statistics import median

TASKS = {"stack": "Stack Blocks", "lemon": "Lemon", "red": "Red Block in Bowl"}
ROBOTS = {"piper": "AgileX PiPER", "xarm7": "xArm7", "arx_r5": "ARX R5", "panda": "Franka Panda"}
CONDITIONS = {"fixed": "无障碍", "moved": "移动 marker", "fixed_screen": "小遮挡", "fixed_black": "大遮挡"}
VARIANTS = {"red_reset": "red", "red_mount": "red", "lemon_grasp": "lemon",
            "lemon_piper_grasp": "lemon", "lemon_xarm_lift": "lemon", "stack_remap": "stack"}


def read(path):
    return json.loads(path.read_text())


def replay_rows(parent):
    results = []
    for task in TASKS:
        for robot in ROBOTS:
            group = parent / "replay" / task / robot
            rows = [row for file in sorted(group.glob("[0-9][0-9][0-9].json")) for row in read(file)]
            if not rows:
                continue
            if [row["trial"] for row in rows] != list(range(100)):
                raise ValueError(f"Incomplete replay matrix in {group}")
            direct = [row["playback"] for row in rows if row["source_virtual_success"]]
            reference = [row["reference"] for row in rows]
            results.append(dict(task=task, robot=robot, reference_success=sum(r["success"] for r in reference),
                                reference_trials=len(reference), reference_lifted=sum(r["lifted"] for r in reference),
                                direct_success=sum(r["success"] for r in direct), direct_trials=len(direct),
                                direct_lifted=sum(r["lifted"] for r in direct),
                                reset_delta_mm=round(median(row["reset_position_delta_mm"] for row in rows), 3),
                                reset_delta_deg=round(median(row["reset_angle_delta_deg"] for row in rows), 3)))
    return results


def retest_rows(parent, original):
    totals = defaultdict(lambda: [0, 0, 0, 0])
    failed = []
    for variant, task in VARIANTS.items():
        for file in sorted((parent / variant).glob("*/*/*/[0-9][0-9][0-9]-[0-9][0-9][0-9].json")):
            robot, method, condition = file.parts[-4:-1]
            record = read(file)
            if record["exit"]:
                failed.append(str(file.relative_to(parent)))
                continue
            row = record["summary"]
            original_dir = original / "native" / task / robot / method / condition / file.stem
            control = read(original_dir / "summary.json")
            if (row["checkpoint_sha256"], row["placements_sha256"], row["trials"]) != (
                    control["checkpoint_sha256"], control["placements_sha256"], control["trials"]):
                raise ValueError(f"Unmatched checkpoint, placement bank or test count for {file}")
            original_trials = read(original_dir / "trials.json")
            new_trials = read(file.with_suffix("") / "trials.json")
            for a, b in zip(original_trials, new_trials, strict=True):
                keys = ["initial_xy_m", "settled_xyz_m"] if task == "lemon" else ["initial_xy_m"]
                if int(a["trial"]) != int(b["trial"]) or any(max(abs(u-v) for u,v in zip(a[k], b[k], strict=True)) > 1e-8 for k in keys):
                    raise ValueError(f"Unmatched rollout starts for {file}")
            count = totals[variant, task, robot, method, condition]
            count[0] += row["trials"]
            count[1] += row["successes"]
            count[2] += control["successes"]
            count[3] += row.get("lifted", 0)
    result = [dict(variant=v, task=t, robot=r, method=m, condition=c, trials=counts[0], success=counts[1],
                   original_success=counts[2], lifted=counts[3])
              for (v, t, r, m, c), counts in totals.items()]
    return result, failed


def table(stream, headings, rows):
    print("| " + " | ".join(headings) + " |", file=stream)
    print("| " + " | ".join(["---"] * len(headings)) + " |", file=stream)
    for row in rows:
        print("| " + " | ".join(map(str, row)) + " |", file=stream)
    print(file=stream)


def write_csv(path, rows):
    if rows:
        with path.open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


def run(parent, original):
    replay = replay_rows(parent)
    retests, errors = retest_rows(parent, original)
    virtual = {}
    for task in TASKS:
        folder = parent / "virtual_replay" / task
        rows = [row for file in sorted(folder.glob("[0-9][0-9][0-9].json")) for row in read(file)]
        if rows:
            virtual[task] = (sum(row["success"] for row in rows), len(rows))
    mount_rows = [row for file in sorted((parent / "red_mount_replay").glob("*.json")) for row in read(file)]
    mount_direct = [row["playback"] for row in mount_rows if row["playback"] is not None]
    write_csv(parent / "replay_rates.csv", replay)
    write_csv(parent / "adjusted_rates.csv", retests)
    write_csv(parent / "virtual_control_rates.csv",
              [dict(task=task, successes=s, trials=n) for task, (s, n) in virtual.items()])
    if mount_rows:
        write_csv(parent / "r5_adjusted_replay_rates.csv",
                  [dict(reference_success=sum(row["reference"]["success"] for row in mount_rows),
                        reference_trials=len(mount_rows), direct_success=sum(row["success"] for row in mount_direct),
                        direct_trials=len(mount_direct))])
    if errors:
        print("Recorded retest errors", *errors)
    with (parent / "RESULTS.md").open("w") as output:
        print("# 跨本体回放与调整复测\n", file=output)
        print("回放使用原来的本体场景。脚本回放覆盖 100 个无障碍测试起点，直接回放只使用当轮自由夹爪已经完成任务的动作轨迹。复测沿用冻结的 2,000 轮权重及同一组物体初始布局。\n", file=output)
        if virtual:
            print("虚拟夹爪已知位姿脚本回放 " + "、".join(
                f"{TASKS[task]} {s}/{n}" for task, (s, n) in virtual.items()) + "。\n", file=output)
        print("## 开环回放\n", file=output)
        table(output, ["任务", "本体", "脚本回放", "直接回放", "启动 TCP 位置差中位数"], (
            [TASKS[r["task"]], ROBOTS[r["robot"]], f'{r["reference_success"]}/{r["reference_trials"]}',
             f'{r["direct_success"]}/{r["direct_trials"]}', f'{r["reset_delta_mm"]:.1f} mm'] for r in replay))
        if mount_rows:
            script = sum(row["reference"]["success"] for row in mount_rows)
            direct = sum(row["success"] for row in mount_direct)
            print(f"Red 的 R5 改基座后，脚本回放 {script}/{len(mount_rows)}，直接回放 {direct}/{len(mount_direct)}。\n",
                  file=output)
        print("## 闭环复测\n", file=output)
        print("每格为同起点的原结果 → 调整后结果。分母表示已完成次数。\n", file=output)
        cells = {(r["variant"], r["robot"], r["method"], r["condition"]): r for r in retests}
        keys = sorted({key[:3] for key in cells})
        tab = []
        names = {"red_reset": "Red 对齐起手", "red_mount": "Red R5 更换基座",
                 "lemon_grasp": "Lemon 本体执行调整", "lemon_piper_grasp": "Lemon PiPER 起手和闭爪校准",
                 "lemon_xarm_lift": "Lemon xArm 夹稳后先抬升",
                 "stack_remap": "Stack 对准后松爪"}
        for variant, robot, method in keys:
            values = []
            for condition in CONDITIONS:
                entry = cells.get((variant, robot, method, condition))
                values.append("—" if entry is None else
                              f'{entry["original_success"]}/{entry["trials"]} → {entry["success"]}/{entry["trials"]}')
            label = names[variant]
            if variant == "lemon_grasp":
                label = "Lemon PiPER 起手对齐" if robot == "piper" else "Lemon xArm 对准和夹持确认"
            tab.append([label, ROBOTS[robot], "Ours" if method == "ours" else "HumanEgo", *values])
        table(output, ["调整", "本体", "方法", *CONDITIONS.values()], tab)
        if errors:
            print(f"仍有 {len(errors)} 个分片执行报错。", file=output)
    print("replay cells", len(replay), "closed-loop trials", sum(r["trials"] for r in retests), "errors", len(errors))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("parent", type=Path)
    parser.add_argument("original", type=Path)
    args = parser.parse_args()
    run(args.parent, args.original)
