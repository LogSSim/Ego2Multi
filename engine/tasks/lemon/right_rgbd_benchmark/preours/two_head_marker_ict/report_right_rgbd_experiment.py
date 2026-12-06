"""Summarize the matched right RGB-D native-arm evaluation."""
import argparse
import csv
from itertools import product
import json
from pathlib import Path

from run_right_rgbd_experiment import read, sha, write


ARMS = ("xarm7", "aloha2", "panda", "ur5e")
CONDITIONS = ("fixed", "moved", "fixed_screen", "fixed_black")
LABELS = {"humanego": "HumanEgo 柠檬复现（相机系）", "single_axis": "原 checkpoint 单前视 RGB",
          "dual_axis": "原 checkpoint 双视角 RGB", "new_single": "新 checkpoint 单前视 RGB",
          "right_rgbd": "新 checkpoint 双视角，右侧 RGB-D", "depth_disabled": "新 checkpoint 双视角，关闭右侧深度"}
METRICS = ("trials", "successes", "lifted", "contacts", "first_pose", "table", "calibrated", "safe_success")
HEADER = ("| 策略 | 固定 marker，无遮挡 | 重摆 marker，无遮挡 | 前视小灰块 | 前视大黑块 |\n"
          "|---|---:|---:|---:|---:|")


def csv_read(path):
    with path.open(newline="") as source:
        return list(csv.DictReader(source))


def csv_write(path, records):
    with path.open("w", newline="") as destination:
        writer = csv.DictWriter(destination, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)


def group(rows):
    totals = {key: sum(row[key] for row in rows) for key in METRICS}
    return dict(**totals, success_rate_pct=100*totals["successes"]/totals["trials"])


def read_evaluation(run, previous):
    execution = read(run/"execution.json")
    if len(execution["cells"]) != 72 or execution["errors"] or any(row["returncode"] for row in execution["cells"]):
        raise ValueError("Expected 72 successful native-arm evaluation processes")
    old = {(row["robot"],row["material"],row["method"],row["condition"],int(row["trial"])):row
           for row in csv_read(previous/"trials.csv")}
    rows, cells, pairs, depth = [], [], [], []
    for cell in execution["cells"]:
        robot, material, mode, condition = (cell[key] for key in ("robot", "material", "mode", "condition"))
        directory = Path(cell["out"])
        trials = read(directory/"trials.json")
        if [t["trial"] for t in trials] != list(range(100)):
            raise ValueError(f"Incomplete test placements in {directory}")
        observations = [obs for trial in trials for obs in trial["observations"]]
        if mode == "right_rgbd":
            depth.append(dict(robot=robot, material=material, method=mode, condition=condition,
                              observations=len(observations), depth_valid=sum(obs["right_depth_valid"] for obs in observations)))
        identity = dict(robot=robot, material=material, method=mode, condition=condition)
        outcomes = []
        for t in trials:
            x, y = t["initial_xy_m"]
            reference = old[robot, material, "single_axis" if mode=="new_single" else "dual_axis", condition, t["trial"]]
            if (x, y) != (float(reference["x_m"]), float(reference["y_m"])):
                raise ValueError(f"Changed test placement in {directory}")
            out = dict(**identity, trial=t["trial"], x_m=x, y_m=y, success=t["success"], lifted=t["lifted"],
                       table=t["gripper_table_contact"], calibrated=t["calibrated"], two_finger=t["two_finger_contact"],
                       max_lift_mm=t["max_lift_mm"], first_pose=bool(t["observations"] and t["observations"][0]["lemon_valid"]),
                       depth_valid=sum(obs.get("right_depth_valid", False) for obs in t["observations"]), observations=len(t["observations"]))
            rows.append(out)
            outcomes.append(out)
        cells.append(dict(**identity, trials=len(outcomes), successes=sum(t["success"] for t in outcomes),
                          lifted=sum(t["lifted"] for t in outcomes), contacts=sum(t["two_finger"] for t in outcomes),
                          first_pose=sum(t["first_pose"] for t in outcomes), table=sum(t["table"] for t in outcomes),
                          calibrated=sum(t["calibrated"] for t in outcomes), safe_success=sum(t["success"] and not t["table"] for t in outcomes)))
    new = {(row["robot"],row["material"],row["method"],row["condition"],row["trial"]):row["success"] for row in rows}
    for arm, material, condition in product(ARMS, ("soft", "rigid"), CONDITIONS):
        baselines = ["dual_axis","new_single"]
        if condition == "fixed_black":
            baselines.append("depth_disabled")
        for baseline in baselines:
            cleaned = [new[arm,material,"right_rgbd",condition,t] for t in range(100)]
            reference = [old[arm,material,baseline,condition,t]["success"]=="True" if baseline=="dual_axis"
                         else new[arm,material,baseline,condition,t] for t in range(100)]
            pairs.append(dict(robot=arm, material=material, condition=condition, baseline=baseline,
                              rgbd_only=sum(c and not r for c,r in zip(cleaned,reference)),
                              baseline_only=sum(r and not c for c,r in zip(cleaned,reference)),
                              both=sum(c and r for c,r in zip(cleaned,reference)),
                              neither=sum(not c and not r for c,r in zip(cleaned,reference))))
    assert len(rows)==7200 and len(cells)==72
    return rows, cells, pairs, depth


def table(material, rows):
    lines = [HEADER]
    for method, label in LABELS.items():
        values = []
        for condition in CONDITIONS:
            record = rows.get((material,method,condition))
            values.append(f"{record['successes']}/{record['trials']}（{record['success_rate_pct']:g}%）" if record else "—")
        lines.append("| " + " | ".join([label, *values]) + " |")
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("run", "previous", "dataset"):
        parser.add_argument("--"+arg, type=Path, required=True)
    args = parser.parse_args()
    rows, cells, pairs, depth = read_evaluation(args.run,args.previous)
    columns = ("robot", "material", "method", "condition")
    base = [{**{key: r[key] for key in columns}, **{key:int(r[key]) for key in METRICS}}
            for r in csv_read(args.previous/"per_body_success_rates.csv")]
    aggregate = {}
    for material, method, condition in product(("soft","rigid"), LABELS, CONDITIONS):
        subset = [r for r in base+cells if (r["material"], r["method"], r["condition"]) == (material,method,condition)]
        if subset:
            aggregate[material,method,condition] = dict(material=material, method=method, condition=condition, **group(subset))
    coverage = read(args.dataset/"depth_coverage.json")
    manifest = read(args.dataset/"manifest.json")
    training = read(args.run/"training"/"status.json")
    checkpoint = args.run/"training"/"policy.pt"
    assert training["state"]=="complete" and training["sha256"]==sha(checkpoint)
    audit = dict(checkpoint_sha256=training["sha256"], train_episodes=len(manifest["splits"]["train"]),
                 validation_episodes=len(manifest["splits"]["validation"]), train_windows=training["train_windows"],
                 validation_windows=training["validation_windows"], steps=training["steps"], epochs=training["epoch"],
                 evaluation_trials=len(rows), evaluation_cells=len(cells), test_placements_match=True,
                 rendered_depth_windows=sum(r["right_depth_windows"] for r in coverage), rendered_windows=sum(r["windows"] for r in coverage),
                 closed_loop_depth_observations=sum(r["observations"] for r in depth),
                 closed_loop_valid_depth=sum(r["depth_valid"] for r in depth))
    csv_write(args.run/"aggregate_success_rates.csv", list(aggregate.values()))
    csv_write(args.run/"per_body_success_rates.csv", [{**row, "success_rate_pct":100*row["successes"]/row["trials"]} for row in base+cells])
    csv_write(args.run/"new_trials.csv", rows)
    csv_write(args.run/"paired_comparison.csv", pairs)
    csv_write(args.run/"depth_coverage.csv", depth)
    write(args.run/"audit.json", audit)
    intro=("# Lemon 右侧 RGB-D 跨本体对比\n\n"
           "H20 从随机权重训练 48 轮。复用同一批 320 条训练和 64 条验证物理回放。右侧对齐深度给柠檬位姿提供 XYZ，轮廓拟合给长轴。"
           "双视角训练批次采用 60% 原画面、25% 前视随机黑块、15% 前视整路置零。"
           "大黑块关闭深度对照使用同一个新 checkpoint。\n\n"
           "HumanEgo 柠檬复现使用本项目 49 条演示训练的 `head_obj_ICT`，测试使用单前视相机光学系和项目的 MuJoCo 适配。\n\n"
           "xArm7、ALOHA 2、Franka Panda 和 UR5e 均使用原生控制、校准夹爪和同一批 100 个测试摆位。每个表格单元汇总 400 轮。"
           "成功要求双指抬升至少 30 mm 并持续 0.10 秒，随后放入目标圈并放稳 0.50 秒。\n")
    report = "\n\n".join([intro, "## 软柠檬", table("soft",aggregate), "## 刚体柠檬", table("rigid",aggregate),
        "[逐本体汇总](per_body_success_rates.csv) · [同摆位比较](paired_comparison.csv) · [逐轮数据](new_trials.csv) · [深度覆盖](depth_coverage.csv)",
        "[新 checkpoint](training/policy.pt) · [训练配置](training/config.json) · [验证指标](training/validation.json) · [执行记录](execution.json) · [核验](audit.json)"])+"\n"
    (args.run/"RESULTS.md").write_text(report,encoding="utf-8")
    print(report,flush=True)
    print(json.dumps(audit),flush=True)


if __name__ == "__main__":
    main()
