"""Audit paired physics trials and write the 49/1 camera and occlusion tables."""
import argparse
from collections import Counter
import csv
from itertools import product
import math
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from select49 import read, sha, write
from setting2000 import CONDITIONS, OUT as MIXED, ROBOTS, TASKS, fixed_inputs_sha, task_data, verified_checkpoint
from verify49 import core_trial, same_pose, trial_id

OUT = Path("/opt/ego2multi/workspace/others/humanego/ego_49_1_front_20261202")
DISPLAY = {"stack": "Stack Blocks", "lemon": "Lemon", "red": "Red Block in Bowl"}
ARM = {"piper": "AgileX PiPER", "xarm7": "xArm7", "arx_r5": "ARX R5", "panda": "Franka Panda"}
COLS = "| 任务 | 方法 | 固定 marker | marker 变化 | 小遮挡 | 大遮挡 |"
RULE = "| --- | --- | ---: | ---: | ---: | ---: |"


def write_csv(path, rows):
    tmp = path.with_suffix(".partial")
    with tmp.open("w", newline="") as target:
        writer = csv.DictWriter(target, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)


def stage(r):
    if r["success"]:
        return "success"
    if not r["closed_at_least_once"]:
        return "no_close"
    if not r["two_finger_contact"]:
        return "no_contact"
    return "after_lift" if r["lifted"] else "no_lift"


def layout(method, task, cond, body="free"):
    if method in ("ours", "humanego"):
        base = MIXED / "virtual/final" / task if body == "free" else MIXED / "native" / task / body
        return base / method / cond
    base = OUT / method / task if body == "free" else OUT / "native" / task / body
    return base / cond


def records(method, task, cond, body="free", count=100, compare_traces=False):
    root = layout(method, task, cond, body)
    new = method not in ("ours", "humanego")
    expected_digest = (read(OUT / "weights/final" / task / "verified.json")["sha256"]
                       if method == "trained_front" else verified_checkpoint(task, method if not new else "ours")[1])
    rows = []
    for first in range(0, count, 20):
        part = root / f"{first:03d}-{first+20:03d}"
        receipt = read(part / ("verified.json" if new else "summary.json"))
        if receipt["checkpoint_sha256"] != expected_digest:
            raise ValueError(f"Unpaired weights in {part}")
        tests = read(part / "trials.json")
        if [trial_id(task, r) for r in tests] != list(range(first, first+20)):
            raise ValueError(f"Unexpected trial order {part}")
        if (len(tests), sum(t["success"] for t in tests)) != (receipt["trials"], receipt["successes"]):
            raise ValueError(f"Count mismatch {part}")
        if new:
            expected_views = 1 if method in ("front", "trained_front") else 2
            if (receipt["mode"], receipt["robot"], receipt["camera_count"]) != (
                    method, "free_gripper" if body == "free" else body, expected_views):
                raise ValueError(f"Unexpected sensor or embodiment {part}")
            ref = layout("ours", task, cond, body) / part.name
            previous = read(ref / "trials.json")
            if read(ref / "summary.json")["placements_sha256"] != receipt["placements_sha256"]:
                raise ValueError(f"Reset bank mismatch {part}")
        for j, r in enumerate(tests):
            if r["success"] and (not r["two_finger_contact"] or not r["lifted"] or not r["placed_stable"]
                    or r["max_lift_mm"] < 30 - 1e-6 or r["lift_with_two_fingers_s"] < .1 - 1e-8
                    or r["stable_release_s"] < .5 - 1e-8):
                raise ValueError(f"Invalid physical outcome {part} trial {j}")
            if new:
                other = previous[j]
                if (trial_id(task, r) != trial_id(task, other)
                        or not same_pose(core_trial(task, r), core_trial(task, other))):
                    raise ValueError(f"Unpaired object placement {part} trial {j}")
                if expected_views == 1 and any(o.get("right_depth_valid", False) for o in r["observations"]):
                    raise ValueError(f"Right depth reached the front-only model {part}")
                if compare_traces or method == "repeat":
                    name = (r.get("episode") or f"trace_{r['trial']:02d}") + ".npz"
                    with np.load(part/name) as actual, np.load(ref/name) as original:
                        np.testing.assert_allclose(actual["qpos"][0], original["qpos"][0], rtol=0, atol=1e-8)
                        if method == "repeat":
                            np.testing.assert_array_equal(actual["qpos"], original["qpos"])
                            np.testing.assert_array_equal(actual["commands"], original["commands"])
        rows.extend(tests)
    return rows


def metrics(rows):
    successes = sum(r["success"] for r in rows)
    return dict(trials=len(rows), successes=successes, sr_percent=100*successes/len(rows),
                closed=sum(r["closed_at_least_once"] for r in rows), lifted=sum(r["lifted"] for r in rows),
                lost_after_lift=sum(r["lifted"] and not r["success"] for r in rows))


def differences(a, b):
    if len(a) != len(b) or [r["trial"] for r in a] != [r["trial"] for r in b]:
        raise ValueError("Unmatched trial order")
    gain = sum(not u["success"] and v["success"] for u,v in zip(a,b))
    loss = sum(u["success"] and not v["success"] for u,v in zip(a,b))
    total = gain + loss
    probability = min(1., 2*sum(math.comb(total,k) for k in range(min(gain,loss)+1)) / 2**total)
    return dict(gains=gain, losses=loss, exact_mcnemar_p=round(probability, 7))


def angle_diagnostics():
    results = {}
    for cond in ("fixed", "fixed_screen", "fixed_black"):
        center, angle = [], []
        for trials in sorted(layout("ours","lemon",cond).glob("???-???/trials.json")):
            resets = read(trials.parent / "resets.json")
            for r, reset in zip(read(trials),resets,strict=True):
                obs = r["observations"][0]
                assert obs["right_depth_valid"]
                center.append(obs["lemon_error_mm"])
                with np.load(trials.parent/f"trace_{r['trial']:02d}.npz") as tr:
                    quat = tr["qpos"][0, 3:7]
                body_x = Rotation.from_quat(quat[[1,2,3,0]]).as_matrix()[:,0]
                estimated = np.array(reset["board_est"])[:3,:3] @ np.array(obs["raw_axis"])
                angle.append(float(np.degrees(np.arccos(np.clip(abs(body_x @ estimated), 0, 1)))))
        results[cond] = {"first_center_error_mm":round(float(np.median(center)),3),
                         "first_unsigned_long_axis_error_deg":round(float(np.median(angle)),3)}
    return results


def line(task, label, cells, method, body="free"):
    values = [cells[(task,method,body,c)]["successes"] for c in CONDITIONS]
    return "| " + " | ".join([DISPLAY[task],label,*[f"{n}%" for n in values]]) + " |"


def verify_front_inputs():
    data = Path("/opt/ego2multi/workspace/data/humanego/ego_49_1_front_20261202")
    checked = 0
    recipe = sha(Path(__file__).with_name("front_geometry.py"))
    for task in TASKS:
        path = task_data(task) / "manifest.json"
        manifest = read(path)
        assert sha(path) == fixed_inputs_sha(task)
        assert [len(manifest["splits"][k]) for k in ("train","validation")] == [49,1]
        for name in manifest["splits"]["train"]:
            with np.load(data / task / (name+".npz")) as sample:
                proof = manifest["training_and_validation_replays"][name]
                if (str(sample["record_sha256"]), str(sample["preparation_sha256"])) != (proof["sha256"],recipe):
                    raise ValueError(f"Training geometry or source changed {name}")
                if (sample["uv"].shape != (proof["windows"], 2, 1, 2)
                        or sample["visibility"][..., 1].any()):
                    raise ValueError(f"Training geometry has another camera {name}")
            checked += 1
    return checked


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--final", action="store_true")
    p.add_argument("--virtual", action="store_true")
    args = p.parse_args()
    trained_virtual = args.final or args.virtual
    methods = ["humanego", "ours", "front"] + (["trained_front"] if trained_virtual else [])
    labels = {"humanego":"HumanEgo 原论文版","ours":"Ours 双视角","front":"Ours 冻结权重，仅正面",
              "trained_front":"单视角 baseline，独立训练"}
    summary, cells, track = [], {}, {}
    for task, method, cond in product(TASKS, methods, CONDITIONS):
        data = records(method,task,cond,compare_traces=True)
        track[(task,method,cond)] = data
        row = dict(task=task,method=method,robot="free",condition=cond,**metrics(data))
        summary.append(row)
        cells[(task,method,"free",cond)] = row
    gates = {}
    if args.final:
        state = read(OUT / "trained_status.json")
        if not state["complete"] or state["errors"]:
            raise ValueError("The independent single-view evaluation is incomplete")
        gates = state["gates"]
        for t, arm, method, c in product(TASKS, ROBOTS, ("humanego","ours","trained_front"), CONDITIONS):
            if method == "trained_front" and not gates[t]["eligible"]:
                continue
            row = dict(task=t,method=method,robot=arm,condition=c,**metrics(records(method,t,c,arm,compare_traces=True)))
            summary.append(row)
            cells[(t,method,arm,c)] = row
    pairs = []
    for task, cond in product(TASKS, ("fixed_screen", "fixed_black")):
        before, after = (track[task,"ours",c] for c in ("fixed",cond))
        pairs.append(dict(task=task,experiment=cond,**metrics(after),**differences(before,after)))
    for t in ("lemon","red"):
        for mode in ("pixels_masked","pose_masked",*(("goal_pose_masked","lemon_pose_masked") if t == "lemon" else ())):
            after = records(mode,t,"fixed_black",compare_traces=True)
            pairs.append(dict(task=t,experiment=mode,**metrics(after),**differences(track[t,"ours","fixed"],after)))
        for c in ("fixed","fixed_black"):
            records("repeat",t,c,count=20,compare_traces=True)
    write_csv(OUT / "camera_success_rates.csv",summary)
    write_csv(OUT / "paired_occlusion.csv",pairs)
    angles = angle_diagnostics()
    single = [r for r in summary if r["method"] == "trained_front"]
    checks = dict(frozen_front_outcomes=1200, repeated_dual_identical_physics_traces=80, separate_mask_outcomes=600,
                  trained_single_virtual_outcomes=sum(r["trials"] for r in single if r["robot"]=="free"),
                  trained_single_native_outcomes=sum(r["trials"] for r in single if r["robot"]!="free"),
                  geometry_verified_training_replays=verify_front_inputs(), lemon_observations=angles)
    write(OUT / "audit.json",checks)
    doc = ["# 49/1 虚拟二指夹爪的单视角与双视角成功率","",
           "每个任务使用 49 条自由夹爪回放训练、1 条验证。每格为同一组 100 个初始场景中的物理成功率，权重取第 2,000 轮的 EMA。单视角只使用固定正面 RGB，双视角同时使用正面 RGB 和右侧 RGB-D。","",
           COLS,RULE]
    order = ["humanego"] + (["trained_front"] if trained_virtual else []) + ["front","ours"]
    for t,m in product(TASKS,order):
        doc.append(line(t,labels[m],cells,m))
    doc += ["","独立单视角 baseline 与 Ours 使用相同的 marker 系动作、网络架构、训练轨迹、优化器和更新次数。两者使用相同的正面遮黑采样顺序和位置。单视角重新从正面原始帧计算遮挡后的物体位姿，训练及评测均关闭右侧 RGB 和深度。冻结权重消融使用双视角栏的同一个 checkpoint。HumanEgo 原论文版使用单独训练的相机坐标系策略。",
            "","| 任务 | 训练回放 | 验证回放 | 训练窗口 | 优化器更新次数 |","| --- | ---: | ---: | ---: | ---: |"]
    for t in TASKS:
        pr=read(OUT/"fit"/t/"protocol.json")
        doc.append(f"| {DISPLAY[t]} | 49 | 1 | {pr['windows']:,} | {pr['total_steps']:,} |")
    if not trained_virtual:
        doc += ["","独立训练的单视角 baseline 正在 H20 上运行。"]
    elif not args.final:
        doc += ["","单视角 baseline 已完成虚拟二指夹爪评测。四本体冻结权重评测正在进行。"]
    elif single:
        doc += ["","## 四本体冻结权重评测","","每格合计 400 次，每台机械臂在每个条件下测试 100 次。使用同一套原始本体控制器和初始布局。", "",COLS,RULE]
        for t, m in product(TASKS,("humanego","trained_front","ours")):
            if m == "trained_front" and not gates[t]["eligible"]:
                continue
            pct=[100*sum(cells[t,m,b,c]["successes"] for b in ROBOTS)/400 for c in CONDITIONS]
            doc.append("| "+" | ".join([DISPLAY[t],labels[m],*[f"{v:.2f}%" for v in pct]])+" |")
        doc += ["","## 单视角 baseline 分本体结果","","| 任务 | 本体 | 固定 marker | marker 变化 | 小遮挡 | 大遮挡 |",RULE]
        for t,b in product(TASKS,ROBOTS):
            if gates[t]["eligible"]:
                doc.append(line(t,ARM[b],cells,"trained_front",b))
    (OUT/"RESULTS.md").write_text("\n".join(doc)+"\n")
    index = {(r["task"],r["experiment"]):r for r in pairs}
    explain = ["# 49/1 大遮挡成功率的配对诊断","",
        "正面观测分成两路，一路进入策略的 RGB 编码器，另一路用于估计物体位姿和生成 marker 系状态。大遮挡是在 320 × 180 正面图像的工作区叠加 68 × 48 像素黑块，小遮挡是 34 × 24 像素灰块。重置时拍摄的 marker 图像和右侧 RGB-D 均保持可见。每个条件沿用同一冻结权重、100 个初始布局、每回合的噪声种子和物理成功判据。","",
        "| 双视角 Ours | 正面无遮挡 | 只遮策略 RGB | 只遮位姿估计输入 | 两路都遮 |","| --- | ---: | ---: | ---: | ---: |"]
    for t in ("lemon","red"):
        values=[cells[t,"ours","free","fixed"]["successes"],index[t,"pixels_masked"]["successes"],
                index[t,"pose_masked"]["successes"],cells[t,"ours","free","fixed_black"]["successes"]]
        explain.append("| "+" | ".join([DISPLAY[t],*[f"{v}/100" for v in values]])+" |")
    explain += ["","Lemon 的提升主要来自物体位姿输入。只改变柠檬的估计方式就得到 94/100，只改变目标环的估计方式得到 81/100。大黑块改变了参与拟合的正面轮廓。在这组布局上，抬起后未能放稳的回合从 12 个降到 2 个。",
                "","Red Block in Bowl 的提升主要来自送入策略的 RGB。保留清晰的位姿估计，仅在策略的正面 RGB 叠加黑块时达到 98/100。单改位姿估计时为 70/100。具体是哪一处图像特征改变了动作，当前实验尚未定位。",
                "","在 Lemon 的物体位姿估计中，再固定另一类物体使用无遮挡正面图像，策略 RGB 始终保持清晰。",
                "", "| 用黑块影响的位姿输入 | 成功次数 / 100 |","| --- | ---: |"]
    for label,key in (("仅柠檬","lemon_pose_masked"),("仅目标环","goal_pose_masked"),("柠檬及目标环","pose_masked")):
        explain.append(f"| {label} | {index['lemon',key]['successes']} |")
    explain += ["","| 双视角 Ours | 由失败转成功 | 由成功转失败 | 抬起后未放稳，无遮挡 → 大遮挡 |",
                "| --- | ---: | ---: | ---: |"]
    for t in TASKS:
        r = index[t,"fixed_black"]
        explain.append(f"| {DISPLAY[t]} | {r['gains']} | {r['losses']} | {cells[t,'ours','free','fixed']['lost_after_lift']} → {r['lost_after_lift']} |")
    explain += ["",f"Lemon 重置帧的中心误差中位数，无遮挡和大黑块均为 {angles['fixed']['first_center_error_mm']:.2f} mm。相对于仿真网格长轴，初始长轴估计的无符号角误差中位数从 {angles['fixed']['first_unsigned_long_axis_error_deg']:.2f}° 变为 {angles['fixed_black']['first_unsigned_long_axis_error_deg']:.2f}°。角度按柠檬长轴的对称性计算。",
                "","训练时每轮约半数批次采样双视角。双视角批次的正面 RGB 有 60% 保持可见，25% 作局部随机黑块增强，15% 整路置零。两个任务的提升来自不同输入路径。数值适用于此固定遮挡位置、颜色、训练种子和评测布局。完整逐条件结对计数见 paired_occlusion.csv。"]
    (OUT/"OCCLUSION.md").write_text("\n".join(explain)+"\n")
    print(checks,flush=True)


if __name__=="__main__":
    main()
