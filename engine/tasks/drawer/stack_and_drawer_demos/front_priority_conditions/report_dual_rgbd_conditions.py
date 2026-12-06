"""Publish the paired H20 Drawer and Stack Blocks results as each task passes its audit."""
import argparse
from collections import Counter
import json
from pathlib import Path
import time


LABELS = {"fixed":"固定 marker，无遮挡", "moved":"重摆 marker，无遮挡",
          "fixed_screen":"前视小灰块", "fixed_black":"前视大黑块",
          "ego_oblique":"前视绕柜体 120°", "ego_rear":"前视绕柜体 180°", "drawer_reversed":"实际柜体旋转 180°"}
STANDARD = list(LABELS)[:4]
REAR = list(LABELS)[4:]
METHODS = ("HumanEgo", "单前视 ICT（RGB）", "Ours（两路 RGB-D 估计位姿）")
ROBOTS = {"xarm7":"xArm7", "aloha2":"ALOHA 2", "panda":"Franka Panda", "ur5e":"UR5e"}
_verified = {}


def read(path):
    return json.loads(path.read_text()) if path.is_file() else {}


def save(path, text):
    temp = path.with_suffix(".partial")
    temp.write_text(text)
    temp.replace(path)


def table(cells, columns, methods):
    index = {(c["method"],c["condition"]):c for c in cells}
    lines = ["| 策略 | " + " | ".join(LABELS[c] for c in columns)+" |",
             "| --- | " + " | ".join("---:" for _ in columns)+" |"]
    for name, method in zip(METHODS,methods,strict=True):
        values = []
        for c in columns:
            if (method,c) in index:
                row = index[method,c]
                wins,total = row["successes"],row["trials"]
                pct = f"{100*wins/total:.2f}".rstrip("0").rstrip(".")
                values.append(f"{wins}/{total}（{pct}%）")
            else:
                values.append("待核验")
        lines.append("| " + " | ".join([name,*values])+" |")
    return lines


def audit_sources(choice, valid, objects):
    front,side = valid
    expected = {key:"front" if a else "side" if b else "missing"
                for key,a,b in zip(objects,front,side,strict=True)}
    if expected != choice:
        raise ValueError(f"Unexpected camera choice {choice}, expected {expected}")


def finished_cells(drawer, stack, priority):
    drows,srows=[],[]
    protocol=read(drawer/"evaluation_protocol.json")
    if protocol:
        for folder in (drawer/"run/evaluation").glob("*/*"):
            method,condition=folder.parent.name,folder.name
            summaries=sorted(folder.glob("shard_*/summary.json"))
            if len(summaries)!=2:
                continue
            stamp=(str(folder),*(p.stat().st_mtime_ns for p in summaries))
            if stamp not in _verified:
                groups=[read(p) for p in summaries]
                assert {r["shard"] for r in groups}=={0,1}
                assert all(r["trials"]==50 and r["checkpoint_sha256"]==protocol["checkpoints"][method]
                           and r["placement_sha256"]==protocol["placements_sha256"] for r in groups)
                rows=[x for r in groups for x in r["results"]]
                assert len(rows)==len({x["name"] for x in rows})==100
                successes=0
                initial_sources=Counter()
                for x in rows:
                    passed=(x["first_finger_contact_s"] is not None and x["q_at_contact_mm"]-x["final_mm"]>=x["initial_mm"]-9-1e-8
                            and x["final_mm"]<=5 and x["final_unloaded_closed_seconds"]>=.5-1e-8)
                    assert passed==x["success"]
                    successes+=passed
                    if priority and method=="dual":
                        choices=x.get("pose_sources",[])
                        assert len(choices)==len(x["visible"])
                        for choice,valid in zip(choices,x.get("rgbd_view_visibility",[]),strict=True):
                            audit_sources(choice,valid,("cabinet","knob"))
                        initial_sources[choices[0]["knob"] if choices else "missing"]+=1
                assert successes==sum(r["successes"] for r in groups)
                _verified[stamp]=dict(method=method,condition=condition,trials=100,successes=successes,
                                      initial_sources=dict(initial_sources))
            drows.append(_verified[stamp])
    spec=read(stack/"native_evaluation/suite_config.json")
    if not spec:
        return drows,srows
    weights=read(stack/"run/evaluation/comparison.json").get("weights_sha256",{})
    for path in (stack/"native_evaluation/evaluation").glob("*/*/*/summary.json"):
        robot,method,condition=path.parent.relative_to(stack/"native_evaluation/evaluation").parts
        stamp=(str(path),path.stat().st_mtime_ns)
        if stamp not in _verified:
            cell=read(path)
            rows=read(path.parent/"trials.json")
            assert cell["trials"]==len(rows)==len({r["episode"] for r in rows})==100
            assert cell["placements_sha256"]==spec["placements_sha256"] and cell["checkpoint_sha256"]==weights[method]
            assert cell["successes"]==sum(r["success"] for r in rows)
            initial_sources=Counter()
            if method=="ours":
                assert cell["front_depth"] and cell["right_depth"]
                assert all("front_depth_valid" in obs for r in rows for obs in r["observations"])
                if priority:
                    for r in rows:
                        obs=r["observations"]
                        for sample in obs:
                            visible=sample["view_valid"]
                            audit_sources(sample["pose_sources"],(visible["front"],visible["side"]),("green","red"))
                        initial_sources[obs[0]["pose_sources"]["red"] if obs else "missing"]+=1
            _verified[stamp]=dict(robot=robot,method=method,condition=condition,trials=100,successes=cell["successes"],
                                  initial_sources=dict(initial_sources))
        srows.append(_verified[stamp])
    return drows,srows


def publish(root):
    drawer, stack = root/"drawer", root/"stack_blocks"
    priority=read(root/"protocol.json").get("pose_selection")=="front_first"
    trials_path = drawer/"run/evaluation/trials.json"
    drawer_audit = read(drawer/"run/verified_results.json") if trials_path.is_file() else {}
    stack_audit = read(stack/"native_evaluation/audit.json")
    gates = read(drawer/"layout_replay/summary.json").get("conditions",{})
    errors = read(drawer/"layout_replay/perception_errors.json").get("conditions",{})
    previous = root.parent
    demo = {t:read(previous/t/"run/replay/summary.json") for t in ("drawer","stack_blocks")}
    native_reference=read(stack/"native_reference/summary.json")
    drawer_progress = len(list((drawer/"run/evaluation").glob("*/*/shard_*/summary.json")))
    stack_progress = read(stack/"native_evaluation/suite_status.json")
    partial, bodies=finished_cells(drawer,stack,priority)
    stack_source_rows=[r for r in bodies if r["method"]=="ours" and r["initial_sources"]]
    cells = drawer_audit.get("cells",partial)
    if stack_audit:
        bodies=stack_audit["by_body"]
    pooled=[]
    for method in ("humanego","single_fix","ours"):
        for c in STANDARD:
            matches=[x for x in bodies if x["method"]==method and x["condition"]==c]
            if {x["robot"] for x in matches}==set(ROBOTS):
                pooled.append(dict(method=method,condition=c,trials=400,successes=sum(x["successes"] for x in matches)))
    source_rule = ("每个物体优先使用前视 RGB-D 单独估计。前视缺少有效观测时才切到第二路，两路均无有效观测时屏蔽对应的物体 token。"
                   if priority else "两路估计都有效时等权融合，只有一路有效时使用该路。")
    contents = ["# Drawer 与 Stack Blocks 双 RGB-D 仿真", "",
                "两条基线为 HumanEgo 与单前视 ICT。Ours 的图像网络接收两路 RGB。"+source_rule,
                "", "## 示范回放", "", "| 任务 | 校准后的示范回放 | 训练门槛 |", "| --- | ---: | ---: |"]
    for key,label in (("drawer","Drawer"),("stack_blocks","Stack Blocks")):
        r=demo[key]
        if r:
            n=r.get("episodes",len(r.get("results",[])))
            wins=r.get("successes",sum(bool(x.get("success")) for x in r.get("results",[])))
            rate = f"{100 * wins / n:.2f}".rstrip("0").rstrip(".")
            contents.append(f"| {label} | {wins}/{n}（{rate}%） | 85% |")
    if native_reference:
        spec=read(stack/"native_evaluation/suite_config.json")
        assert native_reference["placements_sha256"]==spec["placements_sha256"]
        contents.extend(["", "Stack Blocks 在放大的绿色承接块和同一批摆位上，另用已知初始物体位置的参考控制器检查了机械臂能否完成抓取、放置和释放。",
                         "", "| 本体 | 参考控制器成功次数 |", "| --- | ---: |"])
        for key, name in ROBOTS.items():
            row=native_reference["by_robot"][key]
            contents.append(f"| {name} | {row['successes']}/{row['trials']} |")
    contents.extend(["", "## Drawer", "", "100 个摆位来自一段留出录制。仿真使用自由双指夹爪，成功要求接触并推合、缝隙不超过 5 mm、卸载稳定至少 0.5 秒。", "",
                     *table(cells,STANDARD,("humanego","single","dual")), "",
                     "### 自然遮挡", "", *table(cells,REAR,("humanego","single","dual")), "",
                     "前两项改变前视相机方位，第二路相机、柜体、初始夹爪和推合路径保持原位。第三项把柜体实际旋转 180°。三种策略使用相同场景。"])
    if gates:
        contents.extend(["", "| 场景 | 参考动作回放 | 把手中心在前视画面内 | 初始把手前视可见 | 初始把手仅第二路可见 |",
                         "| --- | ---: | ---: | ---: | ---: |"])
        for k,label in LABELS.items():
            g=gates[k]
            in_frame = str(g.get("knob_center_in_ego_frame","待核验"))
            contents.append(f"| {label} | {g['successes']}/{g['trials']} | {in_frame}/{g['trials']} | {g['knob_visible_ego']}/{g['trials']} | {g['knob_visible_only_second']}/{g['trials']} |")
        contents.extend(["", "把手可见性来自渲染几何像素计数，以至少 3 个像素为可见。固定图像遮挡块的中心取自训练摆位的把手位置中位数。小灰块为 34 × 24 像素，大黑块为 68 × 48 像素。重摆采用平移每轴 ±4 cm、偏航 ±12°。各策略共享摆位，Marker 策略通过摆好标记后、放入道具前的一帧前视 RGB 配准。"])
    if errors:
        selected_label="前视优先" if priority else "两路融合"
        contents.extend(["", "### 初始把手定位误差", "",
                         "表中为产生估计的摆位上，把手中心与仿真真值的三维距离中位数，括号内为产生估计的摆位数。仅在估计完成后读取真值计算误差。", "",
                         f"| 场景 | 单前视 RGB | 前视 RGB-D | 第二路 RGB-D | {selected_label} |",
                         "| --- | ---: | ---: | ---: | ---: |"])
        for k,label in LABELS.items():
            values=[]
            for key in ("front_rgb","front_rgbd","second_rgbd","selected" if priority else "fused"):
                e=errors[k][key]
                value=e["median_knob_mm"]
                values.append(f"{value:.1f} mm（{e['knob_estimates']}/{e['trials']}）" if value is not None else f"无估计（0/{e['trials']}）")
            contents.append("| "+" | ".join([label,*values])+" |")
    paired={}
    if drawer_audit:
        trials=read(trials_path)
        grouped={(r["method"],r["condition"],r["name"]):r for r in trials}
        contents.extend(["", "| 条件 | 两者都成功 | 仅 Ours 成功 | 仅单前视 ICT 成功 | 两者都失败 |",
                         "| --- | ---: | ---: | ---: | ---: |"])
        for k in LABELS:
            both=ours=single=neither=0
            for r in trials:
                if r["method"]!="dual" or r["condition"]!=k:
                    continue
                a,b=r["success"],grouped["single",k,r["name"]]["success"]
                both+=a and b
                ours+=a and not b
                single+=b and not a
                neither+=not (a or b)
            assert both+ours+single+neither==100
            paired[k]=dict(both=both,dual_only=ours,single_only=single,neither=neither)
            contents.append(f"| {LABELS[k]} | {both} | {ours} | {single} | {neither} |")
    contents.extend(["", "## Stack Blocks 跨本体", "", "每个本体、每个条件各 100 轮。合计每格 400 轮。绿色承接块使用上一次校准的放大尺寸。", "",
                     *table(pooled,STANDARD,("humanego","single_fix","ours"))])
    if bodies:
        for k,label in ROBOTS.items():
            body=[r for r in bodies if r["robot"]==k]
            contents.extend(["", "### "+label,"",*table(body,STANDARD,("humanego","single_fix","ours"))])
    if priority:
        contents.extend(["", "## 闭环开始时采用的位姿来源", "",
                         "Drawer 统计活动抽屉把手，Stack Blocks 统计红块，分别按摆位和本体计数。每个物体每次重估只选择一个来源。",
                         "", "| 任务 | 场景 | 前视 | 切到第二路 | 两路均缺失或无有效观测 |", "| --- | --- | ---: | ---: | ---: |"])
        for r in partial:
            if r["method"]=="dual":
                v=Counter(r["initial_sources"])
                contents.append(f"| Drawer | {LABELS[r['condition']]} | {v['front']} | {v['side']} | {v['missing']} |")
        for k in STANDARD:
            rows=[r for r in stack_source_rows if r["condition"]==k]
            if len(rows)==len(ROBOTS):
                v=sum((Counter(r["initial_sources"]) for r in rows),Counter())
                contents.append(f"| Stack Blocks | {LABELS[k]} | {v['front']} | {v['side']} | {v['missing']} |")
    contents.extend(["", "## 设置", "",
                     "Drawer 的 HumanEgo 仿真适配器在复位时用同一前视相机的 10 帧 RGB-D 初始化，近距闭爪时按夹爪运动传播把手位姿，绑定阈值为 0.16 m。双视角 ICT 每 5 个控制动作重估柜体、把手，并在桌面 Marker 系表达位姿。",
                     "", "Stack Blocks 的两路深度用于估计红块和绿色承接块的三维中心。方块沿用训练数据的对称朝向约定。",
                     "", "每个任务内，单前视 ICT 与 Ours 共用同一个从头训练的多布局 checkpoint。单前视使用 RGB 定位，双视角使用两路 RGB-D 定位，因此主表的差值包含相机数和深度两项变化。"])
    state=dict(drawer_trials_verified=drawer_audit.get("evaluations",0),stack_trials_verified=stack_audit.get("rollouts",0),
               drawer_shards=drawer_progress,stack_completed_cells=stack_progress.get("complete",0),
               stack_failed_cells=stack_progress.get("failed",0),drawer_cells=cells,drawer_paired=paired,
               drawer_replay=gates,drawer_reset_pose_errors=errors,stack_by_body=bodies,stack_pooled=pooled,
               pose_selection="front_first" if priority else "equal_weight",
               stack_native_reference=native_reference.get("by_robot",{}),
               drawer_source_choices={r["condition"]:r["initial_sources"] for r in partial if r["method"]=="dual"},
               stack_source_choices=stack_source_rows)
    if not drawer_audit or not stack_audit:
        contents.extend(["", f"已写出 Drawer 分片 {drawer_progress}/42，Stack Blocks 完整评测格 {state['stack_completed_cells']}/48。表中仅填写已完成并核对计数的整组 100 轮。最终结果还会校验物理轨迹和摆位。"])
    save(root/"RESULTS_zh.md","\n".join(contents)+"\n")
    save(root/"results.json",json.dumps(state,indent=2)+"\n")
    return bool(drawer_audit and stack_audit)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    parser.add_argument("--watch",action="store_true")
    args=parser.parse_args()
    while not publish(args.root) and args.watch:
        time.sleep(45)
