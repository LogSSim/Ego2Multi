"""Write the Chinese result and setting tables from audited, completed cells only."""
import csv,json
from pathlib import Path
from settings import *
TASKS={'lemon':'刚体柠檬入圈','red':'红块入碗','stack':'Stack Blocks','drawer':'Drawer'}
NAMES={'humanego':'HumanEgo','marker_single':'单视角 Marker-ICT','ours':'双视角 RGB-D（Ours）'}
CAP={'lemon':'50/50','red':'50/51','stack':'49/51','drawer':'17/17'}
LABELS={'free':'自由夹爪训练，冻结后跨本体测试','four':'四种机械臂联合训练，冻结后在相同四种本体上测试'}
def rate(v):
    if v is None:return '待满 400 轮'
    x=v['success_pct'];digits=f'{x:.2f}'.rstrip('0').rstrip('.')
    return f'{digits}%（{v["successes"]}/400）'
def main():
    data=read(OUT/'audit/results.json');table={(r['task'],r['setting'],r['method'],r['condition']):r for r in data['pooled']}
    complete=data['complete'];ts=read(OUT/'audit/training.json') if (OUT/'audit/training.json').exists() else []
    progress='全部 38,400 轮已核验' if complete else f'已核验 {data["verified_rollouts"]:,} / 38,400 轮'
    text=['# 四本体仿真成功率与实验设置','',f'仿真在 H20 上使用 MuJoCo 3.17.0，{progress}。每格按 xArm7、ALOHA 2（左臂）、Franka Panda 和 UR5e 各 100 轮汇总。',
          '同一任务的两种训练设置、三种策略、四种遮挡或 marker 条件都使用相同的 100 个初始摆位。每种设置的每个任务训练一份 HumanEgo 权重和一份 Marker-ICT 权重，均冻结后由四个测试本体共用。单视角与双视角使用同一份 Marker-ICT 权重，单视角行只给前视输入。','']
    text+=['自由夹爪跨本体的 Stack Blocks 沿用已核验的 4,800 轮。其余 33,600 轮在 H20 补测，Drawer 的自由夹爪设置沿用已训练的检查点并重新做四本体闭环。','']
    for setting,label in LABELS.items():
        text+=['## '+label,'','| 任务 | 策略 | 固定 marker，无遮挡 | 重摆 marker，无遮挡 | 前视小灰块 | 前视大黑块 |','|---|---|---:|---:|---:|---:|']
        for t,name in TASKS.items():
            for m,meth in NAMES.items():text.append('| '+' | '.join([name,meth]+[rate(table.get((t,setting,m,c))) for c in CONDITIONS])+' |')
        text+=['']
    text+=['## 机械回放门槛','','训练门槛为 85%。示范回放按原采集条数计数。本体可执行性另在各自的 100 个正式摆位上用参考轨迹核验。',
           '','| 任务 | 原示范通过 | xArm7 | ALOHA 2 | Franka Panda | UR5e |','|---|---:|---:|---:|---:|---:|']
    for t in TASKS:
        if t in ('lemon','red'):
            r=read(OUT/'replay'/('lemon' if t=='lemon' else 'red_calibrated')/'summary.json')['successes_of_100']
        elif t=='stack':r={k:v['successes'] for k,v in read(PRIOR/'stack_blocks/native_reference/summary.json')['by_robot'].items()}
        else:r=read(OUT/'replay/drawer/test.json')['successes']
        text.append('| '+' | '.join([TASKS[t],CAP[t]]+[str(r[k])+'/100' for k in ARMS])+' |')
    text+=['','红块入碗 ALOHA 2 原参考回放为 63/100。用训练布局选择参考轨迹，延长闭爪停留，并先短程抬升再搬运，原测试摆位复验为 95/100。所有策略保留全部 100 个测试摆位。',
           '','## 训练数据与预算','','两种方法家族分别从随机初始化训练 48 个 epoch。每个任务和训练设置内，HumanEgo 与 Marker-ICT 使用相同物理回放、同一批观测帧、相同 batch size 和优化步数。不同本体执行轨迹的长度会改变跨设置的窗口数与优化步数。',
           '','| 任务 | 训练本体 | 训练/验证回放 | 训练/验证窗口 | Batch size | 各策略更新步数 |','|---|---|---:|---:|---:|---:|']
    for t in TASKS:
        for s in LABELS:
            row=next((x for x in ts if x['task']==t and x['setting']==s),None)
            if row:
                text.append(f'| {TASKS[t]} | '+('自由夹爪' if s=='free' else '四本体联合')+f' | {row["replays"]["train"]}/{row["replays"]["validation"]} | {row["windows"]["train"]:,}/{row["windows"]["validation"]:,} | {row["batch"]} | {row["optimizer_steps"]:,} |')
    text+=['','刚体柠檬使用 49 条训练、1 条验证实拍示范。自由夹爪数据含原回放和物理验证的平面重摆，四本体使用同一批训练、验证目标位置和按本体校准的可执行轨迹。四本体路点只采用训练集夹爪姿态，384 条回放均通过物理验证。320 条训练回放中，314 条采用对应实拍的姿态，另外 6 条采用其他训练示范的姿态。测试初始 TCP 和关节角取自原基准固定复位，已在四本体、三种策略和全部 100 个摆位上逐一比对初始物理状态。红块入碗的 50 条合格示范按 40/5/5 划分。Stack Blocks 的 49 条合格示范按 44/2/3 划分。Drawer 的 17 条合格示范按 15/1/1 划分。后面三组数字依次为训练、验证、留出示范。320/64 与 60/4 表示仿真物理回放条数。四本体联合训练时，各本体在各自划分里等量出现。',
          '','## 观测与计分','','- HumanEgo 使用单前视 RGB、初始化时的前视深度物体估计、相机坐标系 ICT 和单手控制流程。原生本体通过各自的控制器执行动作。Drawer 在静止复位时取 10 帧前视深度的中值来初始化，之后近距闭爪时按夹爪运动传播把手位姿。',
          '- 单视角 Marker-ICT 只使用前视 RGB 与前视估计。Ours 的图像网络输入前、侧两幅三通道 RGB，深度参与物体位姿 token 的估计。每次观测对每个物体独立选择前视有效估计，前视缺失时使用侧视，双侧均缺失时屏蔽该物体。挡块同时遮住对应前视 RGB 与深度区域。不同任务使用各自可观测的位姿分量，积木使用中心，柠檬另包含长轴方向。',
          '- 在同一本体上，三种策略共用 TCP、指尖几何和夹持标定。控制频率沿用各策略原流程。HumanEgo 为 10 Hz，两个 Marker-ICT 条件均为 15 Hz。三项抓放最多执行 14 秒，Marker-ICT 每 8 个动作重估。Drawer 最多 12 秒，每 5 个动作重估。',
          '- 小灰块为 34 × 24 像素，大黑块为 68 × 48 像素，定义在 320 × 180 前视图像上。重摆 marker 改变桌面标记的位置与朝向。物体保持对应的测试摆位。',
          '- 刚体柠檬要求双指抬起后在圈内释放放稳，单、双视角都开启由观测驱动的长轴校正。红块入碗要求双指有效抬升后在碗内释放放稳。Stack Blocks 要求红块释放后稳定叠在绿色承接块上，各策略共用上一轮放大后的绿色承接块。三项抓放均核验持续抬升接触至少 0.10 秒及释放稳定至少 0.50 秒。',
          '- Drawer 要求指端接触并推合，最终缝隙不超过 5 mm，卸载稳定至少 0.50 秒。100 个摆位均来自同一条留出录制的重摆，各条件复用这些柜体初始位姿与开度。',
          '','单视角基线从前视 RGB 估计物体。双视角方法同时使用深度观测和侧视回退，两行的差值包含这两项改动。刚体柠檬的两份清单和红块自由夹爪的一份清单沿用了旧版的初始位置补全文字。实际双视角数据生成器在两路均缺失时屏蔽物体。有效规则与核验计数见 observation_protocol.json。','', '逐本体计数见同目录 per_body.csv，四本体合并计数见 pooled.csv。训练检查点摘要、随机初始化的训练预算及各本体训练回放数见 training.json，逐格摆位和轨迹的核验摘要见 results.json。']
    single_black=table.get(('drawer','four','marker_single','fixed_black'))
    if single_black:
        raw=[r for arm in ARMS for r in read(OUT/'evaluation/drawer/four'/arm/'marker_single/fixed_black/000-100/trials.json')]
        missing=[r for r in raw if r.get('visible') and not any(pair[1] for pair in r['visible'])]
        assert len(raw)==single_black['trials'] and sum(r['success'] for r in raw)==single_black['successes']
        text+=['','四本体训练的 Drawer 单视角基线在前视大黑块条件下，'+str(len(raw))+' 轮中有 '+str(len(missing))+
               ' 轮全程没有有效的把手位姿 token。其中 '+str(sum(r['success'] for r in missing))+' 轮成功推合。']
    if not complete:text.insert(2,'当前为阶段表，待满 400 轮的单元格保留至四个本体均核验完成。\n')
    (OUT/'audit/SR_AND_SETTINGS_zh.md').write_text('\n'.join(text)+'\n')
if __name__=='__main__':main()
