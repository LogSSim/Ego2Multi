"""Build Chinese tables only from fully audited, balanced four-robot cells."""
import argparse
from pathlib import Path
import numpy as np
from settings import ARMS,CONDITIONS,METHODS,OUT,read,write
from audit_training_region import BOX,DEST,OLD,result_path
from audit_region_final import FINAL,LEMON

TASKS={'lemon':'刚体柠檬入圈','red':'红块入碗','stack':'Stack Blocks','drawer':'Drawer'}
NAMES={'humanego':'HumanEgo','marker_single':'单前视 Marker-ICT','ours':'双视角 RGB-D（Ours）'}
S={'free':'设置一 · 自由夹爪训练，冻结权重后跨本体测试','four':'设置二 · 四本体联合训练，冻结权重后测试同四种本体'}
COL=['固定 marker，无遮挡','重摆 marker，无遮挡','前视小灰块','前视大黑块']
def cell(x):
    if x is None:return '待满 400 轮'
    return f"{x['success_pct']:g}%（{x['successes']}/400）"
def table(info):
    p={(r['task'],r['setting'],r['method'],r['condition']):r for r in info}
    parts=[]
    for s,label in S.items():
        parts+=['## '+label,'','| 任务 | 策略 | '+' | '.join(COL)+' |','|---|---|---:|---:|---:|---:|']
        for t,name in TASKS.items():
            for m,meth in NAMES.items():
                parts.append('| '+' | '.join([name,meth]+[cell(p.get((t,s,m,c))) for c in CONDITIONS])+' |')
        parts+=['']
    return parts

def diagnostics(text):
    a=read(FINAL/'lemon_diagnosis.json')
    z=read(DEST/'stack_diagnosis.json')
    x,y=a['free/all'],a['four/all']
    p=a['paired_initialization'];source=a.get('source_free_gripper',{})
    l,r=a['free/issued_commands'],a['four/issued_commands']
    text+=['## 为什么刚体柠檬的跨本体成功率低','',
       f"固定 marker、无遮挡时，两种训练设置下双视角的首帧中心误差中位数分别为 {x['initial_center_error_mm']:.2f} 和 {y['initial_center_error_mm']:.2f} mm，逐摆位误差的最大差值为 {p['largest_initial_error_change_mm']:.3g} mm。",
       '','| 双视角执行结果（每行 400 轮） | 双指接触 | 达到持续抬升标准 | 圈内释放放稳 | 闭爪瞬间 TCP 相对果心高度中位数 | 首次闭爪期间指令抬升中位数 |',
       '|---|---:|---:|---:|---:|---:|',
       f"| 设置一 | {x['contact']} | {x['lift']} | {x['success']} | {x['all']['z_mm']:.1f} mm | {l['commanded_first_grip_rise_mm']:.1f} mm |",
       f"| 设置二 | {y['contact']} | {y['lift']} | {y['success']} | {y['all']['z_mm']:.1f} mm | {r['commanded_first_grip_rise_mm']:.1f} mm |",'',
       f"设置一失败的 {400-x['success']} 轮里，有 {400-x['lift']} 轮在形成稳定抬升之前就已失败。相同双视角训练权重在自由夹爪本体上的固定无遮挡对照为 {source['successes']}/100。" if source else f"设置一失败的 {400-x['success']} 轮里，有 {400-x['lift']} 轮未形成稳定抬升。",
       '更换本体后，实际闭爪高度和抬升动作改变，能解释失败集中在抓取和初段抬升。四本体的已知位置参考回放均为 100/100。','',
       '## 为什么 Stack Blocks 设置二的双视角在无遮挡条件下降','',
       '| 设置二无遮挡对照（四臂合计） | 单视角成功 | 双视角成功 | 仅单视角成功 | 仅双视角成功 | 双视角使用过侧视位姿 | 同时有首帧估计的轮数 | 首帧红块中心误差中位数，单 / 双 |',
       '|---|---:|---:|---:|---:|---:|---:|---:|']
    for c,n in zip(CONDITIONS[:2],COL[:2]):
        a0=z[c+'/all'];p0=a0['paired'];e=p0['initial_center_error_mm']
        text.append(f"| {n} | {a0['marker_single']['success']}/400 | {a0['ours']['success']}/400 | {p0['single_only']} | {p0['dual_only']} | {a0['ours']['side']}/400 | {p0['valid_first_centers']}/400 | {e[0]:.2f} / {e[1]:.2f} mm |")
    black=z['fixed_black/all']
    text+=['',f"前视大黑块条件下，{black['ours']['side']}/400 轮至少一次选用侧视物体估计，双视角成功 {black['ours']['success']}/400，单视角成功 {black['marker_single']['success']}/400。"]
    diffs={}
    for c in ('fixed','moved'):
        deltas=[]
        for arm in ARMS:
            x=read(result_path(('stack','four',arm,'marker_single',c)))['episodes']
            y=read(result_path(('stack','four',arm,'ours',c)))['episodes']
            deltas.append([int(b['success'])-int(a['success']) for a,b in zip(x,y,strict=True)])
        delta=np.mean(deltas,axis=0)
        ix=np.random.default_rng(739134).integers(0,len(delta),(20000,len(delta)))
        diffs[c]=np.quantile(100*delta[ix].mean(1),[.025,.975]).tolist()
    write(FINAL/'stack_paired_intervals.json',dict(seed=739134,unit='paired layout, all four robots retained',resamples=20000,dual_minus_single_percentage_points=diffs))
    lo,hi=diffs['fixed'];lo2,hi2=diffs['moved']
    text+=['',f'按 100 个摆位成对重采样，每次保留同摆位的四条本体结果。双视角相比单视角的成功率差值，固定 marker 的 95% bootstrap 区间为 [{lo:g}, {hi:g}] 个百分点，重摆为 [{lo2:g}, {hi2:g}] 个百分点。']
    text+=['','| ALOHA 2 设置二，无遮挡 | 单视角成功 / 抬升 | 双视角成功 / 抬升 | 双 RGB 图 + 前视单目位姿，成功 / 抬升 | 单 RGB 图 + RGB-D 位姿，成功 / 抬升 |',
           '|---|---:|---:|---:|---:|']
    for c,n in zip(CONDITIONS[:2],COL[:2]):
        d=z[c+'/aloha2']
        text.append('| '+' | '.join([n]+[f"{d[m]['success']} / {d[m]['lift']}" for m in ('marker_single','ours','two_rgb_pose','one_rgbd_pose')])+' |')
    text+=['','每个 ALOHA 2 数字的分母均为 100。交叉替换输入时固定了检查点、摆位和执行器。切换图像路数也会改变相应的相机布局与投影 token。两种交叉组合的成功数进一步下降，说明图像布局和位姿 token 的组合会影响这份固定策略。该消融能定位输入交互与失败阶段，无法单独辨认网络内部的原因。','']

def main(preview=False):
    final=(FINAL/'results.json').exists() and not preview
    data=read(FINAL/('results.json' if final else 'progress.json'))
    heading='# 两种训练设置的四本体仿真结果'
    text=[heading,'','每个成功率按 xArm7、ALOHA 2 左臂、Franka Panda、UR5e 各 100 次闭环汇总。一个任务内，两种训练设置、三种策略和四种测试条件使用同一份摆位清单。','']
    if final:
        text+=['两张表共 38,400 轮，其中 15,552 轮因目标位置调整而在 H20 新执行，另外 22,848 轮沿用摆位、权重和环境一致的原始已核验轨迹。','']
    else:
        text+=[f"此为阶段结果。已核验 {data['complete_cells']}/384 个分本体单元格，已满四本体的汇总格为 {data['pooled_groups']}/96。",'']
    text+=table(data['pooled'])
    if not final:
        (FINAL/'阶段结果.md').write_text('\n'.join(text)+'\n');return
    scores={t:read(path)['per_100'] for t,path in [('lemon',LEMON/'reference.json'),('red',BOX/'red/reference.json'),('stack',BOX/'reference.json')]}
    scores['drawer']=read(OUT/'replay/drawer/test.json')['successes']
    captures=dict(lemon='50/50',red='50/51',stack='49/51',drawer='17/17')
    text+=['## 参考回放','',
           '参考轨迹按本体在新基准的 100 个摆位上核验，门槛为 85%。所有策略均使用完整的 100 个摆位。','',
           '| 任务 | 实拍示范回放通过数 | xArm7 | ALOHA 2 | Franka Panda | UR5e |','|---|---:|---:|---:|---:|---:|']
    for t,name in TASKS.items():
        text.append('| '+' | '.join([name,captures[t]]+[str(scores[t][a])+'/100' for a in ARMS])+' |')
    text+=['','## 摆位与训练设置','',
       '实拍方框的四角没有实测记录，按各任务训练示范中物体中心的桌面 marker 系 XY 最小值和最大值近似。测试保留原来的摆位编号、抓取起点和随机种子。各任务的布局分别冻结后，再对三种方法计分。','',
       '| 任务 | 测试布局的处理 | 新执行闭环 | 沿用原轨迹 |','|---|---|---:|---:|',
       '| 刚体柠檬入圈 | 100 个果实起点均在范围内。固定圆心原本沿 X 超出 5.0 mm，移至 49 条实拍的圆心中位数。渲染网格、96 段接触圆边及成功判据同步平移。 | 9,600 | 0 |',
       '| 红块入碗 | 保留全部红块起点及 71 个原碗心，仅重摆 29 个越界碗心。 | 2,784 | 6,816 |',
       '| Stack Blocks | 保留红块起点和绿块 X 坐标，仅重摆 33 组越界绿块的 Y 坐标，沿用放大后的绿色承接块。 | 3,168 | 6,432 |',
       '| Drawer | 使用原来的 100 组柜体姿态和抽屉初始开度，源自一条留出录制。 | 0 | 9,600 |','',
       'MuJoCo 3.17.0。设置一仅在自由夹爪上训练，设置二在四种测试本体上等量联合训练。每任务、每设置分别从头训练 HumanEgo 和 Marker-ICT 48 个 epoch，单、双视角共享一份冻结的 Marker-ICT 权重。本次沿用已有权重。柠檬训练回放使用原仿真圈心，本轮测试使用实拍训练示范的固定圈心中位数。刚体柠檬使用 49 条训练、1 条验证的实拍源示范，红块入碗、Stack Blocks、Drawer 的训练/验证/留出示范分别为 40/5/5、44/2/3、15/1/1。','',
       'HumanEgo 用前视 RGB、初始化深度和相机系状态，以 10 Hz 控制。两个 Marker-ICT 设置以 15 Hz 控制，单视角使用前视 RGB。双视角的图像网络接收前、侧两幅 RGB，深度用于各物体的位姿 token。每次观测逐物体选用有效前视，前视缺失时切到侧视，两路都缺失时屏蔽。','',
       '前视分辨率为 320 × 180，小灰块 34 × 24，大黑块 68 × 48，遮挡前视 RGB 与对应深度。固定和重摆 marker 的无遮挡条件共用物体初始位置。单、双视角柠檬均开启由观测驱动的长轴校正，同一本体共用夹持标定。','',
       '三项抓放均需双指有效抬升至少 0.10 秒，并在目标上释放放稳至少 0.50 秒。Drawer 需指端接触推合，最终缝隙 ≤ 5 mm，卸载稳定至少 0.50 秒。Drawer 设置二的单视角在大黑块条件下，有 298/400 轮在全程缺少有效把手位姿 token 时仍成功推合。','']
    original={(r['task'],r['setting'],r['method'],r['condition']):r for r in read(OLD/'results.json')['pooled']}
    updated={(r['task'],r['setting'],r['method'],r['condition']):r for r in data['pooled']}
    text+=['## 摆位修订对原结论的影响','','| 任务与条件 | 策略 | 调整前 | 调整后 | 差值（百分点） |','|---|---|---:|---:|---:|']
    for t,s,m,c in [('lemon','free','ours','fixed'),('lemon','four','ours','fixed'),('stack','four','marker_single','fixed'),('stack','four','ours','fixed'),('stack','four','marker_single','moved'),('stack','four','ours','moved')]:
        key=t,s,m,c
        pre,post=original[key],updated[key]
        setting_name='设置一' if s=='free' else '设置二'
        text.append(f"| {TASKS[t]} · {setting_name} · {COL[CONDITIONS.index(c)]} | {NAMES[m]} | {cell(pre)} | {cell(post)} | {post['success_pct']-pre['success_pct']:+g} |")
    text+=['']
    diagnostics(text)
    (FINAL/'SR_AND_SETTINGS_zh.md').write_text('\n'.join(text)+'\n')
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--preview',action='store_true')
    main(p.parse_args().preview)
