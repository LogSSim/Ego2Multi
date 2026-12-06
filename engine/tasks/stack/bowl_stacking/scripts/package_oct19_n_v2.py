#!/usr/bin/env python3
"""Package the same three reviewed replay episodes with n_v2 flange targets."""
from pathlib import Path
from datetime import datetime, timezone
import json
import shutil
import zipfile

from prepare_oct19_robot_trajectories import sha, write_json
from package_oct19_replay_3 import EPISODES

ROOT = Path(__file__).resolve().parents[1]
BATCH = ROOT/'our_data/20261019'


def main():
    source = BATCH/'n_v2'
    qa = json.loads((source/'independent_qa.json').read_text())
    assert qa['status']=='passed'
    target = source/'replay_release/n_v2'
    target.mkdir(parents=True,exist_ok=False)
    (target/'calibration').mkdir()
    shutil.copy2(source/'calibration/extrinsics_zed.yaml',target/'calibration/extrinsics_zed.yaml')
    for path in [source/'processing_report.json',source/'independent_qa.json',ROOT/'scripts/extract_oct19_n_v2.py',Path(__file__)]:
        shutil.copy2(path,target/path.name)
    rows = []
    for number,episode in enumerate(EPISODES,1):
        directory = f'trajectory_{number:02d}_{episode}'
        output = target/directory
        output.mkdir()
        robot = source/'robot_trajectories'/episode
        camera = source/'camera_trajectories'/episode
        for suffix in ('.npz','.csv','.json','_summary.json','_xarm_mm_rad.csv'):
            shutil.copy2(robot/('robot_n_v2_smoothed'+suffix),output)
        for suffix in ('.npz','.csv','.json'):
            shutil.copy2(camera/('wilor_n_v2_smoothed'+suffix),output)
        summary = json.loads((robot/'robot_n_v2_smoothed_summary.json').read_text())
        rows.append(dict(number=number,episode=episode,directory=directory,frames=summary['frames'],
            valid_frames=summary['valid_frames'],switch_frames=[e['frame_index'] for e in summary['events']],
            source_pose_frames=[e['source_frame_index'] for e in summary['events']],
            max_flange_step_mm=summary['max_flange_step_mm'],max_flange_rotation_step_deg=summary['max_flange_rotation_step_deg']))
    loader = '''#!/usr/bin/env python3
"""Read n_v2 trajectory data only. No hardware imports or commands."""
from pathlib import Path
import hashlib,json
import numpy as np
ROOT=Path(__file__).resolve().parent
def load_trajectory(number=1):
    m=json.loads((ROOT/'manifest.json').read_text())
    if type(number) is not int or not 1<=number<=3:raise ValueError('number must be 1..3')
    entry=m['trajectories'][number-1]
    p=ROOT/entry['directory']/'robot_n_v2_smoothed.npz'
    if hashlib.sha256(p.read_bytes()).hexdigest()!=m['files'][str(p.relative_to(ROOT))]['sha256']:raise ValueError('hash changed')
    with np.load(p,allow_pickle=False) as z:d={k:z[k].copy() for k in z.files}
    assert d['valid'].all() and np.isfinite(d['T_base_flange']).all() and np.isin(d['grasp_state'],[0,1]).all()
    return d
if __name__=='__main__':
    for i in (1,2,3):
        d=load_trajectory(i)
        print(json.dumps(dict(number=i,frames=len(d['time_s']),next_pose_frames=int(d['pose_replaced_with_next_frame'].sum()),
            xyz_unit='m',rpy_unit='rad',target='robot base / link_eef flange')))
'''
    (target/'read_trajectories.py').write_text(loader)
    readme = '''# n_v2 · 同样3段replay轨迹

远程目录 `/home/operator/Ego/Process_Ego/n_v2`。与之前20261019_replay_3的3段、顺序和全部329帧相同。
本版仅切换帧换成下一帧位姿：0→1取下一闭合帧，1→0取下一打开帧。下一帧仍保留，二者位姿相同；其余帧/夹爪/时间戳与旧V6完全一致。
例如第25帧闭合：旧V6用第24帧XYZ和旋转，本版用第26帧XYZ和旋转，夹爪信号仍在第25帧切换。
这里只代表二值信号后的下一采集帧，未检测物理手指完全闭合；取下一帧可把变化提前，不保证更平滑。

每个trajectory_0*目录含 robot_n_v2_smoothed.npz/csv/json 和相机系 wilor_n_v2_smoothed.npz/csv/json。
机器人NPZ主字段 T_base_flange[N,4,4] / position_base_m / rotation_base_matrix / time_s / grasp_state。
XYZ米，RPY弧度，四元数xyzw。action_base_xyz_rpy_closure是XYZ米+展开RPY弧度+二值closure。
robot_n_v2_smoothed_xarm_mm_rad.csv 的XYZ为毫米、RPY仍为弧度，需is_radian=True；CSV含列名和帧号时间/有效掩码，不要把整行当6维位姿。
RPY为固定轴XYZ：R=Rz(yaw)Ry(pitch)Rx(roll)，不是轴角；展开角可超出±π，不能截断或逐分量跨界插值。
夹爪0开1关；SDK850开0关。当前信号未随位姿来源帧后移。

只读加载：`python read_trajectories.py`，或 `from read_trajectories import load_trajectory; d=load_trajectory(1)`。
源和输出SHA见manifest.json及SHA256SUMS.txt。

已经是robot base下xArm7 link_eef法兰目标，已含新外参和当前开合状态的工具补偿，不能再次叠加相机外参或夹爪长度。
控制器TCP/world offset须与法兰目标参考相符。本包不是IK关节路径或旧catalog格式；旧run_version_replay.sh --version v6依然读旧数据，不能直接加载本包。
下游replay应消费本包法兰目标并从当次关节反馈规划。本次没有改旧工具或发送机械臂运动。
新ZED19518649外参仍仅1个独立验证姿态（insufficient_independent_poses），工具来自URDF几何；尚无IK/碰撞/真机验证。

本地完整19段raw/smoothed在our_data/20261019/n_v2；独立核验结果随包保存。

| 编号 | 帧数 | n_v2最大相邻位移mm | 最大转角° |
| --- | ---: | ---: | ---: |
'''
    for row in rows:readme+=f"| {row['number']} | {row['frames']} | {row['max_flange_step_mm']:.3f} | {row['max_flange_rotation_step_deg']:.3f} |\n"
    (target/'README.md').write_text(readme)
    files={p.relative_to(target).as_posix():dict(sha256=sha(p),bytes=p.stat().st_size) for p in sorted(target.rglob('*')) if p.is_file()}
    write_json(target/'manifest.json',dict(schema_version=1,kind='n_v2_next_post_switch_base_flange',
        created_utc=datetime.now(timezone.utc).isoformat(),remote_directory='/home/operator/Ego/Process_Ego/n_v2',
        trajectory_count=3,frames=329,hand='left',translation_unit='m',angle_unit='rad',
        coordinate_frame='robot_base',target_reference='xArm7 link_eef flange',grasp='0=open,1=closed',
        switch_policy='both directions take next valid same-state pose; all other frames unchanged',
        planned_joint_paths=False,old_replay_schema_compatible=False,trajectories=rows,files=files))
    files=sorted(p for p in target.rglob('*') if p.is_file())
    (target/'SHA256SUMS.txt').write_text(''.join(f'{sha(p)}  {p.relative_to(target).as_posix()}\n' for p in files))
    archive=target.with_suffix('.zip')
    with zipfile.ZipFile(archive,'x',compression=zipfile.ZIP_DEFLATED) as z:
        for p in sorted(target.rglob('*')):
            if p.is_file():z.write(p,'n_v2/'+p.relative_to(target).as_posix())
        assert z.testzip() is None
    print(json.dumps(dict(archive=str(archive),root_name='n_v2',frames=329,files=len(files)+1)))


if __name__=='__main__':main()
