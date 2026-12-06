"""Paths and frozen inputs for the paired H20 benchmark."""
from pathlib import Path
import json
from hashlib import file_digest
import os

CODE=Path(__file__).resolve().parent
DATA=Path('/opt/ego2multi/workspace/data/humanego')/CODE.name
OUT=Path('/opt/ego2multi/workspace/others/humanego')/CODE.name
ARMS=('xarm7','aloha2','panda','ur5e')
CONDITIONS=('fixed','moved','fixed_screen','fixed_black')
METHODS=('humanego','marker_single','ours')
OLD=Path('/opt/ego2multi/workspace/others/humanego/stack_drawer_new_demos_20261202')
PRIOR=OLD/'front_priority_conditions'
SCENE=Path('/opt/ego2multi/workspace/others/humanego/camera_marker_rgb_20261126/realsense_1057/scene')
CAL=Path('/opt/ego2multi/workspace/others/humanego/two_head_marker_ICT_20261125/eval_fix_calibration_20261125.json')
META=CODE.parent/'lemon_right_rgbd_benchmark_20261130/reference_metadata.json'
BANK_LEMON=OLD.parent/'ego_49_1_20261202/lemon_placements.json'
RULE='per_object_front_rgbd_else_side_rgbd_v1'
def read(path):
    return json.loads(Path(path).read_text())
def write(path,data):
    path=Path(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_name(path.name+'.partial.'+str(os.getpid()))
    tmp.write_text(json.dumps(data,indent=2,allow_nan=False)+'\n')
    tmp.replace(path)
def sha(path):
    with Path(path).open('rb') as stream:
        return file_digest(stream,'sha256').hexdigest()
def base(task,setting):
    return DATA/task/setting
def arm_token(ict,mask,robot):
    ict[6]=0
    ict[6,0]=5
    ict[6,1+(0 if robot=='free_gripper' else ARMS.index(robot))]=1
    ict[6,19]=-1
    mask[6]=True
def proof(task,setting,manifest):
    return dict(task=task,training_setting=setting,pose_source=RULE,training_manifest_sha256=sha(manifest))
