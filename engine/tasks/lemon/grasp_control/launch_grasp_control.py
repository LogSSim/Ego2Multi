from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from itertools import product
import json
import os
from pathlib import Path
import subprocess
import sys

others = Path("/opt/ego2multi/workspace/others")
project = others / "humanego"
repo = Path("/opt/ego2multi/workspace/code/HumanEgo/repo")
code = Path(__file__).resolve().parent
previous_code = Path("/opt/ego2multi/workspace/code/HumanEgo/embodiment_contact_v2_20261130")
geometry = project / "lemon_native_geometry_sr100_20261130"
previous = project / "lemon_contact_corrected_v2_sr100_20261130"
out = project / "lemon_grasp_control_eval_sr100_20261130"
scene = project / "camera_marker_rgb_20261126/realsense_1057"
data = Path("/opt/ego2multi/workspace/data/humanego")
calibration = project / "two_head_marker_ICT_20261125/eval_fix_calibration_20261125.json"
demo = data / "two_head_marker_ICT_20261125/episode_20261112_163618_958226_93cbe6.h5"
checkpoint = scene / "train/ego_mixed/policy.pt"
python = others / "generalgrasp_handoff_20261030/venv/bin/python"
script = code / "preours/two_head_marker_ict/eval_embodiment.py"
method = {"xarm7":"xarm_xy", "aloha2":"aloha_stable"}
gpu = {"xarm7":2, "aloha2":3}
variants = ("single_axis","dual_axis")
profiles = code / "waypoint_profiles.json"

def write(path, value):
    scratch = path.with_suffix(".tmp")
    scratch.write_text(json.dumps(value, indent=2)+"\n",encoding="utf-8")
    scratch.replace(path)

def qualify():
    run=json.loads((geometry/"execution.json").read_text())
    assert len(run)==8 and all(v["returncode"]==0 for v in run)
    required=list(product(("xarm7","aloha2","panda","ur5e"),("rigid","soft")))
    checks=[]
    profile_sha=sha256(profiles.read_bytes()).hexdigest()
    for robot,mat in required:
        source=geometry/robot/mat/"summary.json"
        result=json.loads(source.read_text())
        assert result["trials"]==100 and result["successes"]>=95,(robot,mat,result["successes"])
        assert result["first_trial"]==0 and result["stop_trial"]==100
        assert result["profiles_sha256"]==profile_sha and result["replay_mode"]=="geometry_waypoints"
        assert result["waypoint_profile"] is not None and result["table_target_clearance_m"]==.003
        assert result["grip_actuator_force_range"]==json.loads(
            (previous/robot/mat/"single_axis"/"protocol.json").read_text())["grip_actuator_force_range"]
        checks.append(dict(robot=robot,material=mat,trials=result["trials"],successes=result["successes"],source=str(source)))
    return checks

def evaluate(cell):
    robot,mat,views=cell
    folder=out/robot/mat/views
    label="_".join(cell)
    command=[
        "nice","-n","12",str(python),"-u",str(script),"--robot",robot,"--method",views,
        "--out",str(folder),"--scene",str(scene/"scene"),"--calibration",str(calibration),
        "--reset-episode",str(demo),"--menagerie",str(data/"menagerie_79a68d4"),
        "--checkpoint",str(checkpoint),"--condition","fixed","--trials","100",
        "--grasp-intervention",method[robot],
    ]
    if mat=="soft": command.extend(["--young-pa","350000"])
    if robot=="xarm7": command.extend(["--waypoint-profiles",str(profiles)])
    env = {**os.environ,"PYTHONPATH":":".join(map(str,(
        code,previous_code,previous_code/"preours/two_head_marker_ict",repo,repo/"scripts"
    ))),"CUDA_DEVICE_ORDER":"PCI_BUS_ID","CUDA_VISIBLE_DEVICES":str(gpu[robot]),
        "MUJOCO_GL":"egl","PYOPENGL_PLATFORM":"egl","MUJOCO_EGL_DEVICE_ID":"0",
        "LP_NUM_THREADS":"3","OPENBLAS_NUM_THREADS":"1","OMP_NUM_THREADS":"1","MKL_NUM_THREADS":"1"}
    with (out/"logs"/(label+".log")).open("x") as log:
        process=subprocess.Popen(command,cwd=repo,env=env,stdout=log,stderr=subprocess.STDOUT)
        print("RUN",label,process.pid,flush=True)
        status=process.wait()
    record=dict(robot=robot,material=mat,method=views,pid=process.pid,returncode=status,command=command)
    if status==0:
        result=json.loads((folder/"summary.json").read_text())
        assert result["trials"]==100 and result["grasp_intervention"]==method[robot],folder
        record.update(trials=result["trials"],successes=result["successes"],lifts=result["lifted"])
    print("END",label,status,record.get("successes"),flush=True)
    return record

def main():
    gate=qualify()
    assert sha256(checkpoint.read_bytes()).hexdigest()=="ff8dae25a97513c1906166371e0f403da7b146cb815a670c211e304295f916de"
    out.mkdir()
    out.joinpath("logs").mkdir()
    write(out/"qualification.json",gate)
    write(out/"source_hashes.json",{str(file.relative_to(code)):sha256(file.read_bytes()).hexdigest()
                                    for file in sorted(code.rglob("*.py"))})
    cells=list(product(method,("rigid","soft"),variants))
    with ThreadPoolExecutor(max_workers=len(cells)) as pool:
        records=list(pool.map(evaluate,cells))
    write(out/"execution.json",records)
    return any(r["returncode"]!=0 for r in records)

if __name__=="__main__":
    sys.exit(main())
