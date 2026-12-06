"""Run the corrected native-embodiment benchmark as independent H20 jobs."""
from concurrent.futures import ThreadPoolExecutor, as_completed
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import sys
import time

others = Path("/opt/ego2multi/workspace/others")
project = others / "humanego"
repo = Path("/opt/ego2multi/workspace/code/HumanEgo/repo")
code = Path(__file__).resolve().parent
out = project / "lemon_contact_corrected_v2_sr100_20261130"
menagerie = Path("/opt/ego2multi/workspace/data/humanego/menagerie_79a68d4")
camera = project / "camera_marker_rgb_20261126/realsense_1057"
calibration = project / "two_head_marker_ICT_20261125/eval_fix_calibration_20261125.json"
reset = Path("/opt/ego2multi/workspace/data/humanego/two_head_marker_ICT_20261125/episode_20261112_163618_958226_93cbe6.h5")
humanego = project / "1112_50_head_ICT_49train1val_20261119/runs/head_obj_ICT/best.pt"
checkpoint = camera / "train/ego_mixed/policy.pt"
sim = others / "generalgrasp_handoff_20261030/venv/bin/python"
script = code / "preours/two_head_marker_ict/eval_embodiment.py"
materials = {"rigid": None, "soft": 350000}
methods = ("humanego", "single_axis", "dual_axis")
gpu_map = {"xarm7": 2, "panda": 2, "aloha2": 3, "ur5e": 3}
env_settings = {
    "CUDA_DEVICE_ORDER": "PCI_BUS_ID",
    "MUJOCO_EGL_DEVICE_ID": "0",
    "LP_NUM_THREADS": "3",
    "MUJOCO_GL": "egl",
    "PYOPENGL_PLATFORM": "egl",
    "OPENBLAS_NUM_THREADS": "1",
    "MKL_NUM_THREADS": "1",
    "OMP_NUM_THREADS": "1",
    "PYTHONPATH": ":".join(str(path) for path in (code, repo, repo / "scripts")),
}
file_checks = {
    camera / "scene/scene.xml": "21a320e18cd945eae0e8bf42cd12ebec958ed6665ac5257741a16f6ff0a43e97",
    calibration: "76b2ae5891655ecfc5a9ff445988142371471ae063a7bf53f833fdc645eb09dd",
    reset: "8ae0bdefc2903ae7f6e2bc731850af691c50e18bc7e3bce56fee5fadeb1c2779",
    humanego: "476aadf347c31333e8d55774538d55afe46fb3189ad3e18b746db5e6cc8990bc",
    checkpoint: "ff8dae25a97513c1906166371e0f403da7b146cb815a670c211e304295f916de",
}
common = ["--scene", str(camera / "scene"), "--calibration", str(calibration),
          "--reset-episode", str(reset), "--condition", "fixed", "--menagerie", str(menagerie),
          "--trials", "100"]

def write(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)

def evaluate(robot, material, method):
    cell = out / robot / material / method
    limit = materials[material]
    selected_checkpoint = humanego if method == "humanego" else checkpoint
    cmd = ["nice", "-n", "12", str(sim), "-u", str(script), "--robot", robot,
           "--method", method, "--checkpoint", str(selected_checkpoint), "--out", str(cell), *common]
    if limit is not None:
        cmd.extend(["--young-pa", str(limit)])
    environment = {**os.environ, **env_settings, "CUDA_VISIBLE_DEVICES": str(gpu_map[robot])}
    started = time.time()
    label = f"{robot}_{material}_{method}"
    record = dict(robot=robot, material=material, method=method, gpu=gpu_map[robot], argv=cmd, started=started)
    with (out / "logs" / f"{label}.log").open("x") as log:
        process = subprocess.Popen(cmd, cwd=repo, env=environment, stdout=log, stderr=subprocess.STDOUT)
        write(out/"logs"/f"{label}_running.json",dict(record,pid=process.pid))
        print("RUN", label, process.pid, flush=True)
        code = process.wait()
    record.update(returncode=code,elapsed_seconds=round(time.time()-started,1),pid=process.pid)
    if code == 0:
        result = json.loads((cell/"summary.json").read_text())
        assert result["trials"]==100 and result["stop_trial"]==100 and not result["xy_correction"], cell
        record.update(trials=result["trials"],successes=result["successes"],lifts=result["lifted"])
    write(cell.parent/f"{method}_execution.json",record)
    print("END",label,code,record.get("successes"),record["elapsed_seconds"],flush=True)
    return record

def main():
    assert out.resolve().is_relative_to(others.resolve()) and out.is_dir()
    assert menagerie.is_dir() and os.access(sim, os.X_OK)
    for path, expected in file_checks.items():
        assert sha256(path.read_bytes()).hexdigest()==expected,path
    out.joinpath("logs").mkdir(exist_ok=False)
    for robot in gpu_map:
        for material in materials:
            out.joinpath(robot, material).mkdir(parents=True, exist_ok=False)
    metadata = dict(source_repo=str(code),base_repo=str(repo),runtime=str(sim),methods=methods,
                    condition="fixed",trials_per_cell=100,trials_total=2400,materials_young_pa=materials,
                    gpu_map=gpu_map,env=env_settings,inputs_sha256={str(p):digest for p,digest in file_checks.items()},
                    menagerie_commit="79a68d43c43bf2a2b281495be4c0fe7759506db2",
                    source_sha256={str(p.relative_to(code)):sha256(p.read_bytes()).hexdigest()
                                   for p in sorted(code.rglob("*.py"))})
    write(out/"launch.json",metadata)
    records,errors=[],[]
    with ThreadPoolExecutor(max_workers=24) as pool:
        futures={pool.submit(evaluate,r,m,p):(r,m,p) for r in gpu_map for m in materials for p in methods}
        for future in as_completed(futures):
            try:
                records.append(future.result())
            except Exception as error:
                errors.append([*futures[future],type(error).__name__,str(error)])
    failed=[[r["robot"],r["material"],r["method"],r["returncode"]] for r in records if r["returncode"]]
    write(out/"execution.json",dict(cells=records,errors=errors,failed=failed))
    print("FINISH",json.dumps(dict(completed=len(records),failed=failed,errors=errors)),flush=True)
    return bool(failed or errors or len(records)!=24)

if __name__=="__main__":
    sys.exit(main())

