from concurrent.futures import ThreadPoolExecutor
import itertools
import json
import os
from pathlib import Path
import subprocess
import sys

base = Path("/opt/ego2multi/workspace/others/humanego")
code = Path(__file__).resolve().parent
repo = Path("/opt/ego2multi/workspace/code/HumanEgo/repo")
legacy = Path("/opt/ego2multi/workspace/code/HumanEgo/embodiment_contact_v2_20261130")
python = Path("/opt/ego2multi/workspace/others/generalgrasp_handoff_20261030/venv/bin/python")
data = Path("/opt/ego2multi/workspace/data/humanego")
out = Path(sys.argv[1]).resolve()
extra_args = sys.argv[2:]
assert out.is_relative_to(base) and out.parent.is_dir()

def run(cell):
    robot, material = cell
    folder = out / robot / material
    commands = [
        "nice", "-n", "12", str(python), "-u", str(code/"preours"/"two_head_marker_ict"/"replay_embodiment.py"),
        "--robot", robot, "--out", str(folder),
        "--scene", str(base/"camera_marker_rgb_20261126/realsense_1057/scene"),
        "--calibration", str(base/"two_head_marker_ICT_20261125/eval_fix_calibration_20261125.json"),
        "--menagerie", str(data/"menagerie_79a68d4"),
        "--demonstration", str(data/"two_head_marker_ICT_20261125/episode_20261112_163618_958226_93cbe6.h5"),
        "--trials", "100", *extra_args,
    ]
    if material == "soft":
        commands.extend(["--young-pa", "350000"])
    environment = {**os.environ, "PYTHONPATH": ":".join(map(str, (
        legacy/"preours/two_head_marker_ict", legacy, repo, repo/"scripts"
    ))), "MUJOCO_GL":"egl", "PYOPENGL_PLATFORM":"egl", "LP_NUM_THREADS":"1",
        "OPENBLAS_NUM_THREADS":"1", "OMP_NUM_THREADS":"1", "MKL_NUM_THREADS":"1"}
    with (out/"logs"/f"{robot}_{material}.log").open("x") as log:
        status = subprocess.run(commands, cwd=repo, env=environment, stdout=log, stderr=subprocess.STDOUT)
    print(robot,material,status.returncode,flush=True)
    return dict(robot=robot,material=material,returncode=status.returncode,argv=commands)


if __name__ == "__main__":
    out.mkdir()
    out.joinpath("logs").mkdir()
    for robot in ("xarm7","aloha2","panda","ur5e"): out.joinpath(robot).mkdir()
    cells = list(itertools.product(("xarm7","aloha2","panda","ur5e"),("rigid","soft")))
    with ThreadPoolExecutor(max_workers=len(cells)) as pool:
        runs = list(pool.map(run,cells))
    with (out/"execution.json").open("x") as file:
        json.dump(runs,file,indent=2)
    sys.exit(any(run["returncode"] for run in runs))
