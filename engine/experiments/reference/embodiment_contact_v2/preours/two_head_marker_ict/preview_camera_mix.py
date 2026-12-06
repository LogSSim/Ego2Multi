"""Render a time-aligned external view of three paired closed-loop trajectories."""
import argparse
import json
from pathlib import Path
import subprocess

import cv2
import mujoco
import numpy as np

from camera_rig import Rig
from replay_dataset import SIZE, Scene, write_json

LAYOUTS=("fix","fix_right","fix_wrist")


def run(a):
    cv2.setNumThreads(1)
    opened=[a.root/"evaluation"/"ego_mixed"/layout/"fixed_screen" for layout in LAYOUTS]
    rows=[json.loads((p/"trials.json").read_text()) for p in opened]
    trials=range(len(rows[0]))
    gains=[i for i in trials if not rows[0][i]["success"] and rows[1][i]["success"]]
    losses=[i for i in trials if rows[0][i]["success"] and not rows[1][i]["success"]]
    selected=gains[:1]+losses[:1] or [0]
    scene=Scene(a.scene,SIZE[0])
    env=Rig(scene,a.scene,a.calibration)
    tex=env.table.texture_for(np.eye(4))
    resolution=(960,222)
    fps=15
    output=a.root/"paired_rollout.mp4"
    try:
        env.table.display(tex)
        proc=subprocess.Popen(["ffmpeg","-v","error","-y","-f","rawvideo","-pix_fmt","rgb24","-s","960x222",
            "-r",str(fps),"-i","-","-c:v","libx264","-threads","2","-crf","20","-pix_fmt","yuv420p",
            "-movflags","+faststart",str(output)],stdin=subprocess.PIPE)
        try:
            for i in selected:
                traces=[]
                for path in opened:
                    with np.load(path/f"trace_{i:02}.npz") as z:
                        traces.append(z["qpos"])
                for frame in range(max(map(len,traces))):
                    picture=np.full((resolution[1],resolution[0],3),(28,33,38),np.uint8)
                    for k,(name,trace,group) in enumerate(zip(("FIX","FIX + right","FIX + wrist"),traces,rows)):
                        current=min(frame,len(trace)-1)
                        scene.data.qpos[:]=trace[current]
                        mujoco.mj_forward(scene.model,scene.data)
                        picture[42:,320*k:320*(k+1)]=(env.right_rgb(tex)[0] if env.measured_right else scene.rgb("side"))
                        cv2.putText(picture,f"{name}   |   trial {i:02}   |   {current/fps:.1f}s",(320*k+7,17),
                                    cv2.FONT_HERSHEY_SIMPLEX,.45,(250,250,250),1,cv2.LINE_AA)
                        text="running" if frame<len(trace)-1 else ("placed" if group[i]["success"] else "failed")
                        cv2.putText(picture,f"External replay view   /   {text}",(320*k+7,34),
                                    cv2.FONT_HERSHEY_SIMPLEX,.38,(194,210,221),1,cv2.LINE_AA)
                    proc.stdin.write(picture.tobytes())
        finally:
            proc.stdin.close()
            if proc.wait()!=0:
                raise ValueError("Preview encoding failed")
    finally:
        env.close()
    write_json(a.root/"preview.json", dict(arm="ego_mixed",condition="fixed_screen",external_camera="fixed right",
        trials=selected,selection="first trial rescued by right, then first trial lost by right, or trial 0 if none",
        success_by_trial={str(i):[group[i]["success"] for group in rows] for i in selected},layouts=LAYOUTS,fps=fps))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("root","scene","calibration"):
        p.add_argument("--"+key,type=Path,required=True)
    run(p.parse_args())
