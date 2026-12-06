"""Compare premature opening and airborne pose error under the fixed black patch."""
from collections import defaultdict
import csv
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0,str(Path.cwd()/"preours/two_head_marker_ict"))
run, previous, diagnostics = map(Path,sys.argv[1:4])
sys.path.insert(0,str(diagnostics))
from analyze_traces import TraceGeometry, events, load, read_paths

scene, menagerie, _ = read_paths(previous)
metadata = load(scene/"reconstruction.json")
results=[]
for material in ("soft","rigid"):
    for robot in ("xarm7","aloha2","panda","ur5e"):
        geometry=TraceGeometry(scene,metadata,menagerie,robot,material)
        for mode in ("right_rgbd","depth_disabled"):
            dir=run/"eval"/robot/material/mode/"fixed_black"
            trials=load(dir/"trials.json")
            assert len(trials)==100
            for row in trials:
                trace=dir/f"trace_{row['trial']:02d}.npz"
                record=events(geometry,trace,row)
                center_error=None
                with np.load(trace,allow_pickle=False) as source:
                    xyz,cmd=source["qpos"],source["commands"]
                for obs in row["observations"]:
                    frame=obs["frame"]
                    if (frame and cmd[frame-1,-1] and
                            geometry.geometry(xyz[frame])[2] >= row["settled_xyz_m"][2]+.025):
                        center_error=obs["lemon_error_mm"]
                        break
                results.append(dict(robot=robot,material=material,method=mode,first_airborne_error_mm=center_error,**record))
        print(robot,material,"black traces verified",flush=True)
assert len(results)==1600
with (run/"black_opening_and_landing.csv").open("w",newline="") as file:
    writer=csv.DictWriter(file,fieldnames=list(results[0]))
    writer.writeheader()
    writer.writerows(results)
old=load(previous/"black_occlusion_diagnostics"/"opening_and_landing_summary.json")
report={}
early="opened_in_air_outside_ring_then_landed_outside"
for material in ("soft","rigid"):
    previous_row=old[material+"_fixed_black"]["lifted_failed"]
    report[f"{material}/original_rgb"]=dict(lifted_failed=previous_row["trials"],early_failures=previous_row["events"].get(early,0))
    for mode in ("right_rgbd","depth_disabled"):
        subset=[row for row in results if (row["material"],row["method"])==(material,mode)]
        failed=[row for row in subset if row["lifted"] and not row["success"]]
        observed=[row["first_airborne_error_mm"] for row in subset if row["first_airborne_error_mm"] is not None]
        report[f"{material}/{mode}"]=dict(lifted_failed=len(failed),
                    early_failures=sum(row["event"]==early for row in failed),
                    early_open_rounds=sum(row["event"]==early for row in subset),
                    first_airborne_median_error_mm=round(float(np.median(observed)),3) if observed else None,
                    first_airborne_valid_observations=len(observed))
(run/"black_opening_and_landing_summary.json").write_text(json.dumps(report,indent=2)+"\n")
print(json.dumps(report),flush=True)
