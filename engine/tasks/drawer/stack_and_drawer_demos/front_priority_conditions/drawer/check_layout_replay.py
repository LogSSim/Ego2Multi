"""Verify reachable drawer placements and record handle visibility before testing policies."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import multiprocessing
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np

from conditions import CONDITIONS, knob_sightlines, layout, training_knob_center
from drawer_sim import local_path, recorded_phase, transform
from evaluate import Reset
from measure import load_json, write_json
from prepare_training import read_gate


def replay(job):
    run, folder, row, dimensions, condition, center = job
    cv2.setNumThreads(1)
    measured = load_json(run/"measurements"/(row["source"]+".json"))
    scene, cabinet, _ = layout(row, measured, condition)
    args = SimpleNamespace(method="dual", condition=condition, dims=dimensions, out=folder/condition, occluder_center=center)
    state = Reset(row, measured, args)
    try:
        rgb0, z0 = state.front(depth=True)
        rgb1, z1 = state.sensors.capture(state.trial.data, 1, depth=True)
        seen = [state.sensors.visible_rgbd(rgb, z, i)[1] is not None
                for i, (rgb, z) in enumerate(((rgb0,z0),(rgb1,z1)))]
        sightlines = knob_sightlines(state)
        if row["name"].endswith("_000"):
            image = np.concatenate((rgb0,rgb1), axis=1)
            cv2.imwrite(str(folder/condition/"views.png"), cv2.cvtColor(image, cv2.COLOR_RGB2BGR))
        _, phase, *_ = recorded_phase(scene, run/"actions"/row["source"]/"actions_marker_ours.npz")
        first = np.array(row["initial_tcp"])
        path, grasp = local_path(scene, row["opening_m"], phase,
                                 initial=transform(np.linalg.inv(cabinet),first[:3,3]))
        path = cabinet @ path
        path[0] = first
        if condition == "drawer_reversed":
            # The original direct approach crosses the cabinet when its opening
            # faces away from the start. Route only the feasibility controller
            # above it, then run the recorded push, unloading and retraction.
            pre = path[17]
            clearance = max(first[2,3], scene["cabinet_height_m"] + .14)
            start_high, pre_high = first[:3,3].copy(), pre[:3,3].copy()
            start_high[2], pre_high[2] = clearance, clearance
            route = np.concatenate((np.linspace(first[:3,3],start_high,15),
                                    np.linspace(start_high,pre_high,35)[1:],
                                    np.linspace(pre_high,pre[:3,3],22)[1:]))
            approach = np.repeat(pre[None],len(route),axis=0)
            approach[:15,:3,:3] = first[:3,:3]
            approach[:,:3,3] = route
            path = np.concatenate((approach,path[18:]))
            grasp = np.r_[np.zeros(len(approach)-3),np.ones(3),grasp[18:]]
        report = state.trial.run(path, grasp)
        if state.trial.data.warning.number.any():
            raise ValueError(f"Solver warning for {condition} {state.name}")
        state.trial.trace(state.out/"trace.npz")
        result = dict(name=state.name, source=row["source"], **report, **state.layout, knob_detected=seen,
                      initial_knob_sightlines=sightlines)
        write_json(state.out/"result.json", result)
        return result
    finally:
        state.sensors.close()


def check(run, data, output, workers, limit):
    read_gate(run)
    bank = load_json(data/"placements.json")
    rows = bank["test"][:limit]
    center = training_knob_center(bank,run/"measurements")
    jobs = [(run, output, row, bank["dimensions"], condition, center) for row in rows for condition in CONDITIONS]
    with ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("spawn")) as pool:
        all_rows = list(pool.map(replay, jobs, chunksize=2))
    cells = {}
    for condition in CONDITIONS:
        group = [r for r in all_rows if r["condition"] == condition]
        pixels = np.array([r["initial_knob_pixels"] for r in group])
        # Count a visible handle if at least three rendered pixels survive the occluder.
        seen = pixels >= 3
        cells[condition] = dict(trials=len(group), successes=sum(r["success"] for r in group),
                                table_contacts=sum(r["table_contact"] for r in group),
                                knob_visible_ego=int(seen[:,0].sum()), knob_visible_second=int(seen[:,1].sum()),
                                knob_visible_only_second=int((~seen[:,0] & seen[:,1]).sum()),
                                median_pixels=np.median(pixels,axis=0).tolist(),
                                knob_center_in_ego_frame=sum(r["initial_knob_sightlines"][0]["in_frame"] for r in group),
                                knob_center_in_second_frame=sum(r["initial_knob_sightlines"][1]["in_frame"] for r in group),
                                calibrated=sum(r["board_est"] is not None for r in group))
        if condition in ("ego_oblique","ego_rear") and cells[condition]["knob_center_in_ego_frame"]!=len(group):
            raise ValueError(f"The turned ego camera cropped the handle in {condition}")
        print(condition, cells[condition], flush=True)
    write_json(output/"summary.json", dict(threshold_pct=85, occluder_training_center_m=center.tolist(), conditions=cells, results=all_rows))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("run", "data", "out"):
        parser.add_argument("--"+key, type=Path, required=True)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--limit", type=int, default=100)
    options = parser.parse_args()
    check(options.run, options.data, options.out, options.workers, options.limit)
