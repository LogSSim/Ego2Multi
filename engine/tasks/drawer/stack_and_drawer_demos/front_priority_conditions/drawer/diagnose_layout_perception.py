"""Measure frozen Drawer handle estimates at reset without providing truth to a policy."""
import argparse
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import cv2
import numpy as np

from conditions import CONDITIONS
from evaluate import Reset
from measure import load_json, write_json
from pose_source import front_first


def estimate_errors(objects, actual, cabinet):
    case, knob = objects
    position_error = None if knob is None else float(np.linalg.norm(knob[:3, 3] - actual) * 1000)
    yaw_error = None
    if case is not None:
        axis = case[:2, 0]
        actual_axis = cabinet[:2, 0]
        cosine = np.dot(axis, actual_axis) / (np.linalg.norm(axis) * np.linalg.norm(actual_axis))
        yaw_error = float(np.rad2deg(np.arccos(np.clip(cosine, -1, 1))))
    return {"knob_error_mm": position_error, "cabinet_yaw_error_deg": yaw_error}


def measure_bank(root):
    cv2.setNumThreads(1)
    cfg = load_json(root / "experiment.json")
    bank = load_json(Path(cfg["processed"]) / "placements.json")
    gate = load_json(root / "layout_replay/summary.json")
    replay = {(r["condition"], r["name"]): r for r in gate["results"]}
    scenes = {r["source"]: load_json(root / "run/measurements" / (r["source"] + ".json"))
              for r in bank["test"]}
    results = []
    with TemporaryDirectory(dir=root) as scratch:
        for condition in CONDITIONS:
            args = SimpleNamespace(method="dual", condition=condition, dims=bank["dimensions"],
                                   out=Path(scratch), occluder_center=gate["occluder_training_center_m"])
            for row in bank["test"]:
                state = Reset(row, scenes[row["source"]], args)
                try:
                    identity = replay[condition, row["name"]]
                    for key in ("initial_knob_pixels", "simulated_cabinet", "front_camera", "secondary_camera"):
                        if state.layout[key] != identity[key]:
                            raise ValueError(f"Reset mismatch for {row['name']} {condition} {key}")
                    front, z_front = state.front(depth=True)
                    second, z_second = state.sensors.capture(state.trial.data, 1, depth=True)
                    rgb = state.sensors.objects(front, None, 0)
                    front_d = state.sensors.visible_rgbd(front, z_front, 0)
                    second_d = state.sensors.visible_rgbd(second, z_second, 1)
                    chosen, sources = front_first(front_d, second_d)
                    # Read simulator truth only after running all four frozen estimators.
                    actual = state.trial.data.geom("drawer_knob").xpos.copy()
                    cabinet = state.trial.data.body("cabinet").xmat.reshape(3, 3)
                    variants = dict(front_rgb=rgb, front_rgbd=front_d, second_rgbd=second_d, selected=chosen)
                    results.append(dict(condition=condition, name=row["name"], pixels=identity["initial_knob_pixels"],
                                        pose_sources=dict(zip(("cabinet","knob"),sources,strict=True)),
                                        estimates={k: estimate_errors(v, actual, cabinet) for k, v in variants.items()}))
                finally:
                    state.sensors.close()
            print(f"Measured {condition}", flush=True)
    summary = {}
    for condition in CONDITIONS:
        group = [r["estimates"] for r in results if r["condition"] == condition]
        cell = {}
        for key in group[0]:
            handle = [r[key]["knob_error_mm"] for r in group if r[key]["knob_error_mm"] is not None]
            yaw = [r[key]["cabinet_yaw_error_deg"] for r in group if r[key]["cabinet_yaw_error_deg"] is not None]
            cell[key] = dict(trials=len(group), knob_estimates=len(handle),
                             median_knob_mm=float(np.median(handle)) if handle else None,
                             median_cabinet_yaw_deg=float(np.median(yaw)) if yaw else None)
        summary[condition] = cell
    source_counts = {c: {s: sum(r["condition"] == c and r["pose_sources"]["knob"] == s for r in results)
                         for s in ("front","side","missing")} for c in CONDITIONS}
    write_json(root / "layout_replay/perception_errors.json", dict(conditions=summary, knob_sources=source_counts, results=results))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    measure_bank(parser.parse_args().root)
