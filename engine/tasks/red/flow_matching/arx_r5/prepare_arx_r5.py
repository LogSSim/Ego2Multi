"""Qualify a native R5 red-block replay without accessing test placements."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import numpy as np

from arx_r5_asset import R5_NAME, R5_SOURCE, R5_XML, set_mount
from embodiment_scene import MOUNT_YAW_DEG, TABLE_MOUNT
from native_red import NativeRedRig, red_plan
from prepare_red_replays import load, sha, write
from probe_native_red import locate


SHIFTS = (
    (0., 0.), (0., -.04), (.04, -.04), (0., .04), (.04, 0.), (0., -.08),
    (.07, -.04), (.07, 0.), (.08, -.09), (.04, .05), (.10, -.04), (.12, -.08),
)


def control(scene, menagerie, offset, mount):
    rig = NativeRedRig(scene, R5_NAME, menagerie, offset)
    try:
        set_mount(rig, mount)
        try:
            trial = red_plan(rig, 0)
        except ValueError as error:
            if str(error).startswith(("Could not reach", "Unstable spawn")):
                return dict(mount_xyz_m=mount.tolist(), success=False, reason=str(error)), None
            raise
        row = trial.report(rig)
        warnings = trial.data.warning.number.tolist()
        row.update(mount_xyz_m=mount.tolist(), reset_joints=rig.controller.reset_q.tolist(),
                   ik_misses=rig.controller.ik_misses, ik_calls=rig.controller.ik_calls,
                   table_lifts=rig.controller.table_lifts, physics_warnings=warnings)
        if any(warnings):
            row["success"] = False
        row["accepted"] = bool(row["success"])
        trace = dict(qpos=np.asarray(trial.pose_trace), commands=np.asarray(trial.actions))
        print(json.dumps(dict(mount=mount.tolist(), success=row["success"],
                              lift_mm=row["max_lift_mm"], ik_misses=row["ik_misses"],
                              table_contact=row["gripper_table_contact"]), allow_nan=False), flush=True)
        return row, trace
    finally:
        rig.close()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("old", "new", "menagerie", "geometry", "out"):
        p.add_argument("--" + key, type=Path, required=True)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    geometry = load(args.geometry)
    scene = locate(args.old, args.new, geometry["scene_episode"])
    offset = np.asarray(geometry["offset_m"])
    with ProcessPoolExecutor(max_workers=6) as pool:
        trials = [pool.submit(control, scene, args.menagerie, offset, TABLE_MOUNT + [dx, dy, 0.])
                  for dx, dy in SHIFTS]
        results = [trial.result() for trial in trials]
    write(args.out / "mount_controls.json", [row for row, _ in results])
    try:
        selected, trace = next((row, trace) for row, trace in results if row.get("accepted"))
    except StopIteration as exc:
        raise RuntimeError("No native R5 mount passed the training-scene grasp and placement control") from exc
    geometry.update(
        r5_mount_xyz_m=selected["mount_xyz_m"], r5_mount_yaw_deg=MOUNT_YAW_DEG,
        r5_asset_source=R5_SOURCE, r5_asset_sha256=sha(R5_XML), arm_conditioning="masked_unseen",
        r5_mesh_sha256={mesh.name: sha(mesh) for mesh in sorted((R5_XML.parent / "meshes").glob("*"))},
    )
    write(args.out / "geometry.json", geometry)
    write(args.out / (R5_NAME + ".json"), selected)
    np.savez_compressed(args.out / (R5_NAME + ".npz"), **trace)
    print(f"Selected R5 mount {selected['mount_xyz_m']} m from training scene {scene.name}", flush=True)


if __name__ == "__main__":
    main()
