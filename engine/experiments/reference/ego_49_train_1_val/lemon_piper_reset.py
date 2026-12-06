"""Choose a prequalified PiPER mount that also reaches the common Lemon reset."""
from concurrent.futures import ProcessPoolExecutor
import multiprocessing

import h5py
import numpy as np

from piper49 import register
from select49 import read, write
from setting49 import LEMON_SCENE, LEMON_SOURCE, MENAGERIE, OUT


COMMON_EPISODE = "episode_20261112_163618_958226_93cbe6"


def reachable(job):
    candidate, episode = job
    import embodiment_scene
    from eval_embodiment import ArmController

    register()
    embodiment_scene.TABLE_MOUNT[:] = candidate["mount_xyz_m"]
    embodiment_scene.MOUNT_YAW_DEG = candidate["mount_yaw_deg"]
    model = embodiment_scene.build_model(LEMON_SCENE, read(LEMON_SCENE / "reconstruction.json"),
                                         MENAGERIE, "piper", None)
    arm = ArmController(model, embodiment_scene.ROBOTS["piper"])
    source = LEMON_SOURCE / (episode + ".h5")
    with h5py.File(source, "r") as handle:
        reference = handle["T_marker_grasp"][:]
    arm.reference = reference[8::8]
    arm.ik_data.qpos[arm.robot_qpos_start:] = arm.home.qpos[arm.robot_qpos_start:]
    try:
        arm.prepare_reset(reference[0])
    except ValueError:
        return None
    return dict(candidate, eval_reference_episode=episode, eval_reset_joints=arm.reset_q.tolist(),
                eval_ik_reference_score=list(arm.reference_ik_score))


def main():
    folder = OUT / "calibration/lemon"
    records = read(folder / "probes_servo_calibrated.json")
    candidates = [row for row in records["probes"] if row["success"]]
    with ProcessPoolExecutor(8, mp_context=multiprocessing.get_context("fork")) as pool:
        viable = [row for row in pool.map(reachable, [(row, COMMON_EPISODE) for row in candidates]) if row]
        if not viable:
            source_episode = records["source"]
            viable = [row for row in pool.map(reachable, [(row, source_episode) for row in candidates]) if row]
    if not viable:
        raise RuntimeError("No mount can complete the grasp control and reach the PiPER reset")
    chosen = min(viable, key=lambda row: (row["eval_ik_reference_score"], row["ik_misses"]))
    print(f"{len(viable)}/{len(candidates)} known-pose success mounts reach {chosen['eval_reference_episode']}", flush=True)
    write(folder / "control.json", dict(chosen, prepared=True, asset_sha256=records["asset_sha256"],
                                       calibrated_model_sha256=records["calibrated_model_sha256"]))


if __name__ == "__main__":
    main()
