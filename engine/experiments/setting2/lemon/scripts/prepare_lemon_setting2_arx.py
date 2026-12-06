"""Replace the ALOHA slots with R5 physics and the original four-layout render."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from functools import lru_cache
from pathlib import Path
import sys
from unittest.mock import patch


DATA = Path("/opt/ego2multi/workspace/data/humanego/setting2_arx_20261203/lemon/four_arx_r5")
OUTPUT = Path("/opt/ego2multi/workspace/others/humanego/setting2_arx_20261203/lemon")
SOURCE = Path("/opt/ego2multi/workspace/data/humanego/paired_settings_20261202/lemon/four")
FIXTURE = OUTPUT.parent.parent / "free_setting1_red_stack_retest_20261203/lemon"
sys.path.insert(0, str(FIXTURE / "scripts"))

from lemon_setting2_arx_contract import ROBOTS, TOKEN_SLOTS, arm_token


@lru_cache
def load_fixture():
    from eval_lemon_arx_setting1 import load_robot
    from settings import read, sha

    configuration, model, profile = load_robot()
    if sha(model) != read(FIXTURE / "arx_reset/reset.json")["native_robot_sha256"]:
        raise ValueError("The native R5 model differs from the certified fixture")
    return configuration, model, profile


def r5_rig(robot):
    load_fixture()
    from eval_embodiment import make_env
    from setting49 import MENAGERIE
    from settings import CAL, SCENE

    if robot != "arx_r5":
        raise ValueError(f"Unexpected render robot {robot}")
    return make_env(SCENE, CAL, MENAGERIE, robot, None, "dual_axis")


def replay_group(data_root, replacements):
    import h5py
    import numpy as np

    configuration, model_path, profile = load_fixture()
    from embodiment_waypoints import grasp_rotation, grasp_waypoints, replay_waypoints
    from eval_rollout import Trial
    from setting49 import LEMON_SOURCE, task_data
    from settings import read, sha, write

    splits = read(task_data("lemon") / "manifest.json")["splits"]
    training = sorted(splits["train"])
    if set(training) & set(splits["validation"]):
        raise ValueError("Source splits overlap")
    trusted_templates = set(training)
    model_hash = sha(model_path)

    @lru_cache
    def template(episode):
        if episode not in trusted_templates:
            raise ValueError(f"Nontraining template {episode}")
        with h5py.File(LEMON_SOURCE / (episode + ".h5")) as file:
            reference = file["T_marker_grasp"][:]
            grasp = file["grasp_state"][:]
            axis = file["T_marker_lemon_replay"][0, :2, 0]
        orientation = grasp_rotation(reference[np.flatnonzero(grasp)[0], :3, :3], axis, profile.tilt_deg)
        return reference, orientation

    environment = r5_rig("arx_r5")
    completed = []
    try:
        for previous in replacements:
            name = previous["id"]
            role = previous["role"]
            index = int(name.split("_")[-1])
            xy = np.asarray(previous["initial_xy_m"])
            trace = data_root / "physics" / (name + ".npz")
            stamp = trace.with_suffix(".json")
            if trace.is_file() and stamp.is_file():
                record = read(stamp)
                if (record["trace_sha256"] != sha(trace) or record["initial_xy_m"] != xy.tolist()
                        or record["native_model_sha256"] != model_hash):
                    raise ValueError(f"Invalid cached trace {name}")
                completed.append(record)
                continue

            candidates = [previous["template_episode"]]
            if role == "train":
                candidates.append(previous["source_episode"])
            candidates.extend(training[::8])
            candidates.extend(training)
            failures = []
            for episode in dict.fromkeys(candidates):
                reference, orientation = template(episode)
                environment.controller.reference = reference[8::8]
                plan = grasp_waypoints(environment, xy, orientation, profile)
                if profile.route_ik:
                    environment.controller.reference = plan.ik_reference(reference[0])
                environment.controller.reset_q = None
                try:
                    trial = Trial(environment, index, xy, reference[0], 58431)
                except (ValueError, RuntimeError) as exc:
                    if not any(word in str(exc).lower() for word in ("initial", "reset")):
                        raise
                    failures.append((episode, str(exc)))
                    continue
                replay_waypoints(environment, trial, reference[0], plan, profile)
                score = trial.report(environment)
                environment.controller.commanded_joints.pop(id(trial.data), None)
                if trial.data.warning.number.any():
                    raise ValueError(f"Nonfinite native physics {name}")
                if score["success"] and not score["gripper_table_contact"]:
                    break
                failures.append((episode, {"lifted": score["lifted"], "stable": score["placed_stable"],
                                           "table_contact": score["gripper_table_contact"]}))
            else:
                raise ValueError(f"No verified training-only R5 waypoint for {name}: {failures}")
            temp = trace.with_suffix(".partial.npz")
            states, commands = np.asarray(trial.pose_trace), np.asarray(trial.actions)
            if not np.isfinite(states).all() or not np.isfinite(commands).all():
                raise ValueError(f"Nonfinite saved trace {name}")
            np.savez_compressed(temp, qpos=states, commands=commands)
            temp.replace(trace)
            record = dict(id=name, source_episode=previous["source_episode"], robot="arx_r5", role=role,
                          initial_xy_m=xy.tolist(), kind="native_waypoint", template_episode=episode,
                          template_partition="train", success=True, lift_mm=score["max_lift_mm"],
                          stable_release_s=score["stable_release_s"], trace_sha256=sha(trace),
                          native_model_sha256=model_hash, mount_xyz_m=configuration["mount_xyz"],
                          mount_yaw_deg=configuration["mount_yaw_deg"], gripper_table_contact=False)
            write(stamp, record)
            print("verified R5 physics", name, episode, len(states), flush=True)
            completed.append(record)
    finally:
        environment.close()
    return completed


def render_group(data_root, replacements):
    import h5py
    import numpy as np

    _, model_path, _ = load_fixture()
    import lemon_data
    from settings import CAL, SCENE, sha

    with patch.multiple(lemon_data, base=lambda task, setting: data_root, rig_for=r5_rig, arm_token=arm_token):
        counts = lemon_data.render_group(("four", replacements))
    provenance = {
        "native_model_sha256": sha(model_path),
        "scene_sha256": sha(SCENE / "scene.xml"),
        "calibration_sha256": sha(CAL),
    }
    for row in replacements:
        path = data_root / "marker" / (row["id"] + ".h5")
        with h5py.File(path, "r+") as file:
            token = np.zeros(20, dtype=np.float32)
            token[[0, TOKEN_SLOTS["arx_r5"], 19]] = [5, 1, -1]
            state = file["ict"][:, :, 6, :]
            if (file.attrs["physical_trace_sha256"] != row["trace_sha256"]
                    or file.attrs["robot"] != "arx_r5" or not file["mask"][:, :, 6].all()
                    or not np.all(state == token) or len(file["frames"]) != counts[row["id"]]):
                raise ValueError(f"R5 marker render does not match its trace and token {path}")
            for key, value in provenance.items():
                if key in file.attrs and file.attrs[key] != value:
                    raise ValueError(f"R5 episode fixture hash mismatch for {key} in {path}")
                if key not in file.attrs:
                    file.attrs[key] = value
        row["episode_h5_sha256"] = sha(path)
        print("verified R5 marker", row["id"], counts[row["id"]], flush=True)
    return replacements, counts


def publish(data_root, rows, counts, data_manifest, originals):
    from settings import read, sha, write

    by_id = {row["id"]: row for row in rows}
    complete = []
    for historical in originals:
        name = historical["id"]
        if historical["robot"] == "aloha2":
            complete.append(by_id[name])
            data_manifest["counts"][name] = counts[name]
            continue
        target = (SOURCE / "marker" / (name + ".h5")).resolve(strict=True)
        link = data_root / "marker" / target.name
        if not link.is_symlink():
            link.symlink_to(target)
        if link.resolve(strict=True) != target:
            raise ValueError(f"Mismatched source episode {name}")
        complete.append(historical)
    data_manifest.update(robots=list(ROBOTS), arm_token_slots=TOKEN_SLOTS, training_setting="four_arx_r5",
                         training_and_validation_replays={row["id"]: row for row in complete},
                         replaced_native_robot="aloha2",
                         original_manifest_sha256=sha(SOURCE / "marker/manifest.json"),
                         physical_replay_successes=sum(bool(row["success"]) for row in complete))
    write(data_root / "replays.json", complete)
    write(data_root / "marker/manifest.json", data_manifest)


def main():
    import numpy as np
    from settings import read, BANK_LEMON

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=10)
    parser.add_argument("--stage", choices=("all", "physics", "render"), default="all")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    data_root = DATA / "smoke" if args.smoke else DATA
    for folder in ("physics", "marker"):
        (data_root / folder).mkdir(parents=True, exist_ok=True)
    native_manifest = read(SOURCE / "marker/manifest.json")
    originals = sorted(read(SOURCE / "replays.json"), key=lambda row: row["id"])
    replacements = [row for row in originals if row["robot"] == "aloha2"]
    if [sum(row["role"] == role for row in replacements) for role in ("train", "validation")] != [80, 16]:
        raise ValueError("Expected exactly 80 train and 16 validation ALOHA replacement slots")
    test_bank = np.asarray(read(BANK_LEMON)["positions_m"])
    positions = np.asarray([row["initial_xy_m"] for row in replacements])
    distance = np.min(np.linalg.norm(positions[:, None] - test_bank[None, :], axis=-1))
    if distance < 1e-6:
        raise ValueError(f"R5 training replacement overlaps with a held-out layout: {distance:.8f} m")
    print("minimum distance to a held-out layout, mm", distance * 1000, flush=True)
    if args.smoke:
        replacements = [replacements[i] for i in (0, 39, 79, 80)]

    rows, counts, errors = [], {}, []
    group_size = 4
    groups = [replacements[i:i + group_size] for i in range(0, len(replacements), group_size)]
    with ProcessPoolExecutor(args.workers) as pool:
        for stage, function in (("physics", replay_group), ("render", render_group)):
            if args.stage not in ("all", stage):
                continue
            if stage == "render":
                groups = [[read(data_root / "physics" / (row["id"] + ".json")) for row in group] for group in groups]
            futures = {pool.submit(function, data_root, group): group for group in groups}
            for future in as_completed(futures):
                try:
                    if stage == "render":
                        records, cell_counts = future.result()
                        rows.extend(records)
                        counts.update(cell_counts)
                    else:
                        future.result()
                except Exception as exc:
                    names = [row["id"] for row in futures[future]]
                    print(stage, names, repr(exc), flush=True)
                    errors.append((names, str(exc)))
            if errors:
                raise RuntimeError(f"{stage} failed for {errors}")
    if args.stage in ("all", "render") and not args.smoke:
        publish(data_root, rows, counts, native_manifest, originals)


if __name__ == "__main__":
    main()
