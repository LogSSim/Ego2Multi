"""Build ALOHA 2 left-arm-only models and validate the original 100 resets."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import multiprocessing
from pathlib import Path
from xml.etree import ElementTree as ET

import mujoco
import numpy as np

from native_stack import NativeStackRig, TCP_SITE, known_pose_trial, load, native_model
from transport import digest, json_write


def right_arm_reference(value):
    return value.startswith("right/") or value == "wrist_cam_right"


def left_joint_projection(original, result):
    counts = np.diff(np.r_[result.jnt_qposadr, result.nq])
    indices = []
    for joint, size in enumerate(counts):
        previous = original.joint(result.joint(joint).name).qposadr.item()
        indices.extend(range(previous, previous + size))
    return np.asarray(indices)


def write_left_xml(root, destination):
    source = root / "aloha.xml"
    stock = mujoco.MjModel.from_xml_path(str(source))
    tree = ET.parse(source)
    robot = tree.getroot()
    compiler = robot.find("compiler")
    compiler.set("meshdir", str((root / compiler.get("meshdir")).resolve()))
    world = robot.find("worldbody")
    world.remove(world.find("body[@name='right/base_link']"))
    for include in tuple(robot.findall("include")):
        fragment = ET.parse(root / include.get("file")).getroot()
        index = list(robot).index(include)
        robot.remove(include)
        for element in fragment:
            robot.insert(index, element)
            index += 1
    for tag in ("actuator", "contact", "equality"):
        entries = robot.find(tag)
        for element in tuple(entries):
            if any(right_arm_reference(value) for value in element.attrib.values()):
                entries.remove(element)

    joints = [stock.jnt_qposadr[i] for i in range(stock.njnt) if stock.joint(i).name.startswith("left/")]
    actuators = [i for i in range(stock.nu) if stock.actuator(i).name.startswith("left/")]
    for element in robot.findall("keyframe/key"):
        old = stock.key(element.get("name"))
        element.set("qpos", " ".join(map(str, old.qpos[joints])))
        element.set("ctrl", " ".join(map(str, old.ctrl[actuators])))
    assert not any(right_arm_reference(v) for element in robot.iter() for v in element.attrib.values())
    ET.indent(tree)
    destination.parent.mkdir(parents=True, exist_ok=True)
    tree.write(destination, encoding="utf-8", xml_declaration=True)
    new = mujoco.MjModel.from_xml_path(str(destination))
    assert (new.nq, new.nv, new.nu, new.neq) == (8, 8, 7, 1)
    return dict(original=str(source), original_sha256=digest(source), left_xml_sha256=digest(destination),
                joints=new.njnt, actuators=new.nu, equalities=new.neq)


def bind_original_left_calibration(before, after):
    for model in (before, after):
        assert model.body("robot_left/base_link").id >= 0
    right = {i for i in range(before.nbody) if before.body(i).name.startswith("robot_right/")}
    assert len(right) == 10
    for attr, expected in (("nbody", 10), ("ngeom", int(np.isin(before.geom_bodyid, list(right)).sum())),
                           ("njnt", 8), ("nq", 8), ("nv", 8), ("nu", 7), ("neq", 1)):
        assert getattr(before, attr) - getattr(after, attr) == expected, attr
    for kind, count in (("body", after.nbody), ("joint", after.njnt), ("actuator", after.nu),
                        ("geom", after.ngeom), ("camera", after.ncam)):
        names = [getattr(after, kind)(i).name for i in range(count)]
        assert not any(name.startswith("robot_right/") or name == "robot_wrist_cam_right" for name in names)
    for camera in ("head", "fix", "side"):
        old_camera = before.camera(camera).id
        new_camera = after.camera(camera).id
        for field in ("cam_pos", "cam_quat", "cam_fovy", "cam_intrinsic", "cam_resolution", "cam_sensorsize"):
            np.testing.assert_array_equal(getattr(after, field)[new_camera], getattr(before, field)[old_camera])
    old_tcp, new_tcp = before.site(TCP_SITE), after.site(TCP_SITE)
    fit_delta_mm = float(1000 * np.linalg.norm(old_tcp.pos - new_tcp.pos))
    new_tcp.pos[:] = old_tcp.pos
    new_tcp.quat[:] = old_tcp.quat
    qindices = left_joint_projection(before, after)
    np.testing.assert_array_equal(after.qpos0, before.qpos0[qindices])
    controls = [before.actuator(after.actuator(i).name).id for i in range(after.nu)]
    for field in ("actuator_ctrlrange", "actuator_forcerange", "actuator_gainprm", "actuator_biasprm"):
        np.testing.assert_array_equal(getattr(after, field), getattr(before, field)[controls])
    for k in range(after.nkey):
        key = after.key(k)
        source = before.key(key.name)
        key.qpos[:] = source.qpos[qindices]
        key.ctrl[:] = source.ctrl[controls]
    for field in ("timestep", "impratio", "integrator", "cone"):
        assert getattr(before.opt, field) == getattr(after.opt, field)
    return dict(right_bodies_removed=len(right), left_tcp_preserved=True, camera_poses_preserved=True,
                standalone_tcp_refit_difference_mm=fit_delta_mm,
                before={name: getattr(before, name) for name in ("nbody", "ngeom", "njnt", "nq", "nv", "nu", "neq")},
                after={name: getattr(after, name) for name in ("nbody", "ngeom", "njnt", "nq", "nv", "nu", "neq")})


def build(job):
    args, ep, original, layouts = job
    folder = args.source / "replay" / ep
    old_binary = args.prior / original["native_model"]
    assert digest(folder / "scene.xml") == original["source_scene_sha256"]
    assert digest(old_binary) == original["native_model_sha256"]
    before = mujoco.MjModel.from_binary_path(str(old_binary))
    tcp_offset = np.asarray(original["source_offset_tcp_m"])
    model = native_model(folder, "aloha2", args.out / "robot_source", tcp_offset,
                         np.asarray(original["mount_xyz_m"]))
    comparison = bind_original_left_calibration(before, model)
    dest = args.out / "models" / "aloha2" / ep
    dest.mkdir(parents=True, exist_ok=True)
    path = dest / "scene.mjb"
    mujoco.mj_saveModel(model, str(path), None)
    rig = NativeStackRig(folder, "aloha2", model)
    rig.controller.reset_q = np.asarray(original["reset_q"])
    rig.controller.reference_ik_score = original["reference_ik_score"]
    initial = np.asarray(original["initial"])
    outcomes = {}
    delta = 0.
    green_q = model.joint("green_free").qposadr.item()
    for case in layouts:
        trial = known_pose_trial(rig, case, initial, tcp_offset)
        xyz = dict(red_settled_xyz_m=trial.settled.tolist(),
                   green_settled_xyz_m=trial.pose_trace[0][green_q:green_q + 3].tolist())
        for name, initial_position in xyz.items():
            prev = case["initial_by_robot"]["aloha2"][name]
            delta = max(delta, float(1000 * np.linalg.norm(np.asarray(initial_position) - prev)))
        warnings = int(trial.data.warning.number.sum())
        outcomes[case["id"]] = dict(initial=xyz, success=bool(trial.success and not warnings),
                                    sustained_lift_s=float(trial.lift_best), stable_release_s=float(trial.release_best),
                                    numeric_warnings=warnings)
        rig.controller.commanded_joints.pop(id(trial.data), None)
    assert delta < .001
    updated = dict(original, native_model=str(path.relative_to(args.out)), native_model_sha256=digest(path),
                   native_nq=model.nq, left_only=True)
    proof = dict(comparison, max_settled_change_mm=delta, layout_count=len(layouts),
                 known_pose_successes=sum(x["success"] for x in outcomes.values()))
    json_write(dest / "preflight.json", dict(setup=updated, checks=proof, trials=outcomes))
    print(ep, proof, flush=True)
    return ep, updated, proof, outcomes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "prior", "out", "menagerie"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    previous_path = args.prior / "placements.json"
    previous = load(previous_path)
    cases = previous["placements"]
    assert len(cases) == 100 and [case["index"] for case in cases] == list(range(100))
    info = write_left_xml(args.menagerie / "aloha", args.out / "robot_source/aloha/aloha.xml")
    jobs = [(args, ep, previous["native_models"]["aloha2"][ep],
             [case for case in cases if case["source_episode"] == ep])
            for ep in previous["source_captures"]]
    models, evidence, outcomes = {}, {}, {}
    with ProcessPoolExecutor(len(jobs), mp_context=multiprocessing.get_context("fork")) as pool:
        for ep, model, proof, checked in pool.map(build, jobs):
            models[ep] = model
            evidence[ep] = proof
            outcomes.update(checked)
    assert len(outcomes) == 100 and all(row["success"] for row in outcomes.values())
    for case in cases:
        case["initial_by_robot"]["aloha2"] = outcomes[case["id"]]["initial"]
    result = dict(previous, native_models={"aloha2": models},
                  parent_placements_sha256=digest(previous_path), aloha_right_arm_removed=True)
    json_write(args.out / "placements.json", result)
    json_write(args.out / "model_verification.json", dict(status="verified", robot_xml=info, models=evidence,
                                                           right_arm_removed=True, known_pose_successes=100,
                                                           paired_layouts=100))
    print("Froze ALOHA left-only models and the original 100 placements", flush=True)


if __name__ == "__main__":
    main()
