"""Build paired marker-frame and HumanEgo camera-frame datasets after replay qualification."""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import hashlib
import multiprocessing
import os
from pathlib import Path
import sys

import cv2
import h5py
import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from drawer_sim import Drawer, FPS, build_model, frame_from_measurement, local_path, recorded_phase, transform
from embodiment_tokens import RIGHT_RGBD_POSE, RGBD_DUAL_VIEW_PROBABILITIES
from measure import load_json, project, write_json
from observations import FRONT_FIRST_RGBD, FREE_GRIPPER, LAYOUTS, SIZE, Sensors, front_patch, grip_pose, paint
from pose_source import SOURCE_IDS, front_first
from reproduce_humanego_lemon import midpoint_record
from utils.utils_math import normalize_o6d, normalize_pos


SOURCE_FIELDS = ("depth", "width", "height")
INITIAL_POSITION = np.array([-.389, .260, .218])
INITIAL_ROTATION = np.array([[0.,1.,0.], [1.,0.,0.], [0.,0.,-1.]])
CONFIG_SEED = 610203


def sha(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def read_gate(out):
    split = load_json(out/"split.json")
    score = load_json(out/"replay"/"summary.json")
    rows = [r["episode"] for r in score["results"]]
    passed = {r["episode"] for r in score["results"] if r["success"]}
    admitted = set(split["train"] + split["validation"] + split["test"])
    threshold = score.get("replay_threshold_pct", 95)
    if (not score["replay_gate"] or score["fixture_only"] or len(rows) != len(admitted)
            or score["episodes"] != len(rows) or score["successes"] != len(passed)
            or score["successes"]*100 < threshold*score["episodes"] or admitted != set(rows)):
        raise ValueError(f"Drawer captures must meet the configured {threshold}% physical replay threshold")
    return {part: [name for name in names if name in passed] for part, names in split.items()}


def reset_signature(item):
    pose = np.asarray(item["cabinet"])
    return np.r_[pose[:2, 3], .12 * np.arctan2(pose[1, 0], pose[0, 0]), item["opening_m"]]


def bank(out, root, variants, test_count, previous=None, append_captures=False):
    sources = read_gate(out)
    originals = {key: load_json(out/"measurements"/(key+".json"))
                 for group in sources.values() for key in group}
    fields = [f"cabinet_{n}_m" for n in SOURCE_FIELDS]+["handle_height_m","handle_offset_y_m"]
    dims = np.median([[originals[key][f] for f in fields] for key in sources["train"]], axis=0).tolist()
    training, test = [], []
    positions = []
    rng = np.random.default_rng(CONFIG_SEED)
    if previous is not None:
        old_sources = previous["sources"]
        if append_captures:
            if (any(sources[k] != old_sources[k] for k in ("validation", "test"))
                    or not set(old_sources["train"]).issubset(sources["train"])):
                raise ValueError("The original sources must remain in their respective partitions")
            dims = previous["dimensions"]
        if (test_count != len(previous["test"]) or (not append_captures
                and (sources != old_sources or dims != previous["dimensions"]))):
            raise ValueError("The source split, dimensions and held-out count must match the input bank")
        training = list(previous["train_and_val"])
        test = list(previous["test"])
        positions = [reset_signature(row) for row in training + test]
        rng = np.random.default_rng([CONFIG_SEED, 1])
    retained = Counter(row["source"] for row in training)
    initial = np.eye(4)
    initial[:3,:3], initial[:3,3] = INITIAL_ROTATION, INITIAL_POSITION
    for partition, names in sources.items():
        if previous is not None and partition != "train":
            continue
        for name in names:
            measured = originals[name]
            # Reserve one exact placement per source. The other placements are
            # perturbed as one rigid cabinet with an independently varied opening.
            n = test_count if partition == "test" else variants
            if retained[name] > n:
                raise ValueError(f"Requested {n} variants would discard existing resets for {name}")
            for index in range(retained[name], n):
                origin = frame_from_measurement(measured)
                for attempt in range(2500):
                    actual = origin.copy()
                    dx, dy = rng.uniform(-.029,.029,2) if index else (0.,0.)
                    yaw = float(rng.uniform(-.11,.11)) if index else 0.
                    opened = measured["recorded_travel_m"] + (float(rng.uniform(-.012,.012)) if index else 0.)
                    actual[:2,3] += [dx,dy]
                    actual[:3,:3] = Rotation.from_euler("z",yaw).as_matrix() @ origin[:3,:3]
                    # Test resets use a disjoint source and distinct pose/opening combinations.
                    signature = np.r_[actual[:2,3], .12*np.arctan2(actual[1,0],actual[0,0]), opened]
                    if not positions or np.min(np.linalg.norm(np.array(positions)-signature,axis=1)) > .003:
                        break
                    if index == 0:
                        actual[:2,3] += rng.uniform(-.006,.006,2)
                        signature[:2] = actual[:2,3]
                        if np.min(np.linalg.norm(np.array(positions)-signature,axis=1)) > .003:
                            break
                else:
                    raise RuntimeError(f"Could not sample a distinct reset for {name}")
                positions.append(signature)
                item = dict(name=f"{partition}_{name[17:23]}_{index:03d}", source=name, partition=partition,
                            cabinet=actual.tolist(), opening_m=opened, initial_tcp=initial.tolist())
                (test if partition=="test" else training).append(item)
    if previous is not None:
        training.sort(key=lambda row: row["name"])
    result = dict(seed=CONFIG_SEED, sources=sources, train_and_val=training,test=test,dimensions=dims,
                  depth_optical_axis=True, input_cameras=["FIX-left", "HEAD-left fixed at reset"])
    if previous is not None and all(result[k] == previous[k] for k in ("sources", "train_and_val", "test", "dimensions")):
        result = previous
    elif previous is not None:
        result["extension_seed"] = [CONFIG_SEED, 1]
        if append_captures:
            result["added_training_captures"] = [name for name in sources["train"] if name not in old_sources["train"]]
    write_json(root/"placements.json",result)
    return result, originals


def object_poses(data, cabinet, scene):
    case = cabinet.copy()
    case[2,3] = scene["cabinet_height_m"]
    moving = cabinet.copy()
    moving[:3,3] = data.geom("drawer_knob").xpos
    return dict(obj1=moving, obj2=case)


def object_local_points(dims):
    depth, width = dims[:2]
    samples = np.linspace(-.9,.9,6)
    # Trace the cabinet top and the drawer front face around the knob.
    cabinet = np.r_[np.c_[samples*depth/2, np.full(6,-width/2), np.zeros(6)],
                    np.c_[samples*depth/2, np.full(6, width/2), np.zeros(6)],
                    np.c_[np.full(6,-depth/2), samples*width/2, np.zeros(6)],
                    np.c_[np.full(6, depth/2), samples*width/2, np.zeros(6)]]
    drawer = np.r_[np.c_[np.full(6,.013), samples*width/2, np.full(6,.011)],
                   np.c_[np.full(6,.013), samples*width/2, np.full(6,-.027)]]
    return dict(obj1=drawer,obj2=cabinet)


def overlay(visual, rgb, intrinsic, camera, hand, grasp, objects, points):
    result = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    selected = {}
    for rank, key in enumerate(("obj1","obj2")):
        if key not in objects:
            continue
        xyz = transform(objects[key],points[key])
        pixels = project(xyz,intrinsic,camera)
        keep = ((pixels >= 0)&(pixels < SIZE)).all(axis=1)
        if keep.any():
            result = visual.process_single_obj(result,pixels[keep],visual.cfg.obj_colors[rank])
            selected[key] = {"uv":pixels[keep].tolist()}
    result = visual.process_single_gripper(result,np.linalg.solve(camera,hand),bool(grasp),intrinsic)
    return result, selected


def write_baseline(path, index, raw, sensors, hand, grasp, objects, visual, local, total):
    folder = path / f"{2*index:05d}"
    folder.mkdir(parents=True,exist_ok=True)
    frame_path = folder/"rgb_WoArm_WArmObjKpts.png"
    image, points = overlay(visual, raw, sensors.k[0], sensors.cameras[0], hand, grasp, objects, local)
    if not cv2.imwrite(str(frame_path),image,[cv2.IMWRITE_PNG_COMPRESSION,1]):
        raise OSError(f"Could not write {frame_path}")
    camera = sensors.cameras[0].tolist()
    observed = dict(metadata=dict(idx=2*index, original_frame_index=index,
                                  time_s=index/FPS, image_timestamp_ns=round(index/FPS*1e9),
                                  w=SIZE[0], h=SIZE[1], k=sensors.k[0].tolist(), c2w=camera,
                                  anchor_key="obj1", world_transforms=dict(cam0=camera, virtual_static_anchor=np.eye(4).tolist()),
                                  is_finished=int(index==total-1), complete_valid_future_steps=max(0,2*(total-1-index)),
                                  recorded_observation=True, world_frame="desk_marker"),
                    entities=dict(hands={"left":dict(T_hand_to_world=hand.tolist(),grasp=int(grasp))},
                                  objects={key:dict(name="upper_drawer" if key=="obj1" else "cabinet",
                                                   T_obj_to_world=obj.tolist()) for key,obj in objects.items()}),
                    obs=dict(rgb_path=str(frame_path),rgb_WoArm_WArmObjKpts_path=str(frame_path),objects_kpts=points))
    write_json(folder/"training_data.json",observed)
    return observed


def prepare(job):
    item, scene, args, dims, stats, phase = job
    from preprocess.VisualKpts import VisualKptsEngine

    cv2.setNumThreads(1)
    item_name = item["name"]
    cabinet=np.array(item["cabinet"])
    first=np.array(item["initial_tcp"])
    output = args.data/"physics"/item_name
    output.mkdir(parents=True,exist_ok=True)
    model, xml = build_model(scene,output,cabinet)
    open_m = item["opening_m"]
    poses, binary = local_path(scene,open_m, phase,initial=transform(np.linalg.inv(cabinet),first[:3,3]))
    poses = cabinet @ poses
    # Keep the reset camera and hand pose identical across methods.
    poses[0] = first
    trial = Drawer(model,open_m,first)
    result = trial.run(poses,binary)
    if not result["success"] or trial.data.warning.number.any():
        raise RuntimeError(f"Replay augmentation failed for {item_name}: {result}")
    trial.trace(output/"trace.npz")
    (output/"scene.xml").write_text(xml+"\n")
    write_json(output/"result.json", result)
    paper_frames = args.data/"humanego"/"sessions"/item_name/"preprocess"/"all_data"
    n = len(trial.commands)
    targets = np.array(trial.commands)
    rotations = Rotation.from_quat(targets[:,3:7]).as_matrix()
    normalized = np.c_[normalize_pos(targets[:,:3],*stats),normalize_o6d(rotations[:,:,:2].reshape(-1,6)),
                       targets[:,-1]].astype("f4")
    rows = np.arange(0,n,3,dtype=int)
    horizon = rows[:,None]+np.arange(50)
    command = normalized[np.minimum(horizon,n-1)]
    done = (horizon>=n-1)[...,None].astype("f4")
    index_to_window = {row:i for i,row in enumerate(rows)}
    images = np.empty((len(rows),2,SIZE[1],SIZE[0],3),dtype="u1")
    icts = np.empty((len(rows),4,8,20),"f4")
    masks = np.empty((len(rows),4,8),bool)
    uv = np.full((len(rows),4,2,2),np.nan,"f4")
    vis = np.empty((len(rows),4,2),bool)
    source_ids = np.empty(vis.shape, dtype=np.int8)
    sensor = Sensors(scene,model,dims)
    visual = VisualKptsEngine(str(args.upstream/"cfg/preprocess/base/VisualKpts.yaml"))
    local = object_local_points([scene[f"cabinet_{d}_m"] for d in SOURCE_FIELDS]
                                +[scene["handle_height_m"],scene["handle_offset_y_m"]])
    patch = front_patch(sensor,np.random.default_rng([CONFIG_SEED, sum(map(ord,item_name))]))
    before, camera_positions = None, []
    data = mujoco.MjData(model)
    try:
        for i,qpos in enumerate(trial.states):
            data.qpos[:] = qpos
            mujoco.mj_forward(model,data)
            hand = grip_pose(data)
            grasp = int(targets[i-1,-1]) if i else 0
            front,front_depth = sensor.capture(data,0,depth=i in index_to_window)
            per_frame = write_baseline(paper_frames,i,front,sensor,hand,grasp,object_poses(data,cabinet,scene),
                                       visual,local,n+1)
            if before is not None:
                middle = midpoint_record(before,per_frame,per_frame["metadata"]["c2w"])
                middle["metadata"]["idx"] = 2*i-1
                directory = paper_frames/f"{2*i-1:05d}"
                directory.mkdir(exist_ok=True)
                write_json(directory/"training_data.json",middle)
            before = per_frame
            if i+25 <= n:
                camera_positions.append(np.linalg.solve(sensor.cameras[0],hand)[:3,3].tolist())
            if i not in index_to_window:
                continue
            row = index_to_window[i]
            side,side_depth = sensor.capture(data,1,depth=True)
            secondary = sensor.visible_rgbd(side,side_depth,1)
            front_rgbd = sensor.visible_rgbd(front,front_depth,0)
            masked_rgbd = sensor.visible_rgbd(paint(front,patch),paint(front_depth,patch),0)
            single = sensor.objects(front,None,0)
            groups = (front_first(single, (None, None)), front_first(front_rgbd,secondary),
                      front_first(masked_rgbd,secondary), front_first((None,None),secondary))
            images[row] = (sensor.clean(front,0,hand,grasp),sensor.clean(side,1,hand,grasp))
            for mode, (objects, sources) in enumerate(groups):
                use = (0,) if mode==0 else (0,1)
                source_ids[row,mode] = [SOURCE_IDS[s] for s in sources]
                token, mask, anchor, valid = sensor.tokens(hand,grasp,objects,stats,use)
                if mode==3:
                    anchor[0] = np.nan
                icts[row,mode],masks[row,mode],uv[row,mode,:len(use)],vis[row,mode] = token,mask,anchor,valid
    finally:
        sensor.close()
    marker_dir = args.data/"marker"
    with h5py.File(marker_dir/(item_name+".partial"),"w") as file:
        file.attrs["dual_rgbd_pose"] = FRONT_FIRST_RGBD
        for name, value in dict(rgb=images,ict=icts,mask=masks,uv=uv,visibility=vis,y_action=command,
                                y_done=done,commands=targets,board_est=np.eye(4),rgbd_pose_source=source_ids,
                                front_patch=np.tile(patch,(len(rows),1))).items():
            file.create_dataset(name,data=value,compression="lzf" if name=="rgb" else None)
    (marker_dir/(item_name+".partial")).replace(marker_dir/(item_name+".h5"))
    return dict(item=item, windows=len(rows), paper_windows=len(camera_positions),
                paper_positions=camera_positions, visibility=vis.sum(axis=0).tolist(),
                trace_sha256=sha(output/"trace.npz"), physics=result)


def test_fixture(job):
    item, scene, folder, phase = job
    cabinet = np.array(item["cabinet"])
    first = np.array(item["initial_tcp"])
    opened = item["opening_m"]
    run = folder/item["name"]
    run.mkdir(parents=True,exist_ok=True)
    model, _ = build_model(scene,run,cabinet)
    path, binary = local_path(scene,opened,phase,initial=transform(np.linalg.inv(cabinet),first[:3,3]))
    poses = cabinet @ path
    poses[0] = first
    drawer = Drawer(model,opened,first)
    result = drawer.run(poses,binary)
    if drawer.data.warning.number.any():
        raise RuntimeError(f"MuJoCo solver warning for {item['name']}")
    return dict(item=item,**result)


def reuse_replays(previous_data, data, placements):
    previous_manifest = load_json(previous_data/"marker"/"manifest.json")
    if previous_manifest.get("dual_rgbd_pose") != FRONT_FIRST_RGBD:
        # A side-depth checkpoint's observations cannot be reused for dual-depth training.
        for item in placements:
            name = item["name"]
            if any((data/p/name).is_symlink() for p in ("physics","humanego/sessions")):
                raise ValueError("Regenerating RGB-D observations requires output paths independent of the source replays")
        return {}
    receipts = load_json(previous_data/"humanego"/"dataset.json")["receipts"]
    rows = {}
    for item in placements:
        name = item["name"]
        row = receipts[name]
        source_trace = previous_data/"physics"/name/"trace.npz"
        if (row["item"] != item or not row["physics"]["success"] or row["physics"]["table_contact"]
                or sha(source_trace) != row["trace_sha256"]):
            raise ValueError(f"Previous data does not contain a qualified matching replay for {name}")
        for relative in (Path("marker")/(name+".h5"), Path("physics")/name,
                         Path("humanego")/"sessions"/name):
            source = (previous_data/relative).resolve(strict=True)
            target = data/relative
            target.parent.mkdir(parents=True, exist_ok=True)
            if target.is_symlink() and target.resolve() == source:
                continue
            target.symlink_to(source, target_is_directory=source.is_dir())
        row["paper_positions"] = []
        if item["partition"] == "train":
            session = previous_data/"humanego"/"sessions"/name/"preprocess"/"all_data"
            for index in range(row["paper_windows"]):
                frame = load_json(session/f"{2*index:05d}"/"training_data.json")
                pose = np.linalg.solve(frame["metadata"]["c2w"],
                                       frame["entities"]["hands"]["left"]["T_hand_to_world"])
                row["paper_positions"].append(pose[:3, 3].tolist())
        rows[name] = row
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("out","data","metadata","upstream"):
        parser.add_argument("--"+key,type=Path,required=True)
    parser.add_argument("--variants",type=int,default=4)
    parser.add_argument("--test-count",type=int,default=100)
    parser.add_argument("--workers",type=int,default=5)
    parser.add_argument("--extend-from", type=Path,
                        help="Reuse an existing data bank and grow only its training split to --variants per capture")
    parser.add_argument("--append-captures", action="store_true",
                        help="Add training captures while retaining the reference split and test placements")
    args = parser.parse_args()
    if os.environ.get("DRAWER_PAPER_RUNTIME"):
        sys.path.append(os.environ["DRAWER_PAPER_RUNTIME"])
    previous = None
    if args.extend_from:
        if args.data.resolve() == args.extend_from.resolve():
            parser.error("The extended data needs a separate output directory")
        previous = load_json(args.extend_from/"placements.json")
    elif args.append_captures:
        parser.error("--append-captures requires --extend-from")
    placements, scenes = bank(args.out,args.data,args.variants,args.test_count,previous,args.append_captures)
    metadata=load_json(args.metadata)
    stats=tuple(np.array(metadata["dataset_stats"]["pos"][k],"f4") for k in ("mean","std"))
    marker=args.data/"marker"
    marker.mkdir(parents=True,exist_ok=True)
    paper=args.data/"humanego"
    phases = {}
    for episode, scene in scenes.items():
        source = args.out/"actions"/episode/"actions_marker_ours.npz"
        _, phases[episode], *_ = recorded_phase(scene,source)
    rows = reuse_replays(args.extend_from, args.data, previous["train_and_val"]) if previous else {}
    jobs=[]
    for item in placements["train_and_val"]:
        if item["name"] in rows:
            continue
        key=item["source"]
        scene=scenes[key]
        jobs.append((item,scene,args,placements["dimensions"],stats,phases[key]))
    with ProcessPoolExecutor(args.workers,mp_context=multiprocessing.get_context("spawn")) as workers:
        for row in workers.map(prepare,jobs):
            name=row["item"]["name"]
            rows[name]=row
            print(name,row["windows"],row["paper_windows"],row["visibility"],flush=True)
        fixtures = []
        for item in placements["test"]:
            episode = item["source"]
            scene = scenes[episode]
            fixtures.append((item,scene,args.out/"test_fixture",phases[episode]))
        results = list(workers.map(test_fixture,fixtures))
    rows = {item["name"]: rows[item["name"]] for item in placements["train_and_val"]}
    write_json(args.out/"test_fixture.json",dict(trials=len(results),
               successes=sum(r["success"] for r in results),results=results))
    split={group:[name for name,r in rows.items() if r["item"]["partition"]==group]
           for group in ("train","validation")}
    positions = np.array([p for name in split["train"] for p in rows[name].pop("paper_positions")])
    for name in split["validation"]:
        rows[name].pop("paper_positions")
    write_json(paper/"split.json",split)
    write_json(paper/"normalization.json",dict(pos=dict(mean=positions.mean(0).tolist(),
                       std=np.maximum(positions.std(0),1e-4).tolist()),
                       fit_recordings=split["train"],validation_excluded=True))
    write_json(paper/"dataset.json",dict(positions="executed gripper state from qualified MuJoCo replays",
                       visual="synthetic FIX-left RGB at 15 Hz, with official HumanEgo overlays",
                       action_label_rate_hz=30, source_split=placements["sources"], receipts=rows))
    manifest=dict(splits=split,counts={k:r["windows"] for k,r in rows.items()},
                  held_out=placements["sources"]["test"],layouts=LAYOUTS,robots=["free_gripper"],
                  arm_conditioning=FREE_GRIPPER,
                  init_sha256=metadata["reference_sha256"],profiles_sha256=sha(args.data/"placements.json"),
                  right_rgbd_pose=RIGHT_RGBD_POSE, dual_rgbd_pose=FRONT_FIRST_RGBD, pose_source_ids=SOURCE_IDS,
                  front_augmentation=dict(probabilities=RGBD_DUAL_VIEW_PROBABILITIES,
                                          types=["dual", "front_mask", "missing_front"]))
    write_json(marker/"manifest.json",manifest)
    write_json(args.out/"training_data.json",dict(placements=str(args.data/"placements.json"),
                 split=split,humanego=str(paper),marker=str(marker),receipts=rows))


if __name__=="__main__":
    main()
