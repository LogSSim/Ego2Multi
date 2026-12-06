"""Pair the original real HEAD stream with a calibrated fixed-right RGB-D render."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import json
import multiprocessing as mp
import os
from pathlib import Path
import sys

import cv2
import h5py
if os.environ.get("HUMANEGO_MUJOCO_SITE"):
    sys.path.append(os.environ["HUMANEGO_MUJOCO_SITE"])
import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT/"scripts"), str(ROOT/"preprocess"), str(ROOT/"preours/ego_scene_v1")]
from camera_pose_tokens import add_camera_tokens
from hybrid_views import RECIPE, clean_view, compact, depth_millimetres, expanded_body_mask, image_geometry
from render import Scene
from replay_dataset import ACTIONS, BASELINE, CAPTURES, GEOMETRY, write_json
from rgb_geometry import build_ict
from rgb_only_pose import RGBPose
from rgb_masks import semantic_masks
from new_skill_1118_remote_runtime import lama

SOURCE = Path("/opt/ego2multi/workspace/data/humanego/two_head_marker_ICT_20261125")
SCENE = Path("/opt/ego2multi/workspace/others/humanego/camera_marker_rgb_20261126/realsense_1057/scene")


def human_mask(rgb, original, points, k):
    """Bound the offline human mask to the observed hand and connected forearm."""
    if not np.isfinite(points).all() or np.any(points[:, 2] <= .05):
        raise ValueError("Missing current real HEAD hand landmarks")
    pixel = points @ k.T
    uv = np.rint(pixel[:, :2] / pixel[:, 2:]).astype("i4")
    hand = np.zeros(original.shape, "u1")
    cv2.fillConvexPoly(hand, cv2.convexHull(uv), 1)
    radius = int(np.clip(np.linalg.norm(uv[5]-uv[17])*.14, 3, 8))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2*radius+1,)*2)
    near_hand = cv2.dilate(hand, kernel)
    h, s, _ = cv2.split(cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV))
    _, cr, cb = cv2.split(cv2.cvtColor(rgb, cv2.COLOR_RGB2YCrCb))
    skin = ((h < 27) & (s > 28) & (cr > 132) & (cb < 132)).astype("u1")
    skin = cv2.morphologyEx(skin, cv2.MORPH_CLOSE, np.ones((3,3), "u1"))
    _, labels, stats, _ = cv2.connectedComponentsWithStats(skin)
    selected = np.unique(labels[near_hand != 0])
    selected = selected[(selected != 0) & (stats[selected,cv2.CC_STAT_AREA] >= 5)]
    connected = np.isin(labels, selected).astype("u1")
    # Retain sleeves/hand edges from the annotated mask inside the RGB/pose evidence.
    support = cv2.dilate(connected | near_hand, kernel)
    result = connected | ((original != 0) & (support != 0))
    if not result.any() or result.mean() > .35:
        raise ValueError(f"Unreliable real HEAD mask, fraction={result.mean():.3f}")
    return result.astype("u1")


def prepare(out, episode, fixture, inpainter):
    cv2.setNumThreads(1)
    path = out / (episode + ".h5")
    if path.exists():
        with h5py.File(path) as f:
            if f.attrs["recipe"] != RECIPE or f.attrs["episode"] != episode:
                raise ValueError(path)
            return json.loads(f.attrs["receipt"])
    meta = json.loads((SCENE/"reconstruction.json").read_text())
    right = meta["right_realsense"]
    scene = Scene(SCENE, width=320)
    scene.renderer.close()
    scene.renderer = mujoco.Renderer(scene.model, height=480, width=640)
    try:
        with (h5py.File(SOURCE/(episode+".h5")) as src, h5py.File(CAPTURES/episode/"episode.hdf5") as raw,
              np.load(ACTIONS/episode/"rgbd.npz") as processed,
              np.load(BASELINE/"dataset/sessions"/episode/"object_poses.npz") as objects,
              np.load(GEOMETRY/episode/"head/fit.npz") as fit,
              h5py.File(path.with_suffix(".partial"), "w") as dest):
            times, ids = src["head_image_timestamp_ns"][:], src["frame_index"][:]
            records = [json.loads(v) for v in raw["frames"]]
            np.testing.assert_array_equal(times, [r["head"]["image_timestamp_ns"] for r in records])
            np.testing.assert_array_equal(ids, [r["index"] for r in records])
            for data, key in [(processed, "head_image_timestamp_ns"), (objects, "camera_image_timestamp_ns")]:
                np.testing.assert_array_equal(ids, data["frame_index"])
                np.testing.assert_array_equal(times, data[key])
            head_camera = json.loads(raw.attrs["metadata_json"])["cameras"]["head"]
            if str(head_camera["serial"]) != "13730344" or not head_camera["left"]["rectified"]:
                raise ValueError("Unexpected source HEAD camera")
            poses, hands, grasp = src["T_marker_head"][:], src["T_marker_grasp"][:], src["grasp_state"][:]
            np.testing.assert_allclose(hands, processed["T_marker_grasp"], atol=1e-7)
            np.testing.assert_allclose(poses, processed["T_marker_camera"][:, 0], atol=1e-7)
            np.testing.assert_array_equal(grasp, processed["grasp_state"])
            masks = processed["arm_removal_mask"][:, 0]
            np.testing.assert_array_equal(ids, fit["frame_index"])
            landmarks = fit["keypoints_camera_m_standard21"]
            action_valid = src["action_valid"][:]
            gaps = np.diff(times)/1e9
            contiguous = action_valid[:-1] & action_valid[1:] & (np.diff(ids) == 1) & (gaps > 0) & (gaps <= .12)
            rows = np.flatnonzero(np.lib.stride_tricks.sliding_window_view(contiguous, 50).all(axis=1))
            fruit = src["T_marker_lemon_replay"][:]
            scene.path = dict(frame_index=ids, time_s=(times-times[0])/1e9, T_marker_head=poses,
                              lemon_xyz=fruit[:, :3, 3], lemon_yaw=np.arctan2(fruit[:, 1, 0], fruit[:, 0, 0]),
                              T_marker_grasp=hands, grasp_state=grasp, grasp_valid=src["action_valid"][:])
            ring_rows = np.flatnonzero(objects["object_valid2"][:, 1])
            if not len(ring_rows):
                raise ValueError(f"Missing recorded target hoop: {episode}")
            ring_xy = np.median(objects["T_marker_object"][ring_rows[:8], 1, :2, 3], axis=0)
            shift = ring_xy - meta["ring"]["center_marker_xy_m"]
            for geom in range(scene.model.ngeom):
                if scene.class_by_geom[geom] == 3:
                    scene.model.geom_pos[geom, :2] += shift
            k_native = [np.array(head_camera["left"]["K"]), np.array(right["native_K"])]
            geom, K = zip(*(image_geometry(hw, k) for hw, k in zip([(720, 1280), (480, 640)], k_native)))
            K = np.stack(K)
            right_pose = np.array(right["T_marker_camera"])
            cameras = np.stack([poses[rows], np.broadcast_to(right_pose, poses[rows].shape)], axis=1)
            stats = json.loads((BASELINE/"runs/head_marker_ICT/normalization.json").read_text())["pos"]
            mean, std = (np.array(stats[key], "f4") for key in ("mean", "std"))
            fitter = RGBPose(cameras[0], K, meta, ring_consensus=True)
            color = dest.create_dataset("compact_rgb" if inpainter is None else "rgb", (len(rows), 2, 180, 320, 3), "u1",
                                        chunks=(1,2,180,320,3), compression="lzf")
            depth = dest.create_dataset("depth_mm", (len(rows), 2, 180, 320), "u2", chunks=(1,2,180,320), compression="lzf")
            if inpainter is None:
                silhouettes = dest.create_dataset("body_masks", depth.shape, "u1", chunks=depth.chunks, compression="lzf")
            ict, mask, uv, valid = [], [], [], []
            priors = {}
            counts = np.zeros(2, dtype=np.int64)
            areas = []
            for j, row in enumerate(rows):
                scene.frame(int(row))
                side_rgb, side_z, labels = scene.observation("side")
                natives = [raw["data/head_left_rgb"][row], side_rgb]
                z = [raw["data/head_depth_m"][row], side_z]
                small = [compact(img, g, cv2.INTER_AREA) for img, g in zip(natives, geom)]
                zm = [compact(d, g, cv2.INTER_NEAREST) for d, g in zip(z, geom)]
                head_body = human_mask(small[0], masks[row], landmarks[row], K[0])
                body = [head_body, compact((labels == 4).astype("u1"), geom[1], cv2.INTER_NEAREST)]
                areas.append([float((masks[row] != 0).mean()), float(head_body.mean())])
                fitter.transforms = cameras[j]
                fitter.world_to_camera = np.linalg.inv(cameras[j])
                obj, ok, priors[row] = fitter.fit(small, priors.get(row-8), supported=not grasp[row])
                tokens, active, anchor = build_ict(hands[row], grasp[row], obj, ok, cameras[j], K, mean, std)
                tokens, active = add_camera_tokens(tokens, active, cameras[j])
                ict.append(tokens); mask.append(active); uv.append(anchor); valid.append(ok)
                for v in range(2):
                    if inpainter is None:
                        rgb = small[v]
                        y, b = semantic_masks(rgb)
                        silhouettes[j,v] = body[v]
                        mm = depth_millimetres(zm[v], expanded_body_mask(body[v], y | b))
                    else:
                        rgb, mm, _ = clean_view(small[v], zm[v], body[v], hands[row], grasp[row], cameras[j,v], K[v], inpainter)
                    color[j,v], depth[j,v] = rgb, mm
                    counts[v] += np.count_nonzero(mm)
                if fixture and j == 0:
                    np.savez_compressed(out/"heldout_source.npz", episode=episode, row=row, timestamp_ns=times[row],
                        rgb=natives[0], rgb_right=natives[1], depth=z[0], depth_right=z[1],
                        body_masks=np.stack(body), T_marker_camera=cameras[j], T_marker_hand=hands[row],
                        grasp_state=grasp[row], K_native=np.stack(k_native), depth_mm=depth[j],
                        **({"rgb_prepared":color[j]} if inpainter is not None else {}),
                        ict=tokens, mask=active, uv=anchor, previous_head_body=masks[row])
            if np.any(counts == 0):
                raise ValueError(f"Missing depth: {episode}")
            receipt = dict(episode=episode, frames=len(ids), windows=len(rows), ring_xy=ring_xy.tolist(),
                           valid_depth_fraction=(counts/(len(rows)*180*320)).tolist(),
                           detected_ring_lemon=np.sum(valid, axis=0).tolist(),
                           head_mask_max_before_after=np.max(areas, axis=0).tolist(),
                           head_mask_mean_before_after=np.mean(areas, axis=0).tolist(),
                           head_mask_over35_before_after=(np.array(areas)>.35).sum(axis=0).tolist())
            for key, value in dict(rows=rows, frame_index=ids, head_image_timestamp_ns=times,
                    T_marker_grasp=hands, grasp_state=grasp, T_marker_cameras=cameras, K=K, ict=ict,
                    mask=mask, uv=uv, object_valid=valid).items():
                dest.create_dataset(key, data=value)
            dest.attrs.update(episode=episode, recipe=RECIPE, receipt=json.dumps(receipt))
        path.with_suffix(".partial").replace(path)
        return receipt
    finally:
        scene.close()


def prepare_group(out, names, validation, gpu):
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu)
    config = json.loads(Path("/opt/ego2multi/workspace/others/humanego/new_skill_1118/remote_config.json").read_text())
    engine, cfg = lama(config)
    engine.config = cfg
    results = []
    for name in names:
        result = prepare(out, name, name in validation, engine)
        results.append(result)
        print(f"GPU {gpu} {name} windows={result['windows']}", flush=True)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--gpus", nargs="+", type=int, default=[0,1,2,3])
    parser.add_argument("--export-compact", type=int, metavar="WORKERS", help="Export compact pairs for distributed LaMa preprocessing")
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    split = json.loads((BASELINE/"dataset/split.json").read_text())
    reference = json.loads((SOURCE/"manifest.json").read_text())
    if split != reference["split"] or len(set(split["train"] + split["validation"])) != 50:
        raise ValueError("Recording split mismatch")
    receipts = {}
    names = split["validation"] + split["train"]
    if args.export_compact:
        with ProcessPoolExecutor(args.export_compact, mp_context=mp.get_context("fork")) as pool:
            futures = [pool.submit(prepare, args.out, name, name in split["validation"], None) for name in names]
            for future in as_completed(futures):
                receipt = future.result()
                receipts[receipt["episode"]] = receipt
                print(f"{len(receipts)}/50 {receipt['episode']}", flush=True)
    else:
        with ProcessPoolExecutor(len(args.gpus), mp_context=mp.get_context("spawn")) as pool:
            futures = [pool.submit(prepare_group, args.out, names[i::len(args.gpus)], split["validation"], gpu)
                       for i, gpu in enumerate(args.gpus)]
            for future in as_completed(futures):
                for receipt in future.result():
                    receipts[receipt["episode"]] = receipt
    right = json.loads((SCENE/"reconstruction.json").read_text())["right_realsense"]
    write_json(args.out/"manifest.json", dict(recipe=RECIPE, split=split, counts=dict(sorted(receipts.items())),
        head="data/head_left_rgb and data/head_depth_m, original ZED 13730344 recordings",
        right="MuJoCo side optical RGB and optical Z at the calibrated 640x480 camera, aligned to recorded pose/time",
        right_camera_serial=right["serial"], right_camera_sha256=right["sha256"]["extrinsics_realsense.yaml"],
        head_recordings=str(CAPTURES), body_masks=str(ACTIONS), landmark_source=str(GEOMETRY), render_source=str(SOURCE), scene=str(SCENE),
        lama_sha256=json.loads(Path("/opt/ego2multi/workspace/others/humanego/new_skill_1118/remote_config.json").read_text())["lama_sha256"],
        scene_sha256=hashlib.sha256((SCENE/"scene.xml").read_bytes()).hexdigest(),
        view_order=["recorded_head_left","rendered_fixed_right"], frame="desk_marker", horizon=50))


if __name__ == "__main__":
    main()
