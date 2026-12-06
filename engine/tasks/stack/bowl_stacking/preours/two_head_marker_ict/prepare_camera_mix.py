"""Build paired RGB-only observations over the unchanged 50 physical replay traces."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import multiprocessing as mp
from pathlib import Path
import zlib

import cv2
import h5py
import mujoco
import numpy as np

from camera_rig import LAYOUTS, REPLAN, Rig, VIEWS, moved_board
from replay_dataset import SIZE, Scene, write_json
from reconstruct import semantic_masks


def prepare(job):
    args, index, name = job
    output = args.out / (name + ".h5")
    if output.exists():
        with h5py.File(output) as f:
            if bool(f.attrs.get("moving_head",False)) != args.moving_head or f.attrs["episode"] != name:
                raise ValueError(f"Existing shard has different cameras or recording: {output}")
            np.testing.assert_array_equal(f["board_true"][1], moved_board(args.seed, index))
            return name, len(f["rows"]), int(f.attrs["frames"])
    cv2.setNumThreads(1)
    folder = args.scene or args.replay / "scene"
    scene = Scene(folder, SIZE[0])
    rig = Rig(scene, folder, args.calibration)
    try:
        with np.load(args.replay / f"trace_{index:02}.npz") as z, h5py.File(args.source/(name+".h5")) as src:
            hand_action, grasp = z["source_T_marker_grasp"], z["source_grasp_state"]
            np.testing.assert_array_equal(hand_action, src["T_marker_grasp"][:])
            np.testing.assert_array_equal(grasp, src["grasp_state"][:])
            times = z["source_head_image_timestamp_ns"]
            if args.moving_head:
                head = src["T_marker_head"][:]
                policy_k = src["K"][:]
                native_k = policy_k.copy()
                native_k[:2,2] += .375
                native_k[:2] *= 4
            valid_action = src["action_valid"][:]
            gaps = np.diff(times) / 1e9
            contiguous = (valid_action[:-1] & valid_action[1:] & (np.diff(z["frame_index"]) == 1)
                          & (gaps > 0) & (gaps <= .12))
            rows = (np.flatnonzero(np.lib.stride_tricks.sliding_window_view(contiguous, 50).all(axis=1))
                    if len(contiguous) >= 50 else np.array([], dtype=int))
            qpos = z["qpos"][:len(hand_action)]
        if len(rows) == 0:
            raise ValueError(f"No contiguous windows in {name}")
        true_boards = np.stack([np.eye(4), moved_board(args.seed, index)])
        stats = json.loads((args.calibration.parent/"config.json").read_text())["stats"]["pos"]
        mean, std = (np.asarray(stats[k], "f4") for k in ("mean", "std"))
        n, nl = len(rows), len(LAYOUTS)
        poses = np.zeros((n, 2, nl, 2, 4, 4), "f4")
        valid = np.zeros((n, 2, nl, 2), bool)
        hands = np.zeros((n, 4, 4), "f4")
        cameras = np.zeros((n, 3, 4, 4), "f4")
        ict = np.zeros((n, 2, nl, 8, 20), "f4")
        masks = np.zeros((n, 2, nl, 8), bool)
        uv = np.full((n, 2, nl, 2, 2), np.nan, "f4")
        signatures, first_prior = {}, {}
        estimates, detected_ids = [], []
        partial = output.with_suffix(".h5.partial")
        with h5py.File(partial, "w") as f:
            rgb = f.create_dataset("rgb", shape=(n,2,3,SIZE[1],SIZE[0],3), dtype="u1",
                                   chunks=(1,1,3,SIZE[1],SIZE[0],3), compression="lzf")
            for board_id, board in enumerate(true_boards):
                prior = {layout: {} for layout in LAYOUTS}
                tex = rig.table.texture_for(board)
                scene.data.qpos[:] = qpos[0]
                mujoco.mj_forward(scene.model, scene.data)
                estimate, ids = rig.calibrate(tex)
                if estimate is None:
                    raise ValueError(f"Reset RGB calibration failed in {name}/{board_id}")
                estimates.append(estimate)
                detected_ids.append(ids)
                board_from_world = np.linalg.inv(estimate)
                for j, row in enumerate(rows):
                    scene.data.qpos[:] = qpos[row]
                    mujoco.mj_forward(scene.model, scene.data)
                    if args.moving_head:
                        rig.set_moving_head(head[row], native_k, policy_k)
                    hand = rig.hand_pose(scene.data)
                    cams = rig.camera_poses(hand)
                    raw, clean = rig.capture(hand, grasp[row], range(3), tex)
                    rgb[j,board_id] = clean
                    signature = [zlib.crc32(np.stack(semantic_masks(image))) for image in raw]
                    if board_id == 0:
                        hands[j], cameras[j] = hand, cams
                        signatures[row] = signature
                    for k, (layout, views) in enumerate(LAYOUTS.items()):
                        aligned_prior = prior[layout].get(row-REPLAN)
                        if (board_id and all(signature[v] == signatures[row][v] for v in views)
                                and np.array_equal(aligned_prior, first_prior.get((layout, row-REPLAN)))):
                            obj, ok, updated = poses[j,0,k], valid[j,0,k], first_prior[layout,row]
                        else:
                            obj, ok, updated = rig.detect([raw[v] for v in views], layout, cams, aligned_prior, grasp[row])
                        poses[j,board_id,k], valid[j,board_id,k] = obj, ok
                        prior[layout][row] = updated
                        if board_id == 0:
                            first_prior[layout,row] = updated
                        tokens, mask, anchors = rig.tokens(board_from_world, hand, grasp[row], obj, ok,
                                                           cams, layout, mean, std)
                        ict[j,board_id,k], masks[j,board_id,k] = tokens, mask
                        uv[j,board_id,k,:len(views)] = anchors
            for key, data in dict(rows=rows, hand=hands, cameras=cameras, K=rig.all_k,
                                  source_actions=hand_action, source_grasp=grasp, object_poses=poses,
                                  object_valid=valid, board_true=true_boards, board_est=estimates,
                                  ict=ict, mask=masks, uv=uv).items():
                f.create_dataset(key, data=data)
            f.attrs.update(frames=len(hand_action), episode=name, trace=index, reset_tags=json.dumps(detected_ids),
                           moving_head=args.moving_head)
        partial.replace(output)
        return name, n, len(hand_action)
    finally:
        rig.close()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("replay", "source", "calibration", "out"):
        p.add_argument("--"+key, required=True, type=Path)
    p.add_argument("--workers", type=int, default=12)
    p.add_argument("--seed", type=int, default=261126)
    p.add_argument("--moving-head", action="store_true")
    p.add_argument("--scene", type=Path)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    split = json.loads((args.source/"manifest.json").read_text())["split"]
    names = split["train"] + split["validation"]
    replay = json.loads((args.replay/"summary.json").read_text())
    if [row["episode"] for row in replay["per_episode"]] != names or len(set(names)) != 50:
        raise ValueError("Recording split and physical trace order differ")
    completed = {}
    jobs = [(args, i, name) for i, name in enumerate(names)]
    with ProcessPoolExecutor(args.workers, mp_context=mp.get_context("fork")) as pool:
        futures = [pool.submit(prepare, job) for job in jobs]
        for future in as_completed(futures):
            name, windows, frames = future.result()
            completed[name] = (windows, frames)
            print(f"{len(completed)}/50 {name} windows={windows}", flush=True)
    names_for_views = ("moving_ego", *VIEWS[1:]) if args.moving_head else VIEWS
    write_json(args.out/"manifest.json", dict(split=split, layouts=LAYOUTS, views=names_for_views, seed=args.seed,
               counts=completed, records=len(completed), frames=sum(x[1] for x in completed.values()),
               replay_source=str(args.replay), calibration=str(args.calibration), source=str(args.source),
               scene=str(args.scene or args.replay/"scene"),
               train_primary="recorded moving ego" if args.moving_head else "calibrated fixed front",
               replay_successes=replay["successes"], replay_airborne=replay["sustained_airborne_grasp"]))


if __name__ == "__main__":
    main()
