"""Freeze paired, policy-independent MuJoCo layouts for the red-block comparison."""
import argparse
import hashlib
import json
from pathlib import Path

import mujoco
import numpy as np

from replay_block import BlockScene, BlockTrial


SEED = 5261201
PER_CAPTURE = 20
MIN_RED_SEPARATION_M = .004
RED_SHIFT_M = .028
BOWL_SHIFT_M = .018


def locate(roots, episode):
    matches = [root/episode for root in roots if (root/episode/"trace.npz").is_file()]
    if len(matches) != 1:
        raise ValueError(f"Expected one source scene for {episode}, found {matches}")
    return matches[0]


def initial_hand(env, directory):
    data = mujoco.MjData(env.model)
    with np.load(directory/"trace.npz", allow_pickle=False) as trace:
        data.qpos[:] = trace["qpos"][0]
    mujoco.mj_forward(env.model, data)
    return env.hand_pose(data)


def set_spawn(env, red_xy, bowl_xy):
    for name, xy in (("red", red_xy), ("bowl", bowl_xy)):
        address = env.model.joint(name+"_free").qposadr[0]
        env.model.qpos0[address:address+2] = xy
        env.meta[name+"_xyz_m"][:2] = xy
    env.ring = np.asarray(bowl_xy).copy()


def trial_plan(args, manifest):
    roots = args.old, args.new
    test = manifest["held_out"]
    if len(test) != 5 or any(set(test) & set(values) for values in manifest["splits"].values()):
        raise ValueError("Expected the original disjoint five-capture holdout")
    if args.placements is None:
        if args.trial_start or args.trial_stop is not None:
            raise ValueError("An explicit trial range requires a placement manifest")
        return [(i, name, locate(roots,name), None) for i,name in enumerate(test)]
    bank = json.loads(args.placements.read_text())
    rows = bank["placements"]
    if (len(rows) != 100 or bank["source_captures"] != test
            or [r["index"] for r in rows] != list(range(len(rows)))
            or any(r["source_episode"] not in test for r in rows)):
        raise ValueError("The 100 placements do not match the frozen holdout")
    start = args.trial_start
    stop = args.trial_stop if args.trial_stop is not None else len(rows)
    if not 0 <= start < stop <= len(rows):
        raise ValueError(f"Invalid trial range {start}:{stop}")
    return [(r["index"],r["id"],locate(roots,r["source_episode"]),r) for r in rows[start:stop]]


def add_placement_args(parser):
    parser.add_argument("--placements", type=Path)
    parser.add_argument("--trial-start", type=int, default=0)
    parser.add_argument("--trial-stop", type=int)


def file_sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream,"sha256").hexdigest()


def generate(args):
    roots = args.old, args.new
    m = json.loads(args.manifest.read_text())
    receipts = json.loads((args.manifest.parent/"receipts.json").read_text())
    split_keys = set(m["splits"]["train"]+m["splits"]["validation"])
    if len(m["held_out"]) != 5 or len(split_keys) != 384 or split_keys != set(receipts):
        raise ValueError("Expected the matched replay split and holdout captures")
    train_val = []
    for row in receipts.values():
        if row["episode"] in m["held_out"]:
            raise ValueError("A holdout capture appears in a training or validation receipt")
        position = row.get("initial_red_xyz_m")
        if position is None:
            scene = locate(roots,row["episode"])
            position = json.loads((scene/"reconstruction.json").read_text())["red_xyz_m"]
        train_val.append(position[:2])
    train_val = np.asarray(train_val)
    source_meta = {
        ep:json.loads((locate(roots,ep)/"reconstruction.json").read_text()) for ep in m["held_out"]
    }
    previous = [meta["red_xyz_m"][:2] for meta in source_meta.values()]
    result = []
    rng = np.random.default_rng(SEED)
    for episode in m["held_out"]:
        directory = locate(roots,episode)
        env = BlockScene(directory)
        try:
            if env.meta["stacked"]:
                raise ValueError("This suite preserves the original tabletop cube starts")
            arm = initial_hand(env,directory)
            red = np.array(source_meta[episode]["red_xyz_m"][:2])
            bowl = np.array(source_meta[episode]["bowl_xyz_m"][:2])
            n = 0
            for _ in range(3000):
                red_xy = red+rng.uniform(-RED_SHIFT_M,RED_SHIFT_M,2)
                bowl_xy = bowl+rng.uniform(-BOWL_SHIFT_M,BOWL_SHIFT_M,2)
                nearest = lambda points, xy: np.min(np.linalg.norm(np.asarray(points)-xy,axis=1))
                if min(nearest(train_val, red_xy),nearest(previous, red_xy)) < MIN_RED_SEPARATION_M:
                    continue
                set_spawn(env,red_xy,bowl_xy)
                index = len(result)
                try:
                    trial = BlockTrial(env,index,arm)
                except ValueError as error:
                    if "Unstable spawn" not in str(error):
                        raise
                    continue
                bowl_settled = trial.data.body("bowl_body").xpos.copy()
                if (np.linalg.norm(bowl_settled[:2]-bowl_xy) > .005
                        or np.linalg.norm(trial.data.joint("bowl_free").qvel[:3]) > .02
                        or trial.data.warning.number.any()):
                    continue
                measured = nearest(train_val, trial.settled[:2])
                if min(measured,nearest(previous,trial.settled[:2])) < MIN_RED_SEPARATION_M:
                    continue
                row = dict(index=index,id=f"red_{index:03}",source_episode=episode,
                           source_scene_sha256=file_sha(directory/"scene.xml"),
                           red_spawn_xy_m=red_xy.tolist(),bowl_spawn_xy_m=bowl_xy.tolist(),
                           red_settled_xyz_m=trial.settled.tolist(),bowl_settled_xyz_m=bowl_settled.tolist(),
                           nearest_train_or_val_red_mm=float(measured*1000))
                result.append(row)
                previous.append(trial.settled[:2].tolist())
                n += 1
                if n == PER_CAPTURE:
                    break
            if n != PER_CAPTURE:
                raise ValueError(f"Only {n} physically stable layouts from {episode}")
        finally:
            env.close()
    data = dict(seed=SEED,source_captures=m["held_out"],captures_total=len(m["held_out"]),
                cases_per_capture=PER_CAPTURE,condition_bank="paired",
                red_shift_halfwidth_mm=RED_SHIFT_M*1000,bowl_shift_halfwidth_mm=BOWL_SHIFT_M*1000,
                minimum_cube_distance_mm=MIN_RED_SEPARATION_M*1000,
                training_and_validation_starts=len(train_val),manifest_sha256=file_sha(args.manifest),
                acceptance="stable physical spawn before any policy observation or action",
                placements=result)
    args.out.parent.mkdir(parents=True,exist_ok=True)
    with args.out.open("x") as stream:
        json.dump(data,stream,indent=2,allow_nan=False)
        stream.write("\n")
    print(dict(placements=len(result),training_and_validation_starts=len(train_val),
               nearest_red_mm=min(r["nearest_train_or_val_red_mm"] for r in result)),flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("old","new","manifest","out"):
        parser.add_argument("--"+key,type=Path,required=True)
    generate(parser.parse_args())
