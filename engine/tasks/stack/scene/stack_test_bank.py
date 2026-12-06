"""Freeze policy-independent paired layouts derived from the three held-out recordings."""
import argparse
import json
from pathlib import Path

import mujoco
import numpy as np

from stack_physics import StackScene, StackTrial
from stack_policy_env import spawn
from transport import digest, json_write

CASES_PER_CAPTURE = 10


def initial_hand(env, directory):
    data = mujoco.MjData(env.model)
    with np.load(directory / "trace.npz", allow_pickle=False) as trace:
        data.qpos[:] = trace["qpos"][0]
    mujoco.mj_forward(env.model, data)
    return env.hand_pose(data)


def set_spawn(env, red_xy, green_xy):
    spawn(env, red_xy, green_xy)


def trial_plan(args, manifest):
    test = manifest["held_out"]
    bank = json.loads(args.placements.read_text())
    if bank["source_captures"] != test or bank["manifest_sha256"] != digest(args.manifest):
        raise ValueError("Evaluation placements differ from the frozen comparison split")
    layouts = bank["placements"]
    return [(row["index"], row["id"], args.replay / row["source_episode"], row) for row in layouts]


def add_placement_args(parser):
    parser.add_argument("--placements", type=Path, required=True)


def generate(args):
    manifest = json.loads(args.manifest.read_text())
    receipts = json.loads((args.manifest.parent / "receipts.json").read_text())
    test = manifest["held_out"]
    if set(test) & {row["source_episode"] for row in receipts.values()}:
        raise ValueError("Held-out source recordings leaked into training")
    train = np.array([np.r_[r["initial_red_xyz_m"][:2], r["initial_green_xyz_m"][:2]]
                      for r in receipts.values()])
    rng = np.random.default_rng(5261201)
    layouts = []
    used = []
    for name in test:
        directory = args.replay / name
        env = StackScene(directory)
        try:
            arm = initial_hand(env, directory)
            center = {color: np.asarray(env.meta[color + "_xyz_m"][:2]) for color in ("red", "green")}
            taken = 0
            for _ in range(2000):
                red = center["red"] + rng.uniform(-.028, .028, 2)
                green = center["green"] + rng.uniform(-.018, .018, 2)
                pair = np.r_[red, green]
                distance = float(np.min(np.linalg.norm(train - pair, axis=1)))
                if distance < .004 or any(np.linalg.norm(old - pair) < .004 for old in used):
                    continue
                set_spawn(env, red, green)
                index = len(layouts)
                try:
                    trial = StackTrial(env, index, arm)
                except ValueError as err:
                    if not str(err).startswith("Unstable spawn"):
                        raise
                    continue
                support = trial.data.body("green_body").xpos.copy()
                if (np.linalg.norm(support[:2] - green) > .005 or trial.data.warning.number.any()
                        or np.linalg.norm(trial.data.joint("green_free").qvel[:3]) > .02):
                    continue
                layouts.append(dict(index=index, id=f"stack_{index:03}", source_episode=name,
                                    source_scene_sha256=digest(directory / "scene.xml"),
                                    red_spawn_xy_m=red.tolist(), green_spawn_xy_m=green.tolist(),
                                    red_settled_xyz_m=trial.settled.tolist(),
                                    green_settled_xyz_m=support.tolist(),
                                    nearest_training_pair_mm=1000 * distance))
                used.append(pair)
                taken += 1
                if taken == CASES_PER_CAPTURE:
                    break
            if taken != CASES_PER_CAPTURE:
                raise RuntimeError(f"Found only {taken} valid layout placements for held-out capture {name}")
        finally:
            env.close()
    args.out.parent.mkdir(exist_ok=True, parents=True)
    json_write(args.out, dict(seed=5261201, source_captures=test, placements=layouts,
                              manifest_sha256=digest(args.manifest)))
    print(f"{len(layouts)} paired evaluation layouts", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("replay", "manifest", "out"):
        parser.add_argument("--" + key, type=Path, required=True)
    generate(parser.parse_args())
