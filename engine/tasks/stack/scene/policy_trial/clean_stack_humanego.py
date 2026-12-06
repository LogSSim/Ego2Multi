"""Remove the captured hand while retaining both blocks on each training frame."""
import argparse
import json

from stack_trial_inputs import training_replays
from pathlib import Path

import cv2
import clean_observations as legacy
from preprocess.EmbodimentCleanRGB import CleanRGBConfig


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("data", "out", "cache"):
        p.add_argument("--" + key, type=Path, required=True)
    p.add_argument("--shards", type=int, required=True)
    p.add_argument("--shard", type=int, required=True)
    p.add_argument("--allow-below-replay-threshold", action="store_true")
    args = p.parse_args()
    cv2.setNumThreads(1)
    base = args.out
    replay = training_replays(base, allow_below_threshold=args.allow_below_replay_threshold)
    split = json.loads((base / "split.json").read_text())
    inventory = json.loads((base / "transfer" / "inventory.json").read_text())["episodes"]
    qualified = {row["episode"] for row in replay["results"] if row["success"]}
    names = [name for name in split["train"] + split["validation"] if name in qualified]
    if not 0 <= args.shard < args.shards:
        raise ValueError("Invalid clean-frame partition")
    legacy.CONFIG = CleanRGBConfig(protected_object_prompt=
        "red cube . green cube . red block . green block . blue cup . yellow lemon . grapes . AprilTag .")
    (base / "visual").mkdir(exist_ok=True)
    args.preview = False
    engine = legacy.image_engine(args.cache, lama_cpu=True)
    for name in names[args.shard::args.shards]:
        legacy.clean_episode(engine, args, name, inventory[name], base / "transfer" / f"{name}.verified.json")


if __name__ == "__main__":
    main()
