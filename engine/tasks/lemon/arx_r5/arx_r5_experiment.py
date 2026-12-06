"""Run the native-arm benchmark with the ARX R5 model used in the paper figure."""
import argparse
import importlib
from pathlib import Path
import sys

from eval_embodiment import ROBOTS
from embodiment_scene import Robot


def register_arx_r5(model, mount_xyz=None, mount_yaw_deg=None, reverse_jaws=False):
    pinch_frames = ("left_pad", "right_pad")
    ROBOTS["arx_r5"] = Robot(
        xml=str(model.resolve(strict=True)),
        base="base_link",
        wrist="link6",
        forward=(1, 0, 0),
        jaws=("link7", "link8"),
        arm=tuple(f"joint{i}" for i in range(1, 7)),
        grip="gripper_joint",
        opening=(0.044, 0.0),
        pinch_frames=pinch_frames[::-1] if reverse_jaws else pinch_frames,
        mount_xyz=mount_xyz,
        mount_yaw_deg=mount_yaw_deg,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arx-model", type=Path, required=True)
    parser.add_argument("--mount-xyz", type=float, nargs=3)
    parser.add_argument("--mount-yaw-deg", type=float)
    parser.add_argument("--reverse-jaws", action="store_true")
    parser.add_argument("entry", choices=("replay_embodiment", "eval_embodiment", "eval_humanego_paper"))
    parser.add_argument("benchmark_args", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    register_arx_r5(args.arx_model, args.mount_xyz, args.mount_yaw_deg, args.reverse_jaws)
    sys.argv = [args.entry, "--robot", "arx_r5", *args.benchmark_args]
    importlib.import_module(args.entry).main()


if __name__ == "__main__":
    main()
