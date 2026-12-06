"""Compare the four native bodies on one frozen case beside the original footage."""

import argparse
import json
from pathlib import Path

import cv2
import h5py
import mujoco
import numpy as np

from native_stack import NativeStackRig, load
from render_stack_policy_trial import FPS, WIDTH, HEIGHT, LABEL, cell, encoded_frames, nearest, apply_patch
from stack_policy_env import scene_cameras
from transport import digest, json_write


BODIES = (("xarm7", "xArm7"), ("aloha2", "ALOHA 2 left"), ("panda", "Franka Panda"), ("ur5e", "UR5e + 2F-85"))


def load_native(args, bank, case, robot):
    ep = case["source_episode"]
    source_scene = args.source / "replay" / ep
    setup = bank["native_models"][robot][ep]
    model_path = args.run / setup["native_model"]
    if digest(source_scene / "scene.xml") != setup["source_scene_sha256"] or digest(model_path) != setup["native_model_sha256"]:
        raise ValueError(f"Native scene changed for {robot}")
    data = args.run / "evaluation" / robot / "ours" / "fixed_black"
    final = data / "trials.json"
    rows = load(final if final.is_file() else data / "partial_trials.json")
    result = next(row for row in rows if row["episode"] == case["id"])
    path = data / (case["id"] + ".npz")
    if digest(path) != result["trace_sha256"]:
        raise ValueError(f"Native trace changed for {robot}")
    with np.load(path, allow_pickle=False) as saved:
        qpos, fps = saved["qpos"], int(saved["fps"])
    rig = NativeStackRig(source_scene, robot, mujoco.MjModel.from_binary_path(str(model_path)),
                         scene_cameras(source_scene, args.calibration, args.reference_scene))
    rig.set_texture(rig.fixed_texture)
    return rig, qpos, fps, result


def video(args):
    bank = load(args.run / "placements.json")
    case = next(row for row in bank["placements"] if row["id"] == args.case)
    ep = case["source_episode"]
    upload = load(args.source / "upload_verified.json")
    raw = args.data / ep / "episode.hdf5"
    capture_receipt = next(row["files"]["episode.hdf5"] for row in upload["episodes"] if row["episode"] == ep)
    assert raw.stat().st_size == capture_receipt["bytes"] and digest(raw) == capture_receipt["sha256"]
    args.out.mkdir(parents=True, exist_ok=True)
    clip = args.out / "native_stack_comparison.mp4"
    drivers = []
    panel = np.full((2 * (HEIGHT + LABEL), WIDTH * 3, 3), (27, 29, 32), dtype=np.uint8)

    def label(row, col, text):
        cv2.putText(panel, text, (col * WIDTH + 9, row * (HEIGHT + LABEL) + 17),
                    cv2.FONT_HERSHEY_SIMPLEX, .52, (235, 240, 243), 1, cv2.LINE_AA)

    label(0, 0, "Real capture  FIX")
    label(1, 0, "Real capture  HEAD")
    try:
        for i, (name, title) in enumerate(BODIES):
            rig, qpos, fps, result = load_native(args, bank, case, name)
            drivers.append((rig, qpos, fps, result))
            label(i // 2, 1 + i % 2, f"{title}  |  {'Pass' if result['success'] else 'Fail'}")
        with h5py.File(raw, "r") as capture, encoded_frames(clip, panel.shape) as encoder:
            times = np.asarray([json.loads(row)["head"]["image_timestamp_ns"]
                                for row in capture["frames"]], dtype=np.int64)
            times = (times - times[0]) / 1e9
            seconds = max(times[-1], *(len(qpos) / rate for _, qpos, rate, _ in drivers))
            frames = int(np.ceil(FPS * seconds))
            for f in range(frames):
                elapsed = f / FPS
                source_row = nearest(times, elapsed)
                for row, role in enumerate(("fix", "head")):
                    image = capture[f"data/{role}_left_rgb"][source_row]
                    cell(panel, row, 0)[:] = cv2.resize(image, (WIDTH, HEIGHT), interpolation=cv2.INTER_AREA)
                for i, (rig, qpos, rate, result) in enumerate(drivers):
                    state = qpos[min(len(qpos) - 1, round(elapsed * rate))]
                    rig.set_qpos(state)
                    rig.right.update_scene(rig.data, camera="side")
                    image = cv2.resize(rig.right.render(), (240, HEIGHT), interpolation=cv2.INTER_AREA)
                    target = cell(panel, i // 2, 1 + i % 2)
                    target[:] = 18
                    target[:, 40:280] = image
                    # The inset shows the corresponding obstructed front image.
                    rig.front.update_scene(rig.data, camera="head")
                    front = apply_patch(rig.front.render().copy(), result["reset"]["occluder"])
                    target[4:49, 236:316] = cv2.resize(front, (80, 45), interpolation=cv2.INTER_AREA)
                encoder.stdin.write(panel.tobytes())
            encoder.stdin.close()
            if encoder.wait():
                raise RuntimeError("Could not encode native comparison")
    finally:
        for rig, _, _, _ in drivers:
            rig.close()
    output = dict(file=clip.name, condition="fixed_black", method="ours", case=case["id"],
                  prior_layout=case.get("prior_layout"), source_capture=ep, frames=frames, fps=FPS,
                  outcomes={name: driver[3]["success"] for (name, _), driver in zip(BODIES, drivers)},
                  source_hdf5_sha256=capture_receipt["sha256"], sha256=digest(clip))
    json_write(args.out / "comparison_media.json", output)
    print(json.dumps(output), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("data", "run", "source", "out", "calibration", "reference-scene"):
        parser.add_argument("--" + field, required=True, type=Path)
    parser.add_argument("--case", default="stack100_000")
    cv2.setNumThreads(1)
    video(parser.parse_args())
