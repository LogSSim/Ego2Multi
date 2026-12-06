"""Compare original and left-only ALOHA rollouts beside the source capture."""

import argparse
import json
from pathlib import Path

import cv2
import h5py
import mujoco
import numpy as np

from native_stack import NativeStackRig, load
from render_stack_policy_trial import FPS, WIDTH, HEIGHT, LABEL, apply_patch, cell, encoded_frames, nearest
from stack_policy_env import scene_cameras
from transport import digest, json_write


def load_replay(args, run, case):
    ep = case["source_episode"]
    folder = args.source / "replay" / ep
    bank = load(run / "placements.json")
    specification = bank["native_models"]["aloha2"][ep]
    binary = run / specification["native_model"]
    assert digest(binary) == specification["native_model_sha256"]
    assert digest(folder / "scene.xml") == specification["source_scene_sha256"]
    results = run / "evaluation/aloha2/ours/fixed_black"
    recorded = results / "trials.json"
    rows = load(recorded if recorded.is_file() else results / "partial_trials.json")
    result = next(row for row in rows if row["episode"] == case["id"])
    trace = results / (case["id"] + ".npz")
    assert digest(trace) == result["trace_sha256"]
    with np.load(trace, allow_pickle=False) as saved:
        qpos, fps = saved["qpos"], int(saved["fps"])
    rig = NativeStackRig(folder, "aloha2", mujoco.MjModel.from_binary_path(str(binary)),
                         scene_cameras(folder, args.calibration, args.reference_scene))
    rig.set_texture(rig.fixed_texture)
    return rig, qpos, fps, result


def render(args):
    bank = load(args.run / "placements.json")
    case = next(row for row in bank["placements"] if row["id"] == args.case)
    ep = case["source_episode"]
    upload = load(args.source / "upload_verified.json")
    receipt = next(row["files"]["episode.hdf5"] for row in upload["episodes"] if row["episode"] == ep)
    capture_file = args.data / ep / "episode.hdf5"
    assert capture_file.stat().st_size == receipt["bytes"] and digest(capture_file) == receipt["sha256"]
    args.out.mkdir(parents=True, exist_ok=True)
    path = args.out / "aloha_left_comparison.mp4"
    panel = np.full((2 * (HEIGHT + LABEL), WIDTH * 3, 3), (27, 29, 32), dtype=np.uint8)

    def label(row, col, text):
        cv2.putText(panel, text, (col * WIDTH + 9, row * (HEIGHT + LABEL) + 17),
                    cv2.FONT_HERSHEY_SIMPLEX, .52, (235, 240, 243), 1, cv2.LINE_AA)

    label(0, 0, "Real capture  FIX")
    label(1, 0, "Real capture  HEAD")
    replays = []
    try:
        for i, (run, title) in enumerate(((args.prior, "Both arms"), (args.run, "Left arm only")), start=1):
            record = load_replay(args, run, case)
            replays.append(record)
            outcome = "Pass" if record[3]["success"] else "Fail"
            label(0, i, f"{title}  |  FIX  |  {outcome}")
            label(1, i, f"{title}  |  Right RGB-D view")
        assert replays[0][3]["reset"]["occluder"] == replays[1][3]["reset"]["occluder"]
        with h5py.File(capture_file, "r") as capture, encoded_frames(path, panel.shape) as encoder:
            stamps = np.asarray([json.loads(row)["head"]["image_timestamp_ns"] for row in capture["frames"]])
            times = (stamps - stamps[0]) / 1e9
            duration = max(times[-1], *(len(qpos) / rate for _, qpos, rate, _ in replays))
            frames = int(np.ceil(FPS * duration))
            for index in range(frames):
                elapsed = index / FPS
                source_row = nearest(times, elapsed)
                for i, role in enumerate(("fix", "head")):
                    original = capture[f"data/{role}_left_rgb"][source_row]
                    cell(panel, i, 0)[:] = cv2.resize(original, (WIDTH, HEIGHT), interpolation=cv2.INTER_AREA)
                for i, (rig, qpos, rate, result) in enumerate(replays, start=1):
                    rig.set_qpos(qpos[min(len(qpos) - 1, round(elapsed * rate))])
                    rig.front.update_scene(rig.data, camera="head")
                    cell(panel, 0, i)[:] = apply_patch(rig.front.render().copy(), result["reset"]["occluder"])
                    rig.right.update_scene(rig.data, camera="side")
                    right = cv2.resize(rig.right.render(), (240, HEIGHT), interpolation=cv2.INTER_AREA)
                    target = cell(panel, 1, i)
                    target[:] = 18
                    target[:, 40:280] = right
                encoder.stdin.write(panel.tobytes())
            encoder.stdin.close()
            if encoder.wait():
                raise RuntimeError("Comparison video encoding failed")
    finally:
        for rig, *_ in replays:
            rig.close()
    result = dict(file=path.name, frames=frames, fps=FPS, case=case["id"], source_capture=ep,
                  condition="fixed_black", method="ours",
                  both_arms_success=replays[0][3]["success"], left_only_success=replays[1][3]["success"],
                  source_sha256=receipt["sha256"], sha256=digest(path))
    json_write(args.out / "comparison_media.json", result)
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("data", "run", "prior", "source", "out", "calibration", "reference-scene"):
        parser.add_argument("--" + key, required=True, type=Path)
    parser.add_argument("--case", default="stack100_000")
    cv2.setNumThreads(1)
    render(parser.parse_args())
