"""Show a matched held-out replay on ALOHA and R5 beside the original HEAD capture."""

import argparse
import json
from pathlib import Path

import cv2
import h5py
import mujoco
import numpy as np

from arx_r5 import register
from native_stack import NativeStackRig, load
from render_stack_policy_trial import FPS, HEIGHT, WIDTH, LABEL, apply_patch, cell, encoded_frames, nearest
from stack_policy_env import scene_cameras
from transport import digest, json_write


def trials(work, robot):
    folder = work / f"evaluation/{robot}/ours/fixed_black"
    path = folder / "trials.json"
    if not path.is_file():
        path = folder / "partial_trials.json"
    return folder, {r["episode"]: r for r in load(path)}


def load_replay(args, candidate, model_bank, robot, data_dir, rows):
    episode = candidate["source_episode"]
    reconstruction = args.source / "replay" / episode
    setup = load(model_bank)["native_models"][robot][episode]
    binary = model_bank.parent / setup["native_model"]
    assert digest(binary) == setup["native_model_sha256"]
    assert digest(reconstruction / "scene.xml") == setup["source_scene_sha256"]
    result = rows[candidate["id"]]
    trace = data_dir / (candidate["id"] + ".npz")
    assert digest(trace) == result["trace_sha256"]
    with np.load(trace, allow_pickle=False) as data:
        qpos = data["qpos"]
        fps = int(data["fps"])
    model = mujoco.MjModel.from_binary_path(str(binary))
    rig = NativeStackRig(reconstruction, robot, model,
                         scene_cameras(reconstruction, args.calibration, args.reference_scene))
    rig.set_texture(rig.fixed_texture)
    return rig, qpos, fps, result


def main(args):
    register(args.r5_assets)
    previous, aloha, r5 = args.left, args.run / "aloha2", args.run / "arx_r5"
    trials_old, trials_new, trials_r5 = [trials(folder, robot) for folder, robot in
                                       ((previous, "aloha2"), (aloha, "aloha2"), (r5, "arx_r5"))]
    bank = previous / "placements.json"
    cases = {c["id"]: c for c in load(bank)["placements"]}
    eligible = [key for key in cases if key in trials_old[1] and key in trials_new[1] and key in trials_r5[1]
                and trials_new[1][key]["success"] and trials_r5[1][key]["success"]]
    if not eligible:
        raise ValueError("No common successful dual-view case has completed for both robots")
    case = cases[next((key for key in eligible if not trials_old[1][key]["success"]), eligible[0])]
    episode = case["source_episode"]
    capture_receipt = next(r["files"]["episode.hdf5"]
                           for r in load(args.source / "upload_verified.json")["episodes"] if r["episode"] == episode)
    capture_path = args.data / episode / "episode.hdf5"
    assert capture_path.stat().st_size == capture_receipt["bytes"] and digest(capture_path) == capture_receipt["sha256"]
    args.out.mkdir(parents=True, exist_ok=True)
    path = args.out / "native_adaptation_comparison.mp4"
    height = HEIGHT + LABEL
    panels = np.full((height + height % 2, 4 * WIDTH, 3), (27, 29, 32), np.uint8)
    models = []
    labels = ("Real capture | HEAD", "ALOHA left | Before", "ALOHA left | Adapted", "ARX R5 | Original policy")
    columns = ((bank, "aloha2", trials_old), (bank, "aloha2", trials_new),
               (r5 / "placements.json", "arx_r5", trials_r5))
    try:
        for bank_file, robot, (folder, rows) in columns:
            models.append(load_replay(args, case, bank_file, robot, folder, rows))
        assert models[0][3]["reset"]["occluder"] == models[1][3]["reset"]["occluder"] == models[2][3]["reset"]["occluder"]
        for col, name in enumerate(labels):
            result = (" | PASS" if models[col - 1][3]["success"] else " | FAIL") if col else ""
            cv2.putText(panels, name + result, (col * WIDTH + 9, 17), cv2.FONT_HERSHEY_SIMPLEX,
                        .50, (235, 240, 243), 1, cv2.LINE_AA)
        with h5py.File(capture_path, "r") as capture, encoded_frames(path, panels.shape) as encoder:
            times = np.array([json.loads(row)["head"]["image_timestamp_ns"] for row in capture["frames"]])
            times = (times - times[0]) / 1e9
            length = int(np.ceil(FPS * max(times[-1], *((len(qpos) - 1) / rate for _, qpos, rate, _ in models))))
            for i in range(length):
                seconds = i / FPS
                row = nearest(times, seconds)
                rgb = capture["data/head_left_rgb"][row]
                cell(panels, 0, 0)[:] = cv2.resize(rgb, (WIDTH, HEIGHT), interpolation=cv2.INTER_AREA)
                for col, (rig, poses, fps, result) in enumerate(models, 1):
                    rig.set_qpos(poses[min(len(poses) - 1, round(seconds * fps))])
                    rig.right.update_scene(rig.data, camera="side")
                    rig.front.update_scene(rig.data, camera="head")
                    side = cv2.resize(rig.right.render(), (240, HEIGHT), interpolation=cv2.INTER_AREA)
                    front = apply_patch(rig.front.render().copy(), result["reset"]["occluder"])
                    target = cell(panels, 0, col)
                    target[:] = 18
                    target[:, 40:280] = side
                    target[4:49, 236:316] = cv2.resize(front, (80, 45), interpolation=cv2.INTER_AREA)
                encoder.stdin.write(panels.tobytes())
            encoder.stdin.close()
            if encoder.wait():
                raise RuntimeError("Could not encode the real and simulated comparison")
    finally:
        for rig, *_ in models:
            rig.close()
    evidence = dict(file=path.name, case=case["id"], source_capture=episode, frames=length, fps=FPS,
                    condition="fixed_black", method="ours",
                    outcomes=dict(zip(("ALOHA_original", "ALOHA_adapted", "ARX_R5"),
                                      (m[3]["success"] for m in models), strict=True)),
                    source_sha256=capture_receipt["sha256"], sha256=digest(path))
    json_write(args.out / "comparison_media.json", evidence)
    print(json.dumps(evidence), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("data", "source", "left", "run", "out", "calibration", "reference-scene", "r5-assets"):
        parser.add_argument("--" + key, required=True, type=Path)
    cv2.setNumThreads(1)
    main(parser.parse_args())
