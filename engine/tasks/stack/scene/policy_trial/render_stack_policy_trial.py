"""Render three paired policy rollouts beside their source recording."""

import argparse
import json
from pathlib import Path
import subprocess

import cv2
import h5py
import numpy as np

from stack_policy_env import StackRig, scene_cameras, spawn
from transport import digest, json_write


METHODS = (("single_fix", "Single FIX"), ("humanego", "HumanEgo"), ("ours", "Dual RGB-D"))
CONDITIONS = ("fixed", "moved", "fixed_screen", "fixed_black")
CONDITION_NAMES = dict(fixed="Unoccluded", moved="Moved marker", fixed_screen="Small occlusion",
                       fixed_black="Large occlusion")
WIDTH, HEIGHT, LABEL, FPS = 320, 180, 25, 15


def read_json(path):
    return json.loads(path.read_text())


def example(evaluation):
    best = None
    for severity, cond in reversed(tuple(enumerate(CONDITIONS))):
        results = [{row["episode"]: row for row in read_json(evaluation / method / cond / "trials.json")}
                   for method, _ in METHODS]
        for name in results[0]:
            rows = [result[name] for result in results]
            single, human, dual = [row["success"] for row in rows]
            score = (dual and not single, any((single, human, dual)) and not all((single, human, dual)),
                     severity, sum((single, human, dual)), sum(row["lifted"] for row in rows))
            if best is None or score > best[0]:
                best = score, cond, name, rows
    return best[1:]


def apply_patch(rgb, patch):
    if patch:
        x0, y0, x1, y1 = patch["box"]
        rgb[y0:y1, x0:x1] = patch["rgb"]
    return rgb


def nearest(times, target):
    high = int(np.searchsorted(times, target))
    if high == len(times):
        return high - 1
    if high and target - times[high - 1] < times[high] - target:
        return high - 1
    return high


def cell(array, row, column):
    top = row * (HEIGHT + LABEL) + LABEL
    left = column * WIDTH
    return array[top:top + HEIGHT, left:left + WIDTH]


def encoded_frames(path, frame_shape):
    height, width = frame_shape[:2]
    return subprocess.Popen(
        ["ffmpeg", "-nostdin", "-loglevel", "error", "-y", "-f", "rawvideo", "-pixel_format", "rgb24",
         "-video_size", f"{width}x{height}", "-framerate", str(FPS), "-i", "-", "-an",
         "-c:v", "libx264", "-threads", "2", "-preset", "fast", "-crf", "16",
         "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(path)], stdin=subprocess.PIPE)


def make_video(args, cond, name, rows, layout):
    ep = layout["source_episode"]
    directory = args.run / "replay" / ep
    assert digest(directory / "scene.xml") == layout["source_scene_sha256"]
    bank = read_json(args.run / "upload_verified.json")
    capture_source = next(row["files"]["episode.hdf5"] for row in bank["episodes"] if row["episode"] == ep)
    original = args.data / ep / "episode.hdf5"
    assert original.stat().st_size == capture_source["bytes"] and digest(original) == capture_source["sha256"]
    traces = []
    for method, _ in METHODS:
        path = args.run / "evaluation" / method / cond / (name + ".npz")
        with np.load(path, allow_pickle=False) as saved:
            traces.append((saved["qpos"], int(saved["fps"])))
    reset = rows[0]["reset"]
    for row in rows:
        assert row["reset"]["board_true"] == reset["board_true"]
        assert row["reset"]["occluder"] == reset["occluder"]
    env = StackRig(directory, scene_cameras(directory, args.calibration, args.reference_scene))
    spawn(env, layout["red_spawn_xy_m"], layout["green_spawn_xy_m"])
    env.set_board(np.asarray(reset["board_true"]))
    frame = np.full((2 * (HEIGHT + LABEL), WIDTH * 4, 3), (27, 29, 32), np.uint8)
    top_labels = ["Real capture  FIX"] + [
        f"{label}  |  {'Pass' if row['success'] else 'Fail'}" for (_, label), row in zip(METHODS, rows)]
    bottom_labels = ["Real capture  HEAD", "Right  |  audit view", "Right  |  audit view", "Right  |  RGB-D view"]
    for line, labels in enumerate((top_labels, bottom_labels)):
        for column, label in enumerate(labels):
            cv2.putText(frame, label, (column * WIDTH + 9, line * (HEIGHT + LABEL) + 17),
                        cv2.FONT_HERSHEY_SIMPLEX, .52, (236, 241, 245), 1, cv2.LINE_AA)
    video = args.out / "stack_policy_comparison.mp4"
    try:
        with h5py.File(original, "r") as capture, encoded_frames(video, frame.shape) as encoder:
            capture_rows = [json.loads(row) for row in capture["frames"]]
            stamps = np.array([item["head"]["image_timestamp_ns"] for item in capture_rows], dtype=np.int64)
            camera_time = (stamps - stamps[0]) / 1e9
            duration = max(camera_time[-1], *(len(trace) / rate for trace, rate in traces))
            total = int(np.ceil(FPS * duration))
            for index in range(total):
                sec = index / FPS
                source_row = nearest(camera_time, sec)
                for row, role in enumerate(("fix", "head")):
                    raw = capture[f"data/{role}_left_rgb"][source_row]
                    cell(frame, row, 0)[:] = cv2.resize(raw, (WIDTH, HEIGHT), interpolation=cv2.INTER_AREA)
                for column, (qpos, rate) in enumerate(traces, 1):
                    env.set_qpos(qpos[min(len(qpos) - 1, round(sec * rate))])
                    env.front.update_scene(env.data, camera="head")
                    front = env.front.render().copy()
                    cell(frame, 0, column)[:] = apply_patch(front, reset["occluder"])
                    env.right.update_scene(env.data, camera="side")
                    side = cv2.resize(env.right.render(), (240, HEIGHT), interpolation=cv2.INTER_AREA)
                    tile = cell(frame, 1, column)
                    tile[:] = 0
                    tile[:, 40:280] = side
                encoder.stdin.write(frame.tobytes())
            encoder.stdin.close()
            if encoder.wait():
                raise RuntimeError("Could not encode the policy comparison")
    finally:
        env.close()
    return dict(file=video.name, frames=total, fps=FPS, capture_episode=ep, capture_sha256=capture_source["sha256"],
                condition=cond, condition_name=CONDITION_NAMES[cond], test_layout=name,
                outcomes={method: row["success"] for (method, _), row in zip(METHODS, rows)},
                clip_alignment="Each sequence starts at its own elapsed time zero; real clip is the source example.",
                sha256=digest(video))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "run", "calibration", "reference-scene", "out"):
        parser.add_argument("--" + name, required=True, type=Path)
    args = parser.parse_args()
    cv2.setNumThreads(1)
    args.out.mkdir(parents=True, exist_ok=True)
    evaluation = args.run / "evaluation"
    condition, name, rows = example(evaluation)
    placements = read_json(evaluation / "placements.json")["placements"]
    layout = next(row for row in placements if row["id"] == name)
    manifest = make_video(args, condition, name, rows, layout)
    json_write(args.out / "visual_comparison.json", manifest)
    print(json.dumps(manifest, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
