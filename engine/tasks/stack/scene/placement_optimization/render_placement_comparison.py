"""Make a frame-locked capture, original replay, and adjusted replay comparison."""

import argparse
import json
from pathlib import Path
import subprocess

import cv2
import mujoco
import numpy as np

from model import camera_gl
from transport import digest, json_write


WIDTH, HEIGHT, LABEL = 640, 360, 24
FPS = 15


def checked_trace(folder, result):
    path = folder / "trace.npz"
    if digest(path) != result["trace_sha256"] or digest(folder / "scene.xml") != result["scene_xml_sha256"]:
        raise ValueError(f"Replay files changed for {folder}")
    with np.load(path, allow_pickle=False) as saved:
        start, stop = result["first_source_row"], result["exclusive_stop_row"]
        return (saved["source_frames"][start:stop], saved["source_timestamps_ns"][start:stop],
                saved["qpos"][:stop - start], saved["source_grasp_state"][start:stop])


def render_video(destination, old_video, qpos, head_poses, model):
    capture = cv2.VideoCapture(str(old_video))
    if not capture.isOpened():
        raise OSError(f"Cannot read {old_video}")
    data = mujoco.MjData(model)
    camera = model.camera("head")
    size = (WIDTH * 3, 2 * (HEIGHT + LABEL))
    frame = np.full((size[1], size[0], 3), (27, 29, 32), np.uint8)
    for row, role in enumerate(("HEAD", "FIX")):
        for col, title in enumerate(("Real capture", "Original replay", "Adjusted release")):
            cv2.putText(frame, f"{role}  {title}", (col * WIDTH + 10, row * (HEIGHT + LABEL) + 17),
                        cv2.FONT_HERSHEY_SIMPLEX, .62, (235, 239, 244), 1, cv2.LINE_AA)
    ffmpeg = ["ffmpeg", "-nostdin", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24",
              "-s", f"{size[0]}x{size[1]}", "-r", str(FPS), "-i", "-", "-an", "-c:v", "libx264",
              "-threads", "2", "-preset", "fast", "-crf", "16", "-pix_fmt", "yuv420p",
              "-movflags", "+faststart", str(destination)]
    try:
        with mujoco.Renderer(model, height=HEIGHT, width=WIDTH) as renderer:
            with subprocess.Popen(ffmpeg, stdin=subprocess.PIPE) as process:
                for state, head in zip(qpos, head_poses, strict=True):
                    ok, sample = capture.read()
                    if not ok or sample.shape != (size[1], 2 * WIDTH, 3):
                        raise ValueError("The aligned capture and original replay video ended early or changed size")
                    data.qpos[:] = state
                    camera.pos[:], camera.quat[:] = camera_gl(head)
                    mujoco.mj_forward(model, data)
                    for row, role in enumerate(("head", "fix")):
                        y = row * (HEIGHT + LABEL) + LABEL
                        frame[y:y + HEIGHT, :2 * WIDTH] = sample[y:y + HEIGHT, :, ::-1]
                        renderer.update_scene(data, camera=role)
                        frame[y:y + HEIGHT, 2 * WIDTH:] = renderer.render()
                    process.stdin.write(frame.tobytes())
                if capture.read()[0]:
                    raise ValueError("The original comparison has extra frames")
                process.stdin.close()
                if process.wait() != 0:
                    raise RuntimeError("Comparison video encoding failed")
    finally:
        capture.release()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "variant", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--episode", required=True)
    args = parser.parse_args()
    cv2.setNumThreads(1)
    args.out.mkdir(parents=True, exist_ok=True)
    base = args.source / "replay" / args.episode
    adjusted = args.variant / "replay" / args.episode
    before = json.loads((base / "result.json").read_text())
    after = json.loads((adjusted / "result.json").read_text())
    ids, stamps, original_qpos, grasp = checked_trace(base, before)
    new_ids, new_stamps, qpos, new_grasp = checked_trace(adjusted, after)
    assert before["scene_xml_sha256"] == after["scene_xml_sha256"]
    for a, b in ((ids, new_ids), (stamps, new_stamps), (grasp, new_grasp)):
        np.testing.assert_array_equal(a, b)
    root = args.source / "view_comparison"
    clip = next(c for c in json.loads((root / "comparison_manifest.json").read_text())["clips"]
                if c["episode"] == args.episode)
    source_video = root / clip["encodings"]["full"]["file"]
    assert digest(source_video) == clip["encodings"]["full"]["sha256"]
    assert clip["fps"] == FPS and clip["root_trace_sha256"] == before["trace_sha256"]
    np.testing.assert_array_equal(clip["frames"], ids)
    selection = slice(before["first_source_row"], before["exclusive_stop_row"])
    calibration = args.source / "baseline" / "episodes" / args.episode / "head" / "geometry.npz"
    with np.load(calibration, allow_pickle=False) as geometry:
        np.testing.assert_array_equal(geometry["frame_index"][selection], ids)
        np.testing.assert_array_equal(geometry["head_image_timestamp_ns"][selection], stamps)
        assert np.all(geometry["head_marker_valid"][selection])
        head = np.linalg.inv(geometry["T_head_marker"][selection])
    model = mujoco.MjModel.from_xml_path(str(adjusted / "scene.xml"))
    video = args.out / "stack_placement_comparison.mp4"
    render_video(video, source_video, qpos, head, model)
    red = int(model.joint("red_free").qposadr[0])
    green = int(model.joint("green_free").qposadr[0])
    centers = [np.linalg.norm(array[:, red:red + 2] - array[:, green:green + 2], axis=1)
               for array in (original_qpos, qpos)]
    output = dict(episode=args.episode, fps=FPS, frames=ids.tolist(),
                  source_seconds=((stamps - stamps[0]) / 1e9).round(5).tolist(),
                  grasp_state=grasp.tolist(), original_horizontal_mm=(1000 * centers[0]).round(2).tolist(),
                  adjusted_horizontal_mm=(1000 * centers[1]).round(2).tolist(),
                  original_trace_sha256=before["trace_sha256"], adjusted_trace_sha256=after["trace_sha256"],
                  original_comparison_sha256=digest(source_video), optimized_video_sha256=digest(video),
                  camera_pose_source=clip["camera_pose_source"])
    json_write(args.out / "comparison_manifest.json", output)


if __name__ == "__main__":
    main()
