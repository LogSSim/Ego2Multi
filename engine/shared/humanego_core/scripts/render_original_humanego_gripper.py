#!/usr/bin/env python3
"""Render the original HumanEgo gripper on completed head-camera LaMa images."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from preprocess.VisualKpts import VisualKptsEngine

CONFIG = ROOT / "cfg/preprocess/base/VisualKpts.yaml"
RENDERER = ROOT / "preprocess/VisualKpts.py"
OUTPUT_IMAGE = "rgb_WoArm_WArmObjKpts.png"


def digest(path: Path) -> str:
    with path.open("rb") as stream:
        checksum = hashlib.sha256()
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            checksum.update(block)
    return checksum.hexdigest()


def write_json(path: Path, value: dict) -> None:
    temporary = path.with_name(path.name + ".partial")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    temporary.replace(path)


def load_npz(path: Path) -> dict:
    with np.load(path, allow_pickle=False) as archive:
        return {key: archive[key].copy() for key in archive.files}


def panel(image: np.ndarray, label: str) -> np.ndarray:
    width = 480
    height = round(image.shape[0] * width / image.shape[1])
    canvas = np.zeros((height + 30, width, 3), np.uint8)
    canvas[30:] = cv2.resize(image, (width, height), interpolation=cv2.INTER_AREA)
    cv2.putText(canvas, label, (8, 21), cv2.FONT_HERSHEY_SIMPLEX, .50,
                (240, 240, 240), 1, cv2.LINE_AA)
    return canvas


class VideoWriter:
    def __init__(self, path: Path, width: int, height: int, fps: float):
        self.path = path
        self.temporary = path.with_suffix(".partial.mp4")
        executable = shutil.which("ffmpeg") or str(ROOT / "preours/.env/bin/ffmpeg")
        self.process = subprocess.Popen([
            executable, "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "bgr24",
            "-s", f"{width}x{height}", "-r", str(fps), "-i", "-", "-an",
            "-c:v", "libx264", "-pix_fmt", "yuv420p", "-movflags", "+faststart",
            str(self.temporary),
        ], stdin=subprocess.PIPE)
        self.frames = 0

    def write(self, image: np.ndarray) -> None:
        self.process.stdin.write(np.ascontiguousarray(image).tobytes())
        self.frames += 1

    def finish(self) -> None:
        self.process.stdin.close()
        if self.process.wait():
            raise RuntimeError(f"Video encoding failed: {self.path}")
        self.temporary.replace(self.path)

    def abort(self) -> None:
        if self.process.poll() is None:
            self.process.kill()
            self.process.wait()


def validate_inputs(clean_path: Path, actions_path: Path, geometry_path: Path):
    clean = json.loads((clean_path / "metadata.json").read_text())
    actions = load_npz(actions_path)
    geometry = load_npz(geometry_path)
    action_meta = json.loads(str(actions["metadata_json"]))
    geometry_meta = json.loads(str(geometry["metadata_json"]))
    preprocessing = clean["preprocessing"]
    if clean.get("status") != "complete" or preprocessing.get("camera") != "head":
        raise ValueError("Require completed original HumanEgo head removal")
    for key, source in [
        ("dinosam_source_sha256", ROOT / "preprocess/DINOSAM.py"),
        ("lama_source_sha256", ROOT / "preprocess/Lama.py"),
        ("dinosam_config_sha256", ROOT / "cfg/preprocess/base/DINOSAM.yaml"),
        ("lama_config_sha256", ROOT / "cfg/preprocess/base/Lama.yaml"),
    ]:
        if preprocessing.get(key) != digest(source):
            raise ValueError(f"Hand removal source/config mismatch: {key}")
    if action_meta.get("stage") != "raw" or action_meta.get("coordinate_frame") != "desk_marker":
        raise ValueError("Observation gripper must use raw same-frame marker action")
    if action_meta.get("controlled_frame") != "grasp_center_not_flange":
        raise ValueError("Require the HumanEgo grasp-center pose, not a robot flange")
    if geometry_meta["camera_role_mapping"].get("head") != "head":
        raise ValueError("Require head camera marker geometry")
    count = len(actions["frame_index"])
    if clean["frames_processed"] != count or len(clean["frames"]) != count:
        raise ValueError("Clean image and action counts differ")
    np.testing.assert_array_equal(actions["frame_index"], geometry["frame_index"])
    np.testing.assert_array_equal(actions["head_image_timestamp_ns"], geometry["head_image_timestamp_ns"])
    np.testing.assert_array_equal(actions["frame_index"], [frame["frame_index"] for frame in clean["frames"]])
    np.testing.assert_array_equal(clean["rows"], np.arange(count))
    camera = clean["source_metadata"]["cameras"]["head"]
    np.testing.assert_allclose(geometry["K_head"], camera["left"]["K"], rtol=0, atol=1e-9)
    if clean["source_metadata"].get("session_id") != action_meta.get("episode"):
        raise ValueError("Clean images and actions belong to different episodes")
    source_frame_hashes = geometry_meta["source_frame_sha256"]
    if len(source_frame_hashes) != count:
        raise ValueError("Geometry source frame provenance is incomplete")
    valid = actions["action_valid"].astype(bool) & geometry["head_marker_valid"].astype(bool)
    valid &= np.isfinite(actions["T_marker_grasp"]).all(axis=(1, 2))
    valid &= np.isfinite(geometry["T_head_marker"]).all(axis=(1, 2))
    poses = actions["T_marker_grasp"][valid]
    np.testing.assert_allclose(poses[:, 3], np.tile([0, 0, 0, 1], (len(poses), 1)), atol=1e-7)
    np.testing.assert_allclose(np.swapaxes(poses[:, :3, :3], 1, 2) @ poses[:, :3, :3],
                               np.tile(np.eye(3), (len(poses), 1, 1)), atol=1e-5)
    if not np.isin(actions["grasp_state"][valid], [0, 1]).all():
        raise ValueError("Expected binary gripper states")
    return clean, actions, geometry, valid


def render_episode(clean_path: Path, actions_path: Path, geometry_path: Path,
                   output: Path, resume: bool = False) -> dict:
    clean_path, actions_path, geometry_path = [path.resolve() for path in
                                               [clean_path, actions_path, geometry_path]]
    output = output.resolve()
    clean, actions, geometry, valid = validate_inputs(clean_path, actions_path, geometry_path)
    count = len(valid)
    identity = {str(path): digest(path) for path in
                [clean_path / "metadata.json", actions_path, geometry_path, CONFIG, RENDERER, Path(__file__)]}
    signature = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    report_path = output / "metadata.json"
    if report_path.is_file():
        previous = json.loads(report_path.read_text())
        if previous.get("signature") != signature:
            raise ValueError(f"Use a new output directory for changed inputs: {output}")
        ready = previous.get("status") == "complete" and all(
            (output / "frames" / f"{row:06d}" / OUTPUT_IMAGE).is_file() for row in range(count))
        ready &= all((output / name).is_file() for name in
                     ["gripper_geometry.npz", "gripper.mp4", "comparison.mp4", "contact_sheet.jpg"])
        if resume and ready:
            return previous
        if not resume:
            raise FileExistsError(output)
    output.mkdir(parents=True, exist_ok=True)
    engine = VisualKptsEngine(str(CONFIG))
    if engine.cfg.visualkpts_trail_len != 0:
        raise ValueError("This same-frame adapter requires the original zero-trail configuration")
    fps = float(clean["source_metadata"]["cameras"]["head"]["fps"])
    camera_matrix = geometry["K_head"]
    segments_marker = np.full((count, 4, 2, 3), np.nan)
    segments_head = np.full_like(segments_marker, np.nan)
    head_grasp = np.full((count, 4, 4), np.nan)
    head_grasp[valid] = geometry["T_head_marker"][valid] @ actions["T_marker_grasp"][valid]
    metadata = dict(status="running", signature=signature, generated_utc=datetime.now(timezone.utc).isoformat(),
                    episode=clean["source_metadata"]["session_id"], camera="head", frames_processed=0,
                    frames_source=count, source_files_sha256=identity,
                    source_clean=str(clean_path), source_actions=str(actions_path), source_geometry=str(geometry_path),
                    renderer="preprocess.VisualKpts.VisualKptsEngine.process (original full pipeline)",
                    renderer_config=engine.cfg.to_dict(), stage="current_state_raw_observation",
                    future_smoothed_action_used=False, input_hand_fit_uses_temporal_context=True,
                    orientation="X=thumb-MCP to index-MCP; +Y=orthogonalized wrist-to-MCP-midpoint; Z=X cross Y",
                    axis_conversion_applied=False,
                    pose_equation="T_head_grasp[i] = T_head_marker[i] @ T_marker_grasp_raw[i]",
                    geometry_type="synthetic original HumanEgo gripper symbol; not installed robot geometry",
                    image=OUTPUT_IMAGE, fps=fps, frames=[])
    write_json(report_path, metadata)
    state = actions["grasp_state"]
    close_rows = np.flatnonzero((state[1:] == 1) & (state[:-1] == 0)) + 1
    close_row = int(close_rows[0]) if len(close_rows) else count // 3
    open_rows = np.flatnonzero((state[1:] == 0) & (state[:-1] == 1)) + 1
    open_rows = open_rows[open_rows > close_row]
    open_row = int(open_rows[0]) if len(open_rows) else count - 1
    samples = {0, close_row, (close_row + open_row) // 2, count - 1}
    contact = []
    writers = []
    try:
        with tempfile.TemporaryDirectory(prefix="humanego_gripper_", dir=output) as temporary:
            stage = Path(temporary)
            source_paths = []
            for row in range(count):
                frame = stage / f"{row:06d}"
                frame.mkdir()
                source = clean_path / "frames" / f"{row:06d}"
                for source_name, target_name in [("rgb_original.png", "rgb.png"), ("rgb_WoArm.png", "rgb_WoArm.png")]:
                    path = source / source_name
                    if not path.is_file():
                        raise FileNotFoundError(path)
                    (frame / target_name).symlink_to(path)
                source_paths.append(str(frame / "rgb.png"))
            engine.global_image_list = source_paths
            engine.preloaded_hands = []
            engine.preloaded_cams = []
            for row in range(count):
                if not valid[row]:
                    engine.preloaded_hands.append(None)
                    engine.preloaded_cams.append(None)
                    continue
                hand = dict(midpoint_pose_opt_world=actions["T_marker_grasp"][row].reshape(-1).tolist(),
                            grasp_state=int(state[row]))
                engine.preloaded_hands.append(dict(hand_l=hand))
                engine.preloaded_cams.append(dict(k=camera_matrix.tolist(),
                                                  c2w=np.linalg.inv(geometry["T_head_marker"][row]).tolist()))
                segments, _ = engine._get_segments_3d_oriented_binary(hand)
                segments_marker[row] = np.asarray(segments)
                segments_head[row] = segments_marker[row] @ geometry["T_head_marker"][row, :3, :3].T
                segments_head[row] += geometry["T_head_marker"][row, :3, 3]
                tips = segments_marker[row, 2:, 1]
                np.testing.assert_allclose(tips.mean(axis=0), actions["T_marker_grasp"][row, :3, 3], atol=1e-8)
            for row, source_path in enumerate(source_paths):
                engine.process(source_path, str(CONFIG), row, source_paths, str(stage), draw_axes=False)
                stage_frame = Path(source_path).parent
                rendered = cv2.imread(str(stage_frame / OUTPUT_IMAGE))
                original = cv2.imread(str(clean_path / "frames" / f"{row:06d}" / "rgb_original.png"))
                cleaned = cv2.imread(str(clean_path / "frames" / f"{row:06d}" / "rgb_WoArm.png"))
                if any(image is None for image in [rendered, original, cleaned]):
                    raise ValueError(f"Cannot decode rendered/source frame {row}")
                if rendered.shape != original.shape or cleaned.shape != original.shape:
                    raise ValueError(f"Image dimensions changed at row {row}")
                changed = int(np.any(rendered != cleaned, axis=2).sum())
                if not valid[row] and changed:
                    raise ValueError("Invalid pose unexpectedly modified cleaned RGB")
                destination = output / "frames" / f"{row:06d}"
                destination.mkdir(parents=True, exist_ok=True)
                (stage_frame / OUTPUT_IMAGE).replace(destination / OUTPUT_IMAGE)
                (stage_frame / "rgb_WArmObjKpts.png").unlink()
                comparison = np.hstack((panel(original, f"Head original | frame {actions['frame_index'][row]}"),
                                        panel(cleaned, "Original HumanEgo LaMa"),
                                        panel(rendered, f"Original gripper | closed={int(state[row])}")))
                if not writers:
                    writers = [VideoWriter(output / "gripper.mp4", rendered.shape[1], rendered.shape[0], fps),
                               VideoWriter(output / "comparison.mp4", comparison.shape[1], comparison.shape[0], fps)]
                writers[0].write(rendered)
                writers[1].write(comparison)
                if row in samples:
                    contact.append(comparison)
                metadata["frames"].append(dict(row=row, frame_index=int(actions["frame_index"][row]),
                                                pose_valid=bool(valid[row]), gripper_closed=bool(state[row] > .5),
                                                rendered=bool(changed), changed_pixels=changed))
                if (row + 1) % 50 == 0:
                    print(json.dumps(dict(episode=metadata["episode"], processed=row + 1, total=count)), flush=True)
            for writer in writers:
                writer.finish()
    finally:
        for writer in writers:
            writer.abort()
    if not cv2.imwrite(str(output / "contact_sheet.jpg"), np.vstack(contact)):
        raise IOError("Could not save contact sheet")
    np.savez_compressed(output / "gripper_geometry.npz", frame_index=actions["frame_index"],
                        head_image_timestamp_ns=actions["head_image_timestamp_ns"], valid=valid,
                        grasp_state=state, T_marker_grasp_raw=actions["T_marker_grasp"],
                        T_head_grasp_raw=head_grasp, segments_marker_m=segments_marker,
                        segments_head_m=segments_head, K_head=camera_matrix)
    metadata.update(status="complete", frames_processed=count, valid_gripper_frames=int(valid.sum()),
                    rendered_frames=sum(frame["rendered"] for frame in metadata["frames"]),
                    invalid_frame_indices=actions["frame_index"][~valid].tolist(),
                    videos={"gripper": "gripper.mp4", "comparison": "comparison.mp4"},
                    geometry="gripper_geometry.npz", samples=sorted(samples),
                    completed_utc=datetime.now(timezone.utc).isoformat())
    write_json(report_path, metadata)
    return metadata


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--humanego-head", type=Path)
    parser.add_argument("--raw-actions", type=Path)
    parser.add_argument("--geometry", type=Path)
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--episode", action="append")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if args.manifest:
        manifest = json.loads(args.manifest.read_text())
        rows = manifest["episodes"]
        if args.episode:
            rows = [row for row in rows if row["episode"] in args.episode]
            if len(rows) != len(set(args.episode)):
                parser.error("Requested episode is absent from manifest")
        for row in rows:
            report = render_episode(Path(row["humanego_head"]), Path(row["raw_actions"]),
                                    Path(row["geometry"]), args.output / row["episode"] / "head", args.resume)
            print(json.dumps({key: report[key] for key in ["episode", "status", "frames_processed", "rendered_frames"]}), flush=True)
    else:
        if not all([args.humanego_head, args.raw_actions, args.geometry]):
            parser.error("Require --manifest or --humanego-head + --raw-actions + --geometry")
        report = render_episode(args.humanego_head, args.raw_actions, args.geometry, args.output, args.resume)
        print(json.dumps({key: report[key] for key in ["episode", "status", "frames_processed", "rendered_frames"]}), flush=True)


if __name__ == "__main__":
    main()
